using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Logging;
using SpireNetMod.Advisor;
using SpireNetMod.Capture;
using SpireNetMod.Core.Config;
using SpireNetMod.Core.Diagnostics;
using SpireNetMod.Core.Inference;
using SpireNetMod.Core.Policy;
using SpireNetMod.Core.Schema;
using SpireNetMod.Core.Tokenizer;
using SpireNetMod.Execution;
using SpireNetMod.Multiplayer;

namespace SpireNetMod.Runtime;

internal sealed class SpireNetRuntime
{
    private const string LogPrefix = "[SpireNetMod.Runtime]";

    public static SpireNetRuntime Instance { get; } = new();

    private readonly object _gate = new();
    private readonly SemaphoreSlim _modelLoadGate = new(1, 1);
    private readonly ModeController _modeController = new();
    private readonly List<string> _availableModels = new();
    private readonly AdvisorController _advisorController;

    private string _modDir = "";
    private string _settingsPath = "";
    private ModSettings _settings = new();
    private VocabCatalog? _vocab;
    private RemovalRuleTable? _removalTable;
    private CycleBanState? _cycleBan;
    private CycleBanState? _advisorCycleBan;
    private SpireFrameTokenizer? _tokenizer;
    private OnnxInferenceBackend? _backend;
    private InferenceWorker? _worker;
    private FrameRecorder? _recorder;
    private StallGuard _stallGuard = new();
    private CancellationTokenSource? _loopCts;
    private Task? _loopTask;
    private long _inferenceGeneration;
    private long _modelGeneration;
    private bool _saveRunning;
    private bool _saveDirty;
    private Task _saveTask = Task.CompletedTask;
    private bool _initialized;
    private bool _commitSelect = true;
    private string _rulesMode = "free";
    private bool _maskRewardRelicBeforeCard = true;
    private bool _maskDominatedPotionDiscard;

    public SpireNetRuntime()
    {
        _advisorController = new AdvisorController(this);
    }

    public event Action? Changed;

    public SpireNetMode Mode => _modeController.Mode;
    public bool IsPaused => _modeController.IsPaused;
    public bool TurboEnabled => _settings.TurboEnabled;
    public bool ShowHighlights => _settings.ShowHighlights;
    public bool RecordFrames => _settings.RecordFrames;
    public bool PerfMonitorEnabled => _settings.PerfMonitorEnabled;
    public int RecordedFrames => _recorder?.RecordedCount ?? 0;
    public long ModelGeneration => Volatile.Read(ref _modelGeneration);
    public int AdvisorDebounceMs => _settings.AdvisorDebounceMs;
    public float AdvisorSecondaryMinProb => _settings.AdvisorSecondaryMinProb;
    public int AdvisorTopK => _settings.AdvisorTopK;
    public int StallThreshold => _settings.StallThreshold;
    public int CoopBotCount => _settings.CoopBotCount;
    public string[] CoopBotCharacters => _settings.CoopBotCharacters.ToArray();
    internal string GetCoopBotCharacter(int slot)
    {
        var chars = _settings.CoopBotCharacters;
        return slot >= 0 && slot < chars.Length ? chars[slot] : VirtualBotIds.NormalizeCharacterId(null, slot);
    }
    public MapVoteMode MapVoteMode => _settings.MapVoteMode;
    public bool ShouldRunAdvisorLoop => _modeController.Mode == SpireNetMode.Advisor || (_modeController.Mode == SpireNetMode.AutoPlay && _modeController.IsPaused);
    public AdvisorSnapshot? CurrentAdvisorSnapshot { get; private set; }
    public string StatusText { get; private set; } = "Idle";
    public string ActiveModelName { get; private set; } = "None";
    public string ActiveManifestPath { get; private set; } = "";
    public IReadOnlyList<string> AvailableModels
    {
        get
        {
            lock (_gate)
            {
                return _availableModels.ToArray();
            }
        }
    }
    public InferenceResult? LastResult { get; private set; }
    public IReadOnlyList<LiveActionBinding> LastBindings { get; private set; } = Array.Empty<LiveActionBinding>();
    public double LastLatencyMs { get; private set; }
    public int ActionsExecuted { get; private set; }
    public string? LastError { get; private set; }

    public void Initialize(string modDir)
    {
        lock (_gate)
        {
            if (_initialized)
            {
                return;
            }
            _initialized = true;
            _modDir = modDir;
        }

        _settingsPath = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
            "SpireNetMod",
            "settings.json");
        _settings = SettingsStore.Load(_settingsPath);
        PerfMonitor.Enabled = _settings.PerfMonitorEnabled;
        _stallGuard = new StallGuard(_settings.StallThreshold);
        _modeController.SetMode(_settings.Mode);
        _recorder = new FrameRecorder(
            Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
                "SpireNetMod",
                "recordings"))
        {
            Enabled = _settings.RecordFrames,
        };

        string? vocabDir = ResolveVocabDir(modDir);
        if (vocabDir == null)
        {
            SetStatus("Missing vocab directory");
            LastError = "vocab.json not found";
            return;
        }

        LiveFrameCapture.Configure(vocabDir);
        _vocab = VocabCatalog.Load(Path.Combine(vocabDir, "vocab.json"));

        string removalPath = Path.Combine(vocabDir, "removal-ratings-v01111.json");
        if (File.Exists(removalPath))
        {
            try
            {
                _removalTable = RemovalRuleTable.Load(removalPath, _vocab);
            }
            catch (Exception ex)
            {
                Log.Warn($"{LogPrefix} Removal table skipped: {ex.Message}");
            }
        }

        RefreshAvailableModels();

        string? targetManifest = null;
        if (!string.IsNullOrWhiteSpace(_settings.ManifestPath) && File.Exists(_settings.ManifestPath))
        {
            targetManifest = _settings.ManifestPath;
        }
        else
        {
            lock (_gate)
            {
                if (_availableModels.Count > 0)
                {
                    targetManifest = _availableModels[0];
                }
            }
        }

        if (targetManifest != null)
        {
            TryLoadModel(targetManifest);
        }
        else
        {
            SetStatus("No model manifest found in models/");
        }

        StartAutoPlayLoop();
        _advisorController.Start();
        VirtualBotHost.Instance.Start();
        RaiseChanged();
    }

    public void Shutdown()
    {
        VirtualBotHost.Instance.Stop();
        _advisorController.Stop();
        CurrentAdvisorSnapshot = null;

        CancellationTokenSource? cts;
        lock (_gate)
        {
            cts = _loopCts;
            _loopCts = null;
        }
        if (cts != null)
        {
            cts.Cancel();
            try
            {
                _loopTask?.Wait(1500);
            }
            catch (Exception ex)
            {
                Log.Warn($"SpireNetRuntime.Shutdown loop wait failed: {ex.GetType().Name}: {ex.Message}");
            }
            cts.Dispose();
        }

        DisposeInference();
        FlushSettingsSave();
        _recorder?.Dispose();
        _recorder = null;
        TurboController.Release();
    }

    public void SetMode(SpireNetMode mode)
    {
        _modeController.SetMode(mode);
        _settings.Mode = mode;
        SaveSettings();

        if (mode == SpireNetMode.AutoPlay && _settings.TurboEnabled)
        {
            _ = GameThread.InvokeAsync(TurboController.Engage);
        }
        else if (mode != SpireNetMode.AutoPlay)
        {
            _ = GameThread.InvokeAsync(TurboController.Release);
        }

        _stallGuard.Reset();
        CurrentAdvisorSnapshot = null;
        _advisorController.Invalidate();
        if (mode == SpireNetMode.Off)
        {
            LastResult = null;
            LastBindings = Array.Empty<LiveActionBinding>();
            LastLatencyMs = 0;
        }
        SetStatus(mode switch
        {
            SpireNetMode.Off => "Off",
            SpireNetMode.Advisor => "Advisor ready",
            SpireNetMode.AutoPlay => "Auto-Play active",
            _ => "Idle",
        });
        RaiseChanged();
    }

    public void SetShowHighlights(bool enabled)
    {
        _settings.ShowHighlights = enabled;
        SaveSettings();
        RaiseChanged();
    }

    public void SetRecordFrames(bool enabled)
    {
        _settings.RecordFrames = enabled;
        if (_recorder != null)
        {
            _recorder.Enabled = enabled;
        }
        SaveSettings();
        SetStatus(enabled ? "Recording frames enabled" : "Recording frames stopped");
        RaiseChanged();
    }

    public void SetPerfMonitorEnabled(bool enabled)
    {
        _settings.PerfMonitorEnabled = enabled;
        PerfMonitor.Enabled = enabled;
        SaveSettings();
        RaiseChanged();
    }

    public void ReloadModels()
    {
        SetStatus("Scanning models...");
        RaiseChanged();
        _ = Task.Run(() =>
        {
            RefreshAvailableModels();
            int count;
            string? first = null;
            bool hasActive;
            lock (_gate)
            {
                count = _availableModels.Count;
                if (count > 0)
                {
                    first = _availableModels[0];
                }
                hasActive = !string.IsNullOrWhiteSpace(ActiveManifestPath);
            }

            if (!hasActive && first != null)
            {
                TryLoadModel(first);
            }
            else
            {
                SetStatus(count > 0 ? $"Found {count} model(s)" : "No model manifest found in models/");
            }
            RaiseChanged();
        });
    }

    internal void RecordDecision(
        string source,
        int seat,
        string decisionKind,
        byte[] frameBytes,
        int chosenAction,
        string chosenLabel,
        InferenceResult? result)
    {
        var recorder = _recorder;
        if (recorder == null || !recorder.Enabled || frameBytes == null || frameBytes.Length == 0)
        {
            return;
        }

        RecordedTopAction[] topK;
        if (result != null && result.TopK.Length > 0)
        {
            topK = new RecordedTopAction[result.TopK.Length];
            for (int i = 0; i < result.TopK.Length; i++)
            {
                topK[i] = new RecordedTopAction(result.TopK[i].ActionIndex, result.TopK[i].Probability);
            }
        }
        else
        {
            topK = Array.Empty<RecordedTopAction>();
        }

        recorder.TryEnqueue(new RecordedFrameEntry
        {
            Utc = DateTime.UtcNow,
            Source = source,
            Seat = seat,
            DecisionKind = decisionKind,
            FrameBytes = frameBytes,
            ChosenAction = chosenAction,
            ChosenLabel = chosenLabel,
            PWin = result?.PWin ?? 0f,
            FightWinProb = result?.FightWinProb ?? 0f,
            LatencyMs = result?.LatencyMs ?? 0,
            ModelName = ActiveModelName,
            TopK = topK,
        }, cloneBuffer: false);
    }

    public void SetCoopBotCount(int count)
    {
        _settings.CoopBotCount = Math.Clamp(count, 0, VirtualBotIds.MaxBots);
        SaveSettings();
        RaiseChanged();
    }

    public void SetCoopBotCharacter(int slot, string characterId)
    {
        if (slot < 0 || slot >= VirtualBotIds.MaxBots)
        {
            return;
        }
        _settings.CoopBotCharacters[slot] = VirtualBotIds.NormalizeCharacterId(characterId, slot);
        SaveSettings();
        RaiseChanged();
    }

    public void SetMapVoteMode(MapVoteMode mode)
    {
        if (!Enum.IsDefined(typeof(MapVoteMode), mode))
        {
            return;
        }
        _settings.MapVoteMode = mode;
        SaveSettings();
        RaiseChanged();
    }

    public void SyncCoopBotsToLobby()
    {
        int count = _settings.CoopBotCount;
        string[] chars = _settings.CoopBotCharacters.ToArray();
        _ = Task.Run(async () =>
        {
            string msg;
            try
            {
                msg = await GameThread.InvokeAsync(() => VirtualBotLobbyBridge.SyncBotsToLobby(count, chars));
            }
            catch (Exception ex)
            {
                msg = $"Lobby sync error: {ex.Message}";
            }
            SetStatus(msg);
            RaiseChanged();
        });
    }

    internal bool TryGetInferenceServices(
        out SpireFrameTokenizer? tokenizer,
        out InferenceWorker? worker,
        out VocabCatalog? vocab,
        out RemovalRuleTable? removalTable,
        out bool commitSelect,
        out string rulesMode,
        out bool maskRewardRelicBeforeCard,
        out bool maskDominatedPotionDiscard,
        out long modelGeneration)
    {
        lock (_gate)
        {
            tokenizer = _tokenizer;
            worker = _worker;
            vocab = _vocab;
            removalTable = _removalTable;
            commitSelect = _commitSelect;
            rulesMode = _rulesMode;
            maskRewardRelicBeforeCard = _maskRewardRelicBeforeCard;
            maskDominatedPotionDiscard = _maskDominatedPotionDiscard;
            modelGeneration = _modelGeneration;
            return tokenizer != null && worker != null && vocab != null;
        }
    }

    internal bool TryGetAdvisorServices(
        out SpireFrameTokenizer? tokenizer,
        out InferenceWorker? worker,
        out CycleBanState? cycleBan,
        out string modelPath)
    {
        lock (_gate)
        {
            tokenizer = _tokenizer;
            worker = _worker;
            cycleBan = _advisorCycleBan;
            modelPath = ActiveManifestPath;
            return tokenizer != null && worker != null && cycleBan != null;
        }
    }

    internal void PublishAdvisorSnapshot(AdvisorSnapshot snapshot)
    {
        CurrentAdvisorSnapshot = snapshot;
        LastResult = snapshot.Result;
        LastBindings = snapshot.Frame.Bindings;
        LastLatencyMs = snapshot.Result.LatencyMs;
        if (Mode == SpireNetMode.Advisor && snapshot.Recommendations.Count > 0)
        {
            var top = snapshot.Recommendations[0];
            RecordDecision(
                "advisor",
                snapshot.Frame.Seat,
                snapshot.Frame.Kind.ToString(),
                snapshot.Frame.FrameBytes,
                snapshot.Result.ChosenAction,
                top.Binding.Label,
                snapshot.Result);
            SetStatus($"Recommend: {top.Binding.Label} ({top.Probability * 100f:0}%)");
        }
        RaiseChanged();
    }

    internal void ClearAdvisorSnapshot()
    {
        if (CurrentAdvisorSnapshot != null)
        {
            CurrentAdvisorSnapshot = null;
            RaiseChanged();
        }
    }

    public void TogglePause()
    {
        if (Mode != SpireNetMode.AutoPlay)
        {
            return;
        }
        _modeController.TogglePause();
        if (IsPaused)
        {
            _ = GameThread.InvokeAsync(TurboController.Release);
            SetStatus("Paused (F8)");
        }
        else
        {
            _stallGuard.Reset();
            if (_settings.TurboEnabled)
            {
                _ = GameThread.InvokeAsync(TurboController.Engage);
            }
            SetStatus("Auto-Play active");
        }
        RaiseChanged();
    }

    public void SetTurbo(bool enabled)
    {
        _settings.TurboEnabled = enabled;
        SaveSettings();

        if (enabled && _modeController.CanAutoAct)
        {
            _ = GameThread.InvokeAsync(TurboController.Engage);
        }
        else
        {
            _ = GameThread.InvokeAsync(TurboController.Release);
        }
        RaiseChanged();
    }

    public void SelectModel(string manifestPath)
    {
        if (string.IsNullOrWhiteSpace(manifestPath) || !File.Exists(manifestPath))
        {
            SetStatus("Model manifest missing");
            RaiseChanged();
            return;
        }

        string name = Path.GetFileName(manifestPath).Replace(".manifest.json", "", StringComparison.OrdinalIgnoreCase);
        SetStatus($"Loading {name}...");
        RaiseChanged();

        _ = Task.Run(() =>
        {
            if (TryLoadModel(manifestPath))
            {
                _settings.ManifestPath = manifestPath;
                SaveSettings();
            }
            RaiseChanged();
        });
    }

    public void RefreshAvailableModels()
    {
        string[] candidateDirs =
        {
            Path.Combine(_modDir, "models"),
            Path.Combine(_modDir, "SpireNetMod", "models"),
        };

        var found = new List<string>();
        foreach (string dir in candidateDirs)
        {
            if (!Directory.Exists(dir))
            {
                continue;
            }
            foreach (string file in Directory.GetFiles(dir, "*.manifest.json", SearchOption.TopDirectoryOnly)
                .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase))
            {
                if (!found.Contains(file, StringComparer.OrdinalIgnoreCase))
                {
                    found.Add(file);
                }
            }
        }

        lock (_gate)
        {
            _availableModels.Clear();
            _availableModels.AddRange(found);
        }
    }

    private bool TryLoadModel(string manifestPath)
    {
        if (_vocab == null)
        {
            SetStatus("Vocab not loaded");
            return false;
        }

        _modelLoadGate.Wait();
        try
        {
            ModelManifest manifest = ModelManifest.Load(manifestPath);
            var tokenizer = new SpireFrameTokenizer(_vocab, manifest.Tokenizer);
            var backend = new OnnxInferenceBackend(
                manifestPath,
                _vocab,
                tokenizer.Layout,
                expectedCatalogHash: manifest.CatalogHash,
                intraOpThreads: _settings.IntraOpThreads,
                preloadedManifest: manifest);
            var worker = new InferenceWorker(backend);
            bool commitSelect = manifest.Tokenizer.CommitSelect;
            string rulesMode = string.IsNullOrWhiteSpace(manifest.Tokenizer.RulesMode) ? "free" : manifest.Tokenizer.RulesMode;
            bool maskRewardRelic = manifest.Tokenizer.MaskRewardRelicBeforeCard;
            bool maskPotionDiscard = manifest.Tokenizer.MaskDominatedPotionDiscard;

            var cycleBan = new CycleBanState(
                _vocab,
                commitSelect: commitSelect,
                removal: _removalTable,
                mode: rulesMode,
                maskRewardRelicBeforeCard: maskRewardRelic,
                maskDominatedPotionDiscard: maskPotionDiscard);
            var advisorCycleBan = new CycleBanState(
                _vocab,
                commitSelect: commitSelect,
                removal: _removalTable,
                mode: rulesMode,
                maskRewardRelicBeforeCard: maskRewardRelic,
                maskDominatedPotionDiscard: maskPotionDiscard);

            LiveFrameCapture.ConfigureResetFlags(manifest.ResetFlags);
            DisposeInference();

            lock (_gate)
            {
                _tokenizer = tokenizer;
                _backend = backend;
                _worker = worker;
                _cycleBan = cycleBan;
                _advisorCycleBan = advisorCycleBan;
                _commitSelect = commitSelect;
                _rulesMode = rulesMode;
                _maskRewardRelicBeforeCard = maskRewardRelic;
                _maskDominatedPotionDiscard = maskPotionDiscard;
                Interlocked.Increment(ref _modelGeneration);
                ActiveManifestPath = manifestPath;
                ActiveModelName = Path.GetFileName(manifestPath).Replace(".manifest.json", "", StringComparison.OrdinalIgnoreCase);
                LastError = null;
            }

            CurrentAdvisorSnapshot = null;
            _advisorController.Invalidate();
            SetStatus($"Loaded {ActiveModelName}");
            Log.Info($"{LogPrefix} Loaded model {manifestPath} (vocab={manifest.VocabHash}, catalog={manifest.CatalogHash})");
            return true;
        }
        catch (Exception ex)
        {
            LastError = ex.Message;
            SetStatus($"Load failed: {ex.Message}");
            Log.Error($"{LogPrefix} Failed to load model {manifestPath}: {ex}");
            return false;
        }
        finally
        {
            _modelLoadGate.Release();
        }
    }

    private void DisposeInference()
    {
        InferenceWorker? worker;
        OnnxInferenceBackend? backend;
        lock (_gate)
        {
            worker = _worker;
            backend = _backend;
            _worker = null;
            _backend = null;
            _tokenizer = null;
            _cycleBan = null;
            _advisorCycleBan = null;
        }
        worker?.Dispose();
        backend?.Dispose();
    }

    private void StartAutoPlayLoop()
    {
        lock (_gate)
        {
            if (_loopCts != null)
            {
                return;
            }
            _loopCts = new CancellationTokenSource();
            var token = _loopCts.Token;
            _loopTask = Task.Run(() => AutoPlayLoopAsync(token), token);
        }
    }

    private async Task AutoPlayLoopAsync(CancellationToken ct)
    {
        int nextDelayMs = 120;
        while (!ct.IsCancellationRequested)
        {
            try
            {
                await Task.Delay(nextDelayMs, ct);
            }
            catch (OperationCanceledException)
            {
                return;
            }

            nextDelayMs = 120;

            if (!_modeController.CanAutoAct)
            {
                continue;
            }

            SpireFrameTokenizer? tokenizer;
            InferenceWorker? worker;
            CycleBanState? cycleBan;
            lock (_gate)
            {
                tokenizer = _tokenizer;
                worker = _worker;
                cycleBan = _cycleBan;
            }

            if (tokenizer == null || worker == null || cycleBan == null)
            {
                continue;
            }

            bool wantTurbo = _settings.TurboEnabled;
            LiveFrameSnapshot? snapshot;
            long tCap = PerfMonitor.Start();
            try
            {
                snapshot = await GameThread.InvokeAsync(() =>
                {
                    long tInner = PerfMonitor.Start();
                    try
                    {
                        if (wantTurbo)
                        {
                            if (!TurboController.Engaged)
                            {
                                TurboController.Engage();
                            }
                            else
                            {
                                TurboController.CapForMultiplayer();
                            }
                        }
                        return LiveFrameCapture.CaptureFrame();
                    }
                    finally
                    {
                        PerfMonitor.Record("auto.cap.gt", PerfMonitor.ElapsedMs(tInner), 20.0);
                    }
                });
                PerfMonitor.Record("auto.cap.wait", PerfMonitor.ElapsedMs(tCap), 80.0);
            }
            catch (Exception ex)
            {
                LastError = ex.Message;
                SetStatus($"Capture error: {ex.Message}");
                RaiseChanged();
                continue;
            }

            if (snapshot == null || snapshot.Bindings.Count == 0)
            {
                ClearAdvisorSnapshot();
                continue;
            }

            ObsFrame frame;
            SpireSample sample;
            int[] banned;
            string stateKeyHex;
            long tTok = PerfMonitor.Start();
            try
            {
                frame = ObsFrame.Parse(snapshot.FrameBytes);
                sample = tokenizer.Encode(frame);
                cycleBan.Observe(frame, sample);
                banned = cycleBan.ActiveBans;
                stateKeyHex = cycleBan.LastStateKeyHex ?? CycleBanState.ComputeStateKeyHex(sample);
                PerfMonitor.Record("auto.tok", PerfMonitor.ElapsedMs(tTok), 25.0);
            }
            catch (Exception ex)
            {
                LastError = ex.Message;
                SetStatus($"Tokenize error: {ex.Message}");
                RaiseChanged();
                continue;
            }

            if (_stallGuard.RecordState(stateKeyHex))
            {
                _modeController.Pause();
                _ = GameThread.InvokeAsync(TurboController.Release);
                SetStatus($"Auto-paused: stalled ({_stallGuard.RepeatCount} repeats)");
                RaiseChanged();
                continue;
            }

            InferenceResult? result;
            try
            {
                CollatedBatch batch = tokenizer.Collate(sample);
                long gen = Interlocked.Increment(ref _inferenceGeneration);
                result = await InferAsync(worker, gen, batch, sample.NActions, banned, _settings.Temperature, _settings.AdvisorTopK, ct);
                if (result != null)
                {
                    PerfMonitor.Record("auto.infer", result.LatencyMs, 150.0);
                }
            }
            catch (OperationCanceledException)
            {
                return;
            }
            catch (Exception ex)
            {
                LastError = ex.Message;
                SetStatus($"Inference error: {ex.Message}");
                RaiseChanged();
                continue;
            }

            if (result == null)
            {
                continue;
            }

            if (!_modeController.CanAutoAct)
            {
                continue;
            }

            int chosenIdx = result.ChosenAction;
            if (chosenIdx < 0 || chosenIdx >= snapshot.Bindings.Count)
            {
                SetStatus($"Invalid chosen action index {chosenIdx}");
                RaiseChanged();
                continue;
            }

            LiveActionBinding binding = snapshot.Bindings[chosenIdx];
            LastResult = result;
            LastBindings = snapshot.Bindings;
            LastLatencyMs = result.LatencyMs;
            CurrentAdvisorSnapshot = AdvisorSnapshot.FromResult(
                stateKeyHex,
                snapshot,
                result,
                _settings.AdvisorSecondaryMinProb,
                _settings.AdvisorTopK);
            RecordDecision(
                "autoplay",
                snapshot.Seat,
                snapshot.Kind.ToString(),
                snapshot.FrameBytes,
                chosenIdx,
                binding.Label,
                result);
            SetStatus($"Acting: {binding.Label}");
            RaiseChanged();

            ActionExecutionResult exec;
            long tExec = PerfMonitor.Start();
            try
            {
                exec = await GameThread.InvokeAsync(() => SpireActionExecutor.ExecuteAsync(binding));
            }
            catch (Exception ex)
            {
                exec = ActionExecutionResult.Fail(ex.Message);
            }
            PerfMonitor.Record("auto.exec", PerfMonitor.ElapsedMs(tExec), 500.0);

            if (exec.Success)
            {
                try
                {
                    cycleBan.Record(frame, chosenIdx);
                }
                catch (Exception ex)
                {
                    Log.Warn($"CycleBan.Record failed: {ex.GetType().Name}: {ex.Message}");
                }
                ActionsExecuted++;
                _stallGuard.RecordSuccess();
                LastError = null;
                SetStatus(exec.Stable ? $"Done: {binding.Label}" : $"Pending: {binding.Label}");
                if (exec.Stable)
                {
                    nextDelayMs = wantTurbo ? 20 : 40;
                }
            }
            else
            {
                LastError = exec.Message;
                bool tooManyFailures = _stallGuard.RecordFailure();
                if (tooManyFailures)
                {
                    _modeController.Pause();
                    _ = GameThread.InvokeAsync(TurboController.Release);
                    SetStatus($"Auto-paused: {exec.Message}");
                }
                else
                {
                    SetStatus($"Retryable fail: {exec.Message}");
                }
            }
            RaiseChanged();
        }
    }

    private static async Task<InferenceResult?> InferAsync(
        InferenceWorker worker,
        long generation,
        CollatedBatch batch,
        int nActions,
        IReadOnlyCollection<int> bannedActions,
        float temperature,
        int topK,
        CancellationToken ct)
    {
        var tcs = new TaskCompletionSource<InferenceResult?>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(TimeSpan.FromSeconds(10));
        using var reg = cts.Token.Register(() => tcs.TrySetCanceled(cts.Token));
        worker.Submit(
            generation,
            batch,
            nActions,
            bannedActions,
            (_, result, error) =>
            {
                if (error != null)
                {
                    tcs.TrySetException(error);
                }
                else
                {
                    tcs.TrySetResult(result);
                }
            },
            temperature,
            topK,
            sourceKey: "autoplay");
        return await tcs.Task.ConfigureAwait(false);
    }

    private static string? ResolveVocabDir(string modDir)
    {
        string[] candidates =
        {
            Path.Combine(modDir, "vocab"),
            Path.Combine(modDir, "SpireNetMod", "vocab"),
        };
        foreach (string dir in candidates)
        {
            if (File.Exists(Path.Combine(dir, "vocab.json")) && File.Exists(Path.Combine(dir, "catalog.json")))
            {
                return dir;
            }
        }
        return null;
    }

    private void SaveSettings()
    {
        if (string.IsNullOrWhiteSpace(_settingsPath))
        {
            return;
        }
        lock (_gate)
        {
            _saveDirty = true;
            if (_saveRunning)
            {
                return;
            }
            _saveRunning = true;
            _saveTask = Task.Run(() =>
            {
                while (true)
                {
                    ModSettings snapshot;
                    lock (_gate)
                    {
                        if (!_saveDirty)
                        {
                            _saveRunning = false;
                            return;
                        }
                        _saveDirty = false;
                        snapshot = SnapshotSettings();
                    }
                    try
                    {
                        SettingsStore.Save(_settingsPath, snapshot);
                    }
                    catch (Exception ex)
                    {
                        Log.Warn($"{LogPrefix} Save settings failed: {ex.Message}");
                    }
                }
            });
        }
    }

    private void FlushSettingsSave()
    {
        try
        {
            _saveTask.Wait(1500);
        }
        catch (Exception ex)
        {
            Log.Warn($"{LogPrefix} Settings flush failed: {ex.Message}");
        }
    }

    private ModSettings SnapshotSettings()
    {
        return new ModSettings
        {
            Mode = _settings.Mode,
            ManifestPath = _settings.ManifestPath,
            Temperature = _settings.Temperature,
            IntraOpThreads = _settings.IntraOpThreads,
            TurboEnabled = _settings.TurboEnabled,
            AdvisorTopK = _settings.AdvisorTopK,
            MapVoteMode = _settings.MapVoteMode,
            RecordFrames = _settings.RecordFrames,
            PerfMonitorEnabled = _settings.PerfMonitorEnabled,
            StallThreshold = _settings.StallThreshold,
            ShowHighlights = _settings.ShowHighlights,
            AdvisorDebounceMs = _settings.AdvisorDebounceMs,
            AdvisorSecondaryMinProb = _settings.AdvisorSecondaryMinProb,
            CoopBotCount = _settings.CoopBotCount,
            CoopBotCharacters = _settings.CoopBotCharacters.ToArray(),
        };
    }

    private void SetStatus(string text)
    {
        StatusText = text;
    }

    private void RaiseChanged()
    {
        Changed?.Invoke();
    }
}

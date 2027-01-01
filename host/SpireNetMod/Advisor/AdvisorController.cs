using System;
using System.Threading;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Logging;
using SpireNetMod.Capture;
using SpireNetMod.Core.Inference;
using SpireNetMod.Core.Policy;
using SpireNetMod.Core.Schema;
using SpireNetMod.Core.Tokenizer;
using SpireNetMod.Runtime;

namespace SpireNetMod.Advisor;

internal sealed class AdvisorController
{
    private const string LogPrefix = "[SpireNetMod.Advisor]";

    private readonly SpireNetRuntime _runtime;
    private readonly AdvisorDebounceGate _debounce = new();
    private readonly object _gate = new();
    private CancellationTokenSource? _cts;
    private Task? _task;

    public AdvisorController(SpireNetRuntime runtime)
    {
        _runtime = runtime;
    }

    public void Start()
    {
        lock (_gate)
        {
            if (_cts != null)
            {
                return;
            }
            _cts = new CancellationTokenSource();
            var ct = _cts.Token;
            _task = Task.Run(() => RunLoopAsync(ct), ct);
        }
    }

    public void Stop()
    {
        CancellationTokenSource? cts;
        Task? task;
        lock (_gate)
        {
            cts = _cts;
            task = _task;
            _cts = null;
            _task = null;
        }
        _debounce.Clear();
        if (cts != null)
        {
            cts.Cancel();
            try
            {
                task?.Wait(1500);
            }
            catch
            {
            }
            cts.Dispose();
        }
    }

    public void Invalidate()
    {
        _debounce.Clear();
    }

    private async Task RunLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            int delayMs = Math.Clamp(_runtime.AdvisorDebounceMs, 50, 2000);
            try
            {
                await Task.Delay(delayMs, ct);
            }
            catch (OperationCanceledException)
            {
                return;
            }

            if (!_runtime.ShouldRunAdvisorLoop)
            {
                continue;
            }

            if (!_runtime.TryGetAdvisorServices(out var tokenizer, out var worker, out var cycleBan, out var modelPath)
                || tokenizer == null
                || worker == null
                || cycleBan == null)
            {
                continue;
            }

            LiveFrameSnapshot? snapshot;
            long tCap = PerfMonitor.Start();
            try
            {
                snapshot = await GameThread.InvokeAsync(() =>
                {
                    long tInner = PerfMonitor.Start();
                    try
                    {
                        return LiveFrameCapture.CaptureFrame();
                    }
                    finally
                    {
                        PerfMonitor.Record("adv.cap.gt", PerfMonitor.ElapsedMs(tInner), 20.0);
                    }
                });
                PerfMonitor.Record("adv.cap.wait", PerfMonitor.ElapsedMs(tCap), 80.0);
            }
            catch (Exception ex)
            {
                Log.Warn($"{LogPrefix} Capture error: {ex.Message}");
                continue;
            }

            if (!_runtime.ShouldRunAdvisorLoop)
            {
                continue;
            }

            if (snapshot == null || snapshot.Bindings.Count == 0)
            {
                _debounce.Clear();
                _runtime.ClearAdvisorSnapshot();
                continue;
            }

            SpireSample sample;
            int[] banned;
            string fingerprint;
            CollatedBatch batch;
            long tTok = PerfMonitor.Start();
            try
            {
                var frame = ObsFrame.Parse(snapshot.FrameBytes);
                sample = tokenizer.Encode(frame);
                cycleBan.Observe(frame, sample);
                banned = cycleBan.ActiveBans;
                var stateKey = CycleBanState.ComputeStateKeyHex(sample);
                fingerprint = $"{modelPath}|{snapshot.Kind}|{snapshot.Seat}|{snapshot.Bindings.Count}|{stateKey}";
                if (!_debounce.ShouldDispatch(fingerprint))
                {
                    PerfMonitor.Record("adv.tok", PerfMonitor.ElapsedMs(tTok), 25.0);
                    continue;
                }
                batch = tokenizer.Collate(sample);
                PerfMonitor.Record("adv.tok", PerfMonitor.ElapsedMs(tTok), 25.0);
            }
            catch (Exception ex)
            {
                Log.Warn($"{LogPrefix} Tokenize error: {ex.Message}");
                continue;
            }

            long gen = _debounce.BeginDispatch(fingerprint);
            var capturedSnapshot = snapshot;
            var capturedFingerprint = fingerprint;
            float secondaryMinProb = _runtime.AdvisorSecondaryMinProb;
            int topK = _runtime.AdvisorTopK;

            worker.Submit(
                gen,
                batch,
                sample.NActions,
                banned,
                (resultGen, result, error) =>
                {
                    if (error != null)
                    {
                        Log.Warn($"{LogPrefix} Inference error: {error.Message}");
                        return;
                    }
                    if (result == null)
                    {
                        return;
                    }
                    PerfMonitor.Record("adv.infer", result.LatencyMs, 150.0);
                    if (!_debounce.TryAccept(resultGen) || !_runtime.ShouldRunAdvisorLoop)
                    {
                        return;
                    }

                    var advSnap = AdvisorSnapshot.FromResult(
                        capturedFingerprint,
                        capturedSnapshot,
                        result,
                        secondaryMinProb,
                        topK);
                    _runtime.PublishAdvisorSnapshot(advSnap);
                },
                temperature: 0f,
                topK: topK);
        }
    }
}

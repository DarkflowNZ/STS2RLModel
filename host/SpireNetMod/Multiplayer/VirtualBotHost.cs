using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Multiplayer.Messages.Game;
using MegaCrit.Sts2.Core.Multiplayer.Messages.Game.Sync;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireHost.Driver.Combat;
using SpireNetMod.Capture;
using SpireNetMod.Core.Inference;
using SpireNetMod.Core.Policy;
using SpireNetMod.Core.Schema;
using SpireNetMod.Core.Tokenizer;
using SpireNetMod.Runtime;

namespace SpireNetMod.Multiplayer;

internal readonly record struct BotSeatStatus(int SlotIndex, string CharacterId, string Status);

internal sealed class VirtualBotHost
{
    private const string LogPrefix = "[SpireNetMod.BotHost]";
    public static VirtualBotHost Instance { get; } = new();

    private readonly object _gate = new();
    private readonly List<VirtualBotSeat> _seats = new();
    private readonly Dictionary<(int Slot, string CharId), string> _displayNameCache = new();
    private RunState? _trackedRun;
    private ActionQueueSet? _hookedQueue;
    private CancellationTokenSource? _cts;
    private Task? _loopTask;
    private long _inferenceGeneration;
    private long _lastModelGeneration = -1;
    private int _roundRobinIndex;

    public string GetDisplayName(ulong netId)
    {
        if (VirtualBotIds.TryGetSlotIndex(netId, out int slot))
        {
            string? charId = null;
            lock (_gate)
            {
                for (int i = 0; i < _seats.Count; i++)
                {
                    if (_seats[i].NetId == netId)
                    {
                        charId = _seats[i].CharacterId;
                        break;
                    }
                }
            }
            if (string.IsNullOrWhiteSpace(charId))
            {
                VirtualBotLobbyBridge.TryGetLoadLobbyBotCharacter(netId, out charId);
            }
            if (string.IsNullOrWhiteSpace(charId))
            {
                charId = SpireNetRuntime.Instance.GetCoopBotCharacter(slot);
            }
            string keyChar = charId ?? "";
            lock (_gate)
            {
                var key = (slot, keyChar);
                if (!_displayNameCache.TryGetValue(key, out string? cached))
                {
                    cached = VirtualBotIds.FormatDisplayName(netId, charId);
                    _displayNameCache[key] = cached;
                }
                return cached;
            }
        }
        return VirtualBotIds.FormatDisplayName(netId);
    }

    public IReadOnlyList<BotSeatStatus> GetSeatStatuses()
    {
        lock (_gate)
        {
            if (_seats.Count == 0)
            {
                return Array.Empty<BotSeatStatus>();
            }
            var result = new BotSeatStatus[_seats.Count];
            for (int i = 0; i < _seats.Count; i++)
            {
                result[i] = new BotSeatStatus(_seats[i].SlotIndex, _seats[i].CharacterId, _seats[i].Status);
            }
            return result;
        }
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
            var token = _cts.Token;
            _loopTask = Task.Run(() => BotLoopAsync(token), token);
        }
    }

    public void Stop()
    {
        CancellationTokenSource? cts;
        lock (_gate)
        {
            cts = _cts;
            _cts = null;
            DetachQueueLocked();
            _seats.Clear();
            _trackedRun = null;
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
                Log.Warn($"VirtualBotHost.Stop loop wait failed: {ex.GetType().Name}: {ex.Message}");
            }
            cts.Dispose();
        }
    }

    public void OnHostCombatStateSyncStarted()
    {
        _ = GameThread.InvokeAsync(async () =>
        {
            await GameThread.WaitForNextFrameAsync();
            var rm = RunManager.Instance;
            var run = rm?.DebugOnlyGetState();
            if (rm?.NetService is not NetHostGameService host || run == null)
            {
                return;
            }
            foreach (var player in run.Players)
            {
                if (!VirtualBotIds.IsVirtualBot(player.NetId))
                {
                    continue;
                }
                var msg = new SyncPlayerDataMessage
                {
                    player = player.ToSerializable(),
                };
                host._messageBus.SendMessageToAllHandlers(msg, player.NetId);
            }
        });
    }

    public void ScheduleHookEnqueue(ulong botId, uint hookId, GameActionType actionType)
    {
        _ = GameThread.InvokeAsync(async () =>
        {
            await GameThread.WaitForNextFrameAsync();
            var rm = RunManager.Instance;
            if (rm?.NetService is not NetHostGameService host)
            {
                return;
            }
            var msg = new RequestEnqueueHookActionMessage
            {
                hookActionId = hookId,
                gameActionType = actionType,
                location = rm.RunLocationTargetedBuffer.CurrentLocation,
            };
            host._messageBus.SendMessageToAllHandlers(msg, botId);
            if (msg.ShouldBroadcast)
            {
                host.BroadcastMessage(msg, excludePeerId: botId, channel: 0, overrideSenderId: botId);
            }
        });
    }

    public void ScheduleResumeAction(ulong botId, uint? actionId)
    {
        if (!actionId.HasValue)
        {
            return;
        }
        uint id = actionId.Value;
        _ = GameThread.InvokeAsync(async () =>
        {
            await GameThread.WaitForNextFrameAsync();
            var rm = RunManager.Instance;
            if (rm?.NetService is not NetHostGameService host)
            {
                return;
            }
            var msg = new RequestResumeActionAfterPlayerChoiceMessage
            {
                actionId = id,
                location = rm.RunLocationTargetedBuffer.CurrentLocation,
            };
            host._messageBus.SendMessageToAllHandlers(msg, botId);
            if (msg.ShouldBroadcast)
            {
                host.BroadcastMessage(msg, excludePeerId: botId, channel: 0, overrideSenderId: botId);
            }
        });
    }

    public void OnRemoteChoiceRequested(Player player, uint choiceId)
    {
        ulong botId = player.NetId;
        SelectionPrompt? prompt = SelectionCapture.Current;
        if (prompt == null || prompt.Asked || !ReferenceEquals(prompt.Player, player))
        {
            SendRemoteChoiceNextFrame(botId, choiceId, PlayerChoiceResult.FromIndex(0).ToNetData(), expectedRun: null);
            return;
        }

        prompt.Asked = true;
        List<CardModel> raw;
        try
        {
            raw = RemoteCandidates.Rebuild(prompt) ?? new List<CardModel>();
        }
        catch (Exception ex)
        {
            Log.Warn($"{LogPrefix} Failed to rebuild remote candidates for {prompt.InnerEntry}: {ex.Message}");
            SendRemoteChoiceNextFrame(botId, choiceId, FallbackChoiceForPrompt(prompt).ToNetData(), expectedRun: null);
            return;
        }

        var run = RunManager.Instance?.DebugOnlyGetState();
        int seatIdx = run != null ? run.GetPlayerSlotIndex(player) : -1;
        if (raw.Count == 0 || run == null || seatIdx < 0)
        {
            var fallback = BuildFallbackChoiceResult(prompt, raw);
            SendRemoteChoiceNextFrame(botId, choiceId, fallback.ToNetData(), expectedRun: run);
            return;
        }

        _ = Task.Run(() => ResolveAndSendRemoteChoiceAsync(run, player, seatIdx, choiceId, prompt, raw));
    }

    private async Task ResolveAndSendRemoteChoiceAsync(
        RunState run,
        Player player,
        int seatIdx,
        uint choiceId,
        SelectionPrompt prompt,
        List<CardModel> raw)
    {
        ulong botId = player.NetId;
        int effMin = Math.Clamp(prompt.ExpectMin, 0, raw.Count);
        int effMax = Math.Clamp(Math.Max(effMin, prompt.ExpectMax), 0, raw.Count);
        bool isDeckKind = prompt.Kind is CardSelectKind.DeckUpgrade
            or CardSelectKind.DeckTransform
            or CardSelectKind.DeckEnchant
            or CardSelectKind.DeckRemoval
            or CardSelectKind.DeckGeneric;
        bool cancelable = isDeckKind && prompt.HasPrefs && prompt.Prefs.Cancelable;

        List<CardModel> picked = new List<CardModel>(Math.Max(1, effMax));
        bool modelResolved = false;

        if (SpireNetRuntime.Instance.TryGetInferenceServices(
                out var tokenizer,
                out var worker,
                out var vocab,
                out var removalTable,
                out bool commitSelect,
                out string rulesMode,
                out bool maskRewardRelicBeforeCard,
                out bool maskDominatedPotionDiscard,
                out _)
            && tokenizer != null
            && worker != null
            && vocab != null)
        {
            using var timeoutCts = new CancellationTokenSource(TimeSpan.FromSeconds(2));
            var choiceBan = new CycleBanState(
                vocab,
                commitSelect: commitSelect,
                removal: removalTable,
                mode: rulesMode,
                maskRewardRelicBeforeCard: maskRewardRelicBeforeCard,
                maskDominatedPotionDiscard: maskDominatedPotionDiscard);

            int maxSteps = Math.Clamp(effMax + 2, 1, 12);
            try
            {
                for (int step = 0; step < maxSteps; step++)
                {
                    if (timeoutCts.IsCancellationRequested)
                    {
                        break;
                    }

                    LiveFrameSnapshot? snap = await GameThread.InvokeAsync(() =>
                    {
                        if (!ReferenceEquals(RunManager.Instance?.DebugOnlyGetState(), run))
                        {
                            return null;
                        }
                        return LiveFrameCapture.CaptureRemoteCardSelectFrame(run, player, seatIdx, prompt, raw, picked);
                    });

                    if (snap == null || snap.Bindings.Count == 0)
                    {
                        break;
                    }

                    ObsFrame frame = ObsFrame.Parse(snap.FrameBytes);
                    SpireSample sample = tokenizer.Encode(frame);
                    choiceBan.Observe(frame, sample);
                    int[] banned = choiceBan.ActiveBans;
                    CollatedBatch batch = tokenizer.Collate(sample);

                    long gen = Interlocked.Increment(ref _inferenceGeneration);
                    InferenceResult? result = await InferAsync(
                        worker,
                        gen,
                        batch,
                        sample.NActions,
                        banned,
                        $"bot_choice:{seatIdx}",
                        timeoutCts.Token);

                    if (result == null || result.ChosenAction < 0 || result.ChosenAction >= snap.Bindings.Count)
                    {
                        break;
                    }

                    var binding = snap.Bindings[result.ChosenAction];
                    SpireNetRuntime.Instance.RecordDecision(
                        "coop_bot_choice",
                        seatIdx,
                        snap.Kind.ToString(),
                        snap.FrameBytes,
                        result.ChosenAction,
                        binding.Label,
                        result);
                    try
                    {
                        choiceBan.Record(frame, result.ChosenAction);
                    }
                    catch (Exception ex)
                    {
                        Log.Warn($"VirtualBot remote choice CycleBan.Record failed: {ex.GetType().Name}: {ex.Message}");
                    }

                    if (binding.Kind == SpireActionKind.SelectDeckCard && binding.Card != null)
                    {
                        bool alreadyPicked = false;
                        for (int k = 0; k < picked.Count; k++)
                        {
                            if (ReferenceEquals(picked[k], binding.Card))
                            {
                                alreadyPicked = true;
                                break;
                            }
                        }
                        if (!alreadyPicked)
                        {
                            picked.Add(binding.Card);
                        }
                        modelResolved = true;
                        if (picked.Count >= effMax)
                        {
                            break;
                        }
                    }
                    else if (binding.Kind == SpireActionKind.ConfirmSelection)
                    {
                        modelResolved = true;
                        break;
                    }
                    else if (binding.Kind == SpireActionKind.SkipCardSelection)
                    {
                        if (effMin == 0 || cancelable)
                        {
                            picked.Clear();
                            modelResolved = true;
                        }
                        break;
                    }
                    else
                    {
                        break;
                    }
                }
            }
            catch (OperationCanceledException)
            {
            }
            catch (Exception ex)
            {
                Log.Warn($"{LogPrefix} Model remote choice failed for {prompt.InnerEntry}: {ex.Message}");
            }
        }

        bool emptyAllowed = effMin == 0 || cancelable;
        if (!modelResolved || (picked.Count < effMin && !(picked.Count == 0 && emptyAllowed)))
        {
            int targetCount = modelResolved ? effMin : Math.Max(effMin, effMax > 0 ? 1 : 0);
            targetCount = Math.Min(raw.Count, targetCount);
            for (int i = 0; i < raw.Count && picked.Count < targetCount; i++)
            {
                bool exists = false;
                for (int k = 0; k < picked.Count; k++)
                {
                    if (ReferenceEquals(picked[k], raw[i]))
                    {
                        exists = true;
                        break;
                    }
                }
                if (!exists)
                {
                    picked.Add(raw[i]);
                }
            }
        }

        PlayerChoiceResult choiceResult;
        try
        {
            choiceResult = EncodeRemoteChoice(prompt, raw, picked);
            Log.Info($"{LogPrefix} {(modelResolved ? "Model" : "Fallback")} selected {picked.Count}/{raw.Count} card(s) for bot {botId} ({prompt.InnerEntry}, pile={prompt.PileType}).");
        }
        catch (Exception ex)
        {
            Log.Warn($"{LogPrefix} Failed to encode remote choice for {prompt.InnerEntry}: {ex.Message}");
            choiceResult = FallbackChoiceForPrompt(prompt);
        }

        SendRemoteChoiceNextFrame(botId, choiceId, choiceResult.ToNetData(), expectedRun: run);
    }

    private static void SendRemoteChoiceNextFrame(
        ulong botId,
        uint choiceId,
        NetPlayerChoiceResult netResult,
        RunState? expectedRun)
    {
        _ = GameThread.InvokeAsync(async () =>
        {
            await GameThread.WaitForNextFrameAsync();
            var rm = RunManager.Instance;
            if (rm?.NetService is not NetHostGameService host)
            {
                return;
            }
            if (expectedRun != null && !ReferenceEquals(rm.DebugOnlyGetState(), expectedRun))
            {
                return;
            }
            var msg = new PlayerChoiceMessage
            {
                choiceId = choiceId,
                result = netResult,
            };
            host._messageBus.SendMessageToAllHandlers(msg, botId);
            if (msg.ShouldBroadcast)
            {
                host.BroadcastMessage(msg, excludePeerId: botId, channel: 0, overrideSenderId: botId);
            }
        });
    }

    private static PlayerChoiceResult BuildFallbackChoiceResult(SelectionPrompt prompt, List<CardModel> raw)
    {
        try
        {
            int min = Math.Max(0, prompt.ExpectMin);
            int max = Math.Max(min, prompt.ExpectMax);
            int desired = Math.Max(min, max > 0 ? 1 : 0);
            int count = Math.Min(raw.Count, desired);
            var picked = new List<CardModel>(count);
            for (int i = 0; i < count; i++)
            {
                picked.Add(raw[i]);
            }
            return EncodeRemoteChoice(prompt, raw, picked);
        }
        catch (Exception ex)
        {
            Log.Warn($"{LogPrefix} Failed to encode fallback remote choice for {prompt.InnerEntry}: {ex.Message}");
            return FallbackChoiceForPrompt(prompt);
        }
    }

    private static PlayerChoiceResult EncodeRemoteChoice(SelectionPrompt prompt, IReadOnlyList<CardModel> raw, IReadOnlyList<CardModel> picked)
    {
        return prompt.InnerEntry switch
        {
            CardSelectEntry.CombatPile => PlayerChoiceResult.FromMutableCombatCards(picked),
            CardSelectEntry.HandForDiscard => PlayerChoiceResult.FromMutableCombatCards(picked),
            CardSelectEntry.DeckForRemoval => PlayerChoiceResult.FromMutableDeckCards(picked),
            CardSelectEntry.DeckForEnchantment => PlayerChoiceResult.FromMutableDeckCards(picked),
            CardSelectEntry.DeckForEnchantmentFiltered => PlayerChoiceResult.FromMutableDeckCards(picked),
            _ => RemoteCandidates.Encode(prompt, raw, picked),
        };
    }

    private static PlayerChoiceResult FallbackChoiceForPrompt(SelectionPrompt prompt)
    {
        return prompt.InnerEntry switch
        {
            CardSelectEntry.CombatPile or CardSelectEntry.CombatPileFiltered or CardSelectEntry.Hand or CardSelectEntry.HandForDiscard
                => PlayerChoiceResult.FromMutableCombatCards(Array.Empty<CardModel>()),
            CardSelectEntry.HandForUpgrade
                => PlayerChoiceResult.FromMutableCombatCard(null),
            CardSelectEntry.DeckForUpgrade or CardSelectEntry.DeckForTransformation or CardSelectEntry.DeckForEnchantment
                or CardSelectEntry.DeckForEnchantmentFiltered or CardSelectEntry.DeckForEnchantmentCards
                or CardSelectEntry.DeckForRemoval or CardSelectEntry.DeckGeneric
                => PlayerChoiceResult.FromMutableDeckCards(Array.Empty<CardModel>()),
            CardSelectEntry.SimpleGrid or CardSelectEntry.SimpleGridForRewards
                => PlayerChoiceResult.FromIndexes(new List<int>()),
            _ => PlayerChoiceResult.FromIndex(0),
        };
    }

    public void OnLocalPlayerActReady()
    {
        _ = GameThread.InvokeAsync(async () =>
        {
            await GameThread.WaitForNextFrameAsync();
            var rm = RunManager.Instance;
            var run = rm?.DebugOnlyGetState();
            if (rm?.NetService is not NetHostGameService host || run == null)
            {
                return;
            }
            foreach (var player in run.Players)
            {
                if (!VirtualBotIds.IsVirtualBot(player.NetId))
                {
                    continue;
                }
                var voteAction = new VoteToMoveToNextActAction(player, run.CurrentActIndex);
                var msg = new RequestEnqueueActionMessage
                {
                    action = voteAction.ToNetAction(),
                    location = rm.RunLocationTargetedBuffer.CurrentLocation,
                };
                host._messageBus.SendMessageToAllHandlers(msg, player.NetId);
                if (msg.ShouldBroadcast)
                {
                    host.BroadcastMessage(msg, excludePeerId: player.NetId, channel: 0, overrideSenderId: player.NetId);
                }
            }
        });
    }

    public void OnRewardsBeforeLeavingRoom(RewardsSetSynchronizer rss)
    {
        var rm = RunManager.Instance;
        var run = rm?.DebugOnlyGetState();
        if (rm?.NetService is not NetHostGameService host || run == null)
        {
            return;
        }
        var loc = rm.RunLocationTargetedBuffer.CurrentLocation;
        foreach (var player in run.Players)
        {
            if (!VirtualBotIds.IsVirtualBot(player.NetId))
            {
                continue;
            }
            var state = rss.GetRewardStateForPlayer(player);
            var stack = state?.rewardsStack;
            if (stack == null || stack.Count == 0)
            {
                continue;
            }
            var seen = new HashSet<int>();
            var setIds = new List<int>(stack.Count);
            for (int idx = stack.Count - 1; idx >= 0; idx--)
            {
                int setId = stack[idx].set.Id;
                if (seen.Add(setId))
                {
                    setIds.Add(setId);
                }
            }
            for (int idx = 0; idx < setIds.Count; idx++)
            {
                var msg = new RewardSetSkippedMessage
                {
                    location = loc,
                    setId = setIds[idx],
                };
                host._messageBus.SendMessageToAllHandlers(msg, player.NetId);
                if (msg.ShouldBroadcast)
                {
                    host.BroadcastMessage(msg, excludePeerId: player.NetId, channel: 0, overrideSenderId: player.NetId);
                }
            }
        }
    }

    public void OnRestSiteBeforeExited(RestSiteSynchronizer sync)
    {
        var rm = RunManager.Instance;
        var run = rm?.DebugOnlyGetState();
        if (rm?.NetService is not NetHostGameService host || run == null)
        {
            return;
        }
        var loc = rm.RunLocationTargetedBuffer.CurrentLocation;
        foreach (var player in run.Players)
        {
            if (!VirtualBotIds.IsVirtualBot(player.NetId))
            {
                continue;
            }
            var options = sync.GetOptionsForPlayer(player);
            if (options == null || options.Count == 0)
            {
                continue;
            }
            var msg = new RestSiteSkippedMessage
            {
                Location = loc,
            };
            host._messageBus.SendMessageToAllHandlers(msg, player.NetId);
            if (msg.ShouldBroadcast)
            {
                host.BroadcastMessage(msg, excludePeerId: player.NetId, channel: 0, overrideSenderId: player.NetId);
            }
        }
    }

    public void OnRemoteCrystalSphereStarted(ulong botId)
    {
        _ = GameThread.InvokeAsync(async () =>
        {
            await GameThread.WaitForNextFrameAsync();
            var rm = RunManager.Instance;
            if (rm?.NetService is not NetHostGameService host)
            {
                return;
            }
            var msg = new CrystalSphereRewardsMessage
            {
                Location = rm.RunLocationTargetedBuffer.CurrentLocation,
            };
            host._messageBus.SendMessageToAllHandlers(msg, botId);
            if (msg.ShouldBroadcast)
            {
                host.BroadcastMessage(msg, excludePeerId: botId, channel: 0, overrideSenderId: botId);
            }
        });
    }

    private void OnActionEnqueued(GameAction action)
    {
        if (VirtualBotIds.IsVirtualBot(action.OwnerId))
        {
            return;
        }
        if (action is VoteToMoveToNextActAction)
        {
            OnLocalPlayerActReady();
            return;
        }
        if (action is not ReadyToBeginEnemyTurnAction)
        {
            return;
        }

        _ = GameThread.InvokeAsync(async () =>
        {
            await GameThread.WaitForNextFrameAsync();
            var rm = RunManager.Instance;
            var run = rm?.DebugOnlyGetState();
            if (rm?.NetService is not NetHostGameService host || run == null)
            {
                return;
            }
            foreach (var player in run.Players)
            {
                if (!VirtualBotIds.IsVirtualBot(player.NetId))
                {
                    continue;
                }
                var readyAction = new ReadyToBeginEnemyTurnAction(player);
                var msg = new RequestEnqueueActionMessage
                {
                    action = readyAction.ToNetAction(),
                    location = rm.RunLocationTargetedBuffer.CurrentLocation,
                };
                host._messageBus.SendMessageToAllHandlers(msg, player.NetId);
                if (msg.ShouldBroadcast)
                {
                    host.BroadcastMessage(msg, excludePeerId: player.NetId, channel: 0, overrideSenderId: player.NetId);
                }
            }
        });
    }

    private void DetachQueueLocked()
    {
        if (_hookedQueue != null)
        {
            _hookedQueue.ActionEnqueued -= OnActionEnqueued;
            _hookedQueue = null;
        }
    }

    private (bool HasBots, VirtualBotSeat? Seat, LiveFrameSnapshot? Snapshot, int HostVoteActionIndex, bool HostHasVoted, bool MoreReadySeats)
        SyncAndCaptureNextSeatOnGameThread(
            VocabCatalog vocab,
            RemovalRuleTable? removalTable,
            bool commitSelect,
            string rulesMode,
            bool maskRewardRelicBeforeCard,
            bool maskDominatedPotionDiscard,
            long modelGeneration)
    {
        long tInner = PerfMonitor.Start();
        try
        {
            var rm = RunManager.Instance;
            var run = rm?.DebugOnlyGetState();
            if (rm?.NetService is not NetHostGameService host || !host.IsConnected || run == null || run.Players.Count <= 1)
            {
                lock (_gate)
                {
                    if (_seats.Count > 0 || _trackedRun != null)
                    {
                        DetachQueueLocked();
                        _seats.Clear();
                        _trackedRun = null;
                    }
                }
                return (false, null, null, -1, false, false);
            }

            VirtualBotSeat? chosenSeat = null;
            bool moreReady = false;
            DateTime nowUtc = DateTime.UtcNow;

            lock (_gate)
            {
                if (!ReferenceEquals(_trackedRun, run))
                {
                    DetachQueueLocked();
                    _seats.Clear();
                    _trackedRun = run;
                    _lastModelGeneration = modelGeneration;
                }
                if (!ReferenceEquals(_hookedQueue, rm.ActionQueueSet))
                {
                    DetachQueueLocked();
                    if (rm.ActionQueueSet != null)
                    {
                        _hookedQueue = rm.ActionQueueSet;
                        _hookedQueue.ActionEnqueued += OnActionEnqueued;
                    }
                }

                bool modelChanged = _lastModelGeneration != modelGeneration;
                if (modelChanged)
                {
                    _lastModelGeneration = modelGeneration;
                }

                Span<ulong> activeIds = stackalloc ulong[4];
                int activeCount = 0;
                int playerCount = Math.Min(run.Players.Count, 4);
                for (int i = 0; i < playerCount; i++)
                {
                    var p = run.Players[i];
                    if (!VirtualBotIds.TryGetSlotIndex(p.NetId, out int slot))
                    {
                        continue;
                    }
                    activeIds[activeCount++] = p.NetId;
                    string charId = p.Character?.Id?.Entry ?? VirtualBotIds.NormalizeCharacterId(null, slot);

                    VirtualBotSeat? existing = null;
                    for (int k = 0; k < _seats.Count; k++)
                    {
                        if (_seats[k].NetId == p.NetId)
                        {
                            existing = _seats[k];
                            break;
                        }
                    }

                    if (existing == null)
                    {
                        var ban = new CycleBanState(
                            vocab,
                            commitSelect: commitSelect,
                            removal: removalTable,
                            mode: rulesMode,
                            maskRewardRelicBeforeCard: maskRewardRelicBeforeCard,
                            maskDominatedPotionDiscard: maskDominatedPotionDiscard);
                        _seats.Add(new VirtualBotSeat(slot, p.NetId, i, charId, ban, SpireNetRuntime.Instance.StallThreshold));
                        Log.Info($"{LogPrefix} Attached virtual bot seat {i} ({charId}, netId={p.NetId}).");
                    }
                    else
                    {
                        existing.SeatIndex = i;
                        existing.CharacterId = charId;
                        if (modelChanged)
                        {
                            existing.CycleBan = new CycleBanState(
                                vocab,
                                commitSelect: commitSelect,
                                removal: removalTable,
                                mode: rulesMode,
                                maskRewardRelicBeforeCard: maskRewardRelicBeforeCard,
                                maskDominatedPotionDiscard: maskDominatedPotionDiscard);
                            existing.StallGuard.Reset();
                        }
                    }
                }

                for (int k = _seats.Count - 1; k >= 0; k--)
                {
                    bool found = false;
                    ulong id = _seats[k].NetId;
                    for (int a = 0; a < activeCount; a++)
                    {
                        if (activeIds[a] == id)
                        {
                            found = true;
                            break;
                        }
                    }
                    if (!found)
                    {
                        _seats.RemoveAt(k);
                    }
                }

                if (_seats.Count == 0)
                {
                    return (false, null, null, -1, false, false);
                }

                _seats.Sort(static (a, b) => a.SeatIndex.CompareTo(b.SeatIndex));

                int seatCount = _seats.Count;
                int startIdx = _roundRobinIndex % seatCount;
                for (int offset = 0; offset < seatCount; offset++)
                {
                    int idx = (startIdx + offset) % seatCount;
                    var candidate = _seats[idx];
                    if (nowUtc < candidate.CooldownUntilUtc)
                    {
                        continue;
                    }
                    if (chosenSeat == null)
                    {
                        chosenSeat = candidate;
                        _roundRobinIndex = (idx + 1) % seatCount;
                    }
                    else
                    {
                        moreReady = true;
                        break;
                    }
                }
            }

            if (chosenSeat == null)
            {
                return (true, null, null, -1, false, false);
            }

            bool openedChest = chosenSeat.HasOpenedChestThisFloor(run);
            var snap = LiveFrameCapture.CaptureRemoteSeatFrame(chosenSeat.SeatIndex, openedChest);
            if (snap == null || snap.Bindings.Count == 0)
            {
                return (true, chosenSeat, null, -1, false, moreReady);
            }

            int hostVoteIdx = -1;
            bool hostHasVoted = false;
            if (snap.Kind == DecisionKind.Map && run.Players.Count > 0)
            {
                var hostVote = rm.MapSelectionSynchronizer?.GetVote(run.Players[0]);
                if (hostVote.HasValue)
                {
                    hostHasVoted = true;
                    for (int i = 0; i < snap.Bindings.Count; i++)
                    {
                        if (snap.Bindings[i].MapPoint?.coord == hostVote.Value.coord)
                        {
                            hostVoteIdx = i;
                            break;
                        }
                    }
                }
            }

            return (true, chosenSeat, snap, hostVoteIdx, hostHasVoted, moreReady);
        }
        finally
        {
            PerfMonitor.Record("bot.cap.gt", PerfMonitor.ElapsedMs(tInner), 20.0);
        }
    }

    private async Task BotLoopAsync(CancellationToken ct)
    {
        int nextDelayMs = 150;
        int consecutiveIdlePolls = 0;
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

            nextDelayMs = 150;

            if (SpireNetRuntime.Instance.IsPaused)
            {
                continue;
            }

            if (!SpireNetRuntime.Instance.TryGetInferenceServices(
                    out var tokenizer,
                    out var worker,
                    out var vocab,
                    out var removalTable,
                    out bool commitSelect,
                    out string rulesMode,
                    out bool maskRewardRelicBeforeCard,
                    out bool maskDominatedPotionDiscard,
                    out long modelGeneration)
                || tokenizer == null
                || worker == null
                || vocab == null)
            {
                nextDelayMs = 500;
                continue;
            }

            (bool HasBots, VirtualBotSeat? Seat, LiveFrameSnapshot? Snapshot, int HostVoteActionIndex, bool HostHasVoted, bool MoreReadySeats) polled;
            long tCap = PerfMonitor.Start();
            try
            {
                polled = await GameThread.InvokeAsync(() =>
                    SyncAndCaptureNextSeatOnGameThread(
                        vocab,
                        removalTable,
                        commitSelect,
                        rulesMode,
                        maskRewardRelicBeforeCard,
                        maskDominatedPotionDiscard,
                        modelGeneration));
                if (polled.HasBots)
                {
                    PerfMonitor.Record("bot.cap.wait", PerfMonitor.ElapsedMs(tCap), 80.0);
                }
            }
            catch (Exception ex)
            {
                Log.Warn($"SyncAndCaptureNextSeatOnGameThread failed: {ex.GetType().Name}: {ex.Message}");
                continue;
            }

            if (!polled.HasBots)
            {
                nextDelayMs = 1000;
                continue;
            }

            if (polled.Seat == null)
            {
                continue;
            }

            if (polled.Snapshot == null || polled.Snapshot.Bindings.Count == 0)
            {
                polled.Seat.Status = "Waiting";
                if (polled.MoreReadySeats)
                {
                    nextDelayMs = 35;
                }
                continue;
            }

            bool acted = await StepCapturedSeatAsync(
                polled.Seat,
                polled.Snapshot,
                polled.HostVoteActionIndex,
                polled.HostHasVoted,
                tokenizer,
                worker,
                ct);

            if (acted)
            {
                consecutiveIdlePolls = 0;
            }
            else
            {
                consecutiveIdlePolls++;
            }

            if (polled.MoreReadySeats && consecutiveIdlePolls < 4)
            {
                nextDelayMs = acted ? 25 : 40;
            }
            else if (polled.MoreReadySeats)
            {
                nextDelayMs = 150;
            }
        }
    }

    private async Task<bool> StepCapturedSeatAsync(
        VirtualBotSeat seat,
        LiveFrameSnapshot snapshot,
        int hostVoteActionIndex,
        bool hostHasVoted,
        SpireFrameTokenizer tokenizer,
        InferenceWorker worker,
        CancellationToken ct)
    {
        int chosenIdx = -1;

        if (snapshot.Kind == DecisionKind.Map)
        {
            var voteMode = SpireNetRuntime.Instance.MapVoteMode;
            if (MapVoteResolver.ShouldWaitForHost(voteMode, hostHasVoted))
            {
                seat.Status = "Waiting for host map vote";
                return false;
            }
            if (MapVoteResolver.TryResolveForcedAction(voteMode, hostVoteActionIndex, out int forcedIdx)
                && forcedIdx < snapshot.Bindings.Count)
            {
                chosenIdx = forcedIdx;
            }
        }

        ObsFrame? frame = null;
        InferenceResult? result = null;
        if (chosenIdx < 0)
        {
            SpireSample sample;
            int[] banned;
            string stateKeyHex;
            try
            {
                frame = ObsFrame.Parse(snapshot.FrameBytes);
                sample = tokenizer.Encode(frame);
                seat.CycleBan.Observe(frame, sample);
                banned = seat.CycleBan.ActiveBans;
                stateKeyHex = seat.CycleBan.LastStateKeyHex ?? CycleBanState.ComputeStateKeyHex(sample);
            }
            catch (Exception ex)
            {
                seat.Status = $"Tokenize error: {ex.Message}";
                return false;
            }

            if (seat.StallGuard.RecordState(stateKeyHex))
            {
                seat.StallGuard.Reset();
                seat.CooldownUntilUtc = DateTime.UtcNow.AddSeconds(1.5);
                seat.Status = "Stall backoff";
                return false;
            }

            try
            {
                var batch = tokenizer.Collate(sample);
                long gen = Interlocked.Increment(ref _inferenceGeneration);
                result = await InferAsync(worker, gen, batch, sample.NActions, banned, $"bot:{seat.SeatIndex}", ct);
                if (result != null)
                {
                    PerfMonitor.Record("bot.infer", result.LatencyMs, 150.0);
                }
            }
            catch (OperationCanceledException)
            {
                return false;
            }
            catch (Exception ex)
            {
                seat.Status = $"Inference error: {ex.Message}";
                return false;
            }

            if (result == null || result.ChosenAction < 0 || result.ChosenAction >= snapshot.Bindings.Count)
            {
                return false;
            }
            chosenIdx = result.ChosenAction;
        }

        var binding = snapshot.Bindings[chosenIdx];
        SpireNetRuntime.Instance.RecordDecision(
            "coop_bot",
            seat.SeatIndex,
            snapshot.Kind.ToString(),
            snapshot.FrameBytes,
            chosenIdx,
            binding.Label,
            result);
        seat.Status = $"Acting: {binding.Label}";
        try
        {
            bool ok = await GameThread.InvokeAsync(() =>
            {
                long tExec = PerfMonitor.Start();
                try
                {
                    var rm = RunManager.Instance;
                    var run = rm?.DebugOnlyGetState();
                    if (rm?.NetService is not NetHostGameService host || run == null)
                    {
                        return false;
                    }
                    if (seat.SeatIndex < 0 || seat.SeatIndex >= run.Players.Count)
                    {
                        return false;
                    }
                    var player = run.Players[seat.SeatIndex];
                    return seat.ExecuteBotAction(host, rm, run, player, binding);
                }
                finally
                {
                    PerfMonitor.Record("bot.exec.gt", PerfMonitor.ElapsedMs(tExec), 20.0);
                }
            });
            if (ok)
            {
                if (frame != null)
                {
                    try
                    {
                        seat.CycleBan.Record(frame, chosenIdx);
                    }
                    catch (Exception ex)
                    {
                        Log.Warn($"VirtualBot CycleBan.Record failed: {ex.GetType().Name}: {ex.Message}");
                    }
                }
                seat.StallGuard.RecordSuccess();
                seat.Status = $"Done: {binding.Label}";
                return true;
            }
            if (seat.StallGuard.RecordFailure())
            {
                seat.StallGuard.Reset();
                seat.CooldownUntilUtc = DateTime.UtcNow.AddMilliseconds(600);
            }
            seat.Status = $"Skipped: {binding.Label}";
            return false;
        }
        catch (Exception ex)
        {
            seat.Status = $"Exec error: {ex.Message}";
            Log.Warn($"{LogPrefix} Bot seat {seat.SeatIndex} action {binding.Label} failed: {ex.Message}");
            return false;
        }
    }

    private static async Task<InferenceResult?> InferAsync(
        InferenceWorker worker,
        long generation,
        CollatedBatch batch,
        int nActions,
        IReadOnlyCollection<int> bannedActions,
        string sourceKey,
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
            temperature: 0f,
            topK: 3,
            sourceKey: sourceKey);
        return await tcs.Task.ConfigureAwait(false);
    }
}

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
    private RunState? _trackedRun;
    private ActionQueueSet? _hookedQueue;
    private CancellationTokenSource? _cts;
    private Task? _loopTask;
    private long _inferenceGeneration;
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
                var configured = SpireNetRuntime.Instance.CoopBotCharacters;
                if (slot >= 0 && slot < configured.Length)
                {
                    charId = configured[slot];
                }
            }
            return VirtualBotIds.FormatDisplayName(netId, charId);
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
        var netResult = BuildRemoteChoiceResult(player).ToNetData();
        _ = GameThread.InvokeAsync(async () =>
        {
            await GameThread.WaitForNextFrameAsync();
            var rm = RunManager.Instance;
            if (rm?.NetService is not NetHostGameService host)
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

    private static PlayerChoiceResult BuildRemoteChoiceResult(Player player)
    {
        SelectionPrompt? prompt = SelectionCapture.Current;
        if (prompt == null || prompt.Asked || !ReferenceEquals(prompt.Player, player))
        {
            return PlayerChoiceResult.FromIndex(0);
        }

        prompt.Asked = true;
        try
        {
            List<CardModel> raw = RemoteCandidates.Rebuild(prompt) ?? new List<CardModel>();
            int min = Math.Max(0, prompt.ExpectMin);
            int max = Math.Max(min, prompt.ExpectMax);
            int desired = Math.Max(min, max > 0 ? 1 : 0);
            int count = Math.Min(raw.Count, desired);
            var picked = new List<CardModel>(count);
            for (int i = 0; i < count; i++)
            {
                picked.Add(raw[i]);
            }
            Log.Info($"{LogPrefix} Auto-selecting {picked.Count}/{raw.Count} card(s) for bot {player.NetId} ({prompt.InnerEntry}, pile={prompt.PileType}).");
            return EncodeRemoteChoice(prompt, raw, picked);
        }
        catch (Exception ex)
        {
            Log.Warn($"{LogPrefix} Failed to encode remote choice for {prompt.InnerEntry}: {ex.Message}");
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

    private bool SyncRosterOnGameThread(
        VocabCatalog vocab,
        RemovalRuleTable? removalTable,
        bool maskRewardRelicBeforeCard)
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
            return false;
        }

        lock (_gate)
        {
            if (!ReferenceEquals(_trackedRun, run))
            {
                DetachQueueLocked();
                _seats.Clear();
                _trackedRun = run;
                if (rm.ActionQueueSet != null)
                {
                    _hookedQueue = rm.ActionQueueSet;
                    _hookedQueue.ActionEnqueued += OnActionEnqueued;
                }
            }

            var activeIds = new HashSet<ulong>();
            for (int i = 0; i < run.Players.Count; i++)
            {
                var p = run.Players[i];
                if (!VirtualBotIds.TryGetSlotIndex(p.NetId, out int slot))
                {
                    continue;
                }
                activeIds.Add(p.NetId);
                string charId = p.Character?.Id?.Entry ?? VirtualBotIds.NormalizeCharacterId(null, slot);

                var existing = _seats.Find(s => s.NetId == p.NetId);
                if (existing == null)
                {
                    var ban = new CycleBanState(
                        vocab,
                        commitSelect: true,
                        removal: removalTable,
                        mode: "free",
                        maskRewardRelicBeforeCard: maskRewardRelicBeforeCard);
                    _seats.Add(new VirtualBotSeat(slot, p.NetId, i, charId, ban, SpireNetRuntime.Instance.StallThreshold));
                    Log.Info($"{LogPrefix} Attached virtual bot seat {i} ({charId}, netId={p.NetId}).");
                }
                else
                {
                    existing.SeatIndex = i;
                    existing.CharacterId = charId;
                }
            }

            _seats.RemoveAll(s => !activeIds.Contains(s.NetId));
            _seats.Sort(static (a, b) => a.SeatIndex.CompareTo(b.SeatIndex));
            return _seats.Count > 0;
        }
    }

    private async Task BotLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            try
            {
                await Task.Delay(150, ct);
            }
            catch (OperationCanceledException)
            {
                return;
            }

            if (SpireNetRuntime.Instance.IsPaused)
            {
                continue;
            }

            if (!SpireNetRuntime.Instance.TryGetInferenceServices(
                    out var tokenizer,
                    out var worker,
                    out var vocab,
                    out var removalTable,
                    out bool maskRewardRelicBeforeCard)
                || tokenizer == null
                || worker == null
                || vocab == null)
            {
                continue;
            }

            bool hasBots;
            try
            {
                hasBots = await GameThread.InvokeAsync(() =>
                    SyncRosterOnGameThread(vocab, removalTable, maskRewardRelicBeforeCard));
            }
            catch (Exception ex)
            {
                Log.Warn($"SyncRosterOnGameThread failed: {ex.GetType().Name}: {ex.Message}");
                continue;
            }

            if (!hasBots)
            {
                continue;
            }

            VirtualBotSeat? seat;
            lock (_gate)
            {
                if (_seats.Count == 0)
                {
                    continue;
                }
                int idx = _roundRobinIndex % _seats.Count;
                _roundRobinIndex = (idx + 1) % _seats.Count;
                seat = _seats[idx];
            }

            if (DateTime.UtcNow < seat.CooldownUntilUtc)
            {
                continue;
            }

            await StepSeatAsync(seat, tokenizer, worker, ct);
        }
    }

    private async Task StepSeatAsync(
        VirtualBotSeat seat,
        SpireFrameTokenizer tokenizer,
        InferenceWorker worker,
        CancellationToken ct)
    {
        (LiveFrameSnapshot? Snapshot, int HostVoteActionIndex, bool HostHasVoted) captured;
        long tCap = PerfMonitor.Start();
        try
        {
            captured = await GameThread.InvokeAsync<(LiveFrameSnapshot?, int, bool)>(() =>
            {
                long tInner = PerfMonitor.Start();
                try
                {
                    var rm = RunManager.Instance;
                    var run = rm?.DebugOnlyGetState();
                    if (rm == null || run == null)
                    {
                        return (null, -1, false);
                    }

                    bool openedChest = seat.HasOpenedChestThisFloor(run);
                    var snap = LiveFrameCapture.CaptureRemoteSeatFrame(seat.SeatIndex, openedChest);
                    if (snap == null || snap.Bindings.Count == 0)
                    {
                        return (null, -1, false);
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

                    return (snap, hostVoteIdx, hostHasVoted);
                }
                finally
                {
                    PerfMonitor.Record("bot.cap.gt", PerfMonitor.ElapsedMs(tInner), 20.0);
                }
            });
            PerfMonitor.Record("bot.cap.wait", PerfMonitor.ElapsedMs(tCap), 80.0);
        }
        catch (Exception ex)
        {
            seat.Status = $"Capture error: {ex.Message}";
            return;
        }

        if (captured.Snapshot == null || captured.Snapshot.Bindings.Count == 0)
        {
            seat.Status = "Waiting";
            return;
        }

        var snapshot = captured.Snapshot;
        int chosenIdx = -1;

        if (snapshot.Kind == DecisionKind.Map)
        {
            var voteMode = SpireNetRuntime.Instance.MapVoteMode;
            if (MapVoteResolver.ShouldWaitForHost(voteMode, captured.HostHasVoted))
            {
                seat.Status = "Waiting for host map vote";
                return;
            }
            if (MapVoteResolver.TryResolveForcedAction(voteMode, captured.HostVoteActionIndex, out int forcedIdx)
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
            try
            {
                frame = ObsFrame.Parse(snapshot.FrameBytes);
                sample = tokenizer.Encode(frame);
                seat.CycleBan.Observe(frame, sample);
                banned = seat.CycleBan.ActiveBans;
            }
            catch (Exception ex)
            {
                seat.Status = $"Tokenize error: {ex.Message}";
                return;
            }

            try
            {
                var batch = tokenizer.Collate(sample);
                long gen = Interlocked.Increment(ref _inferenceGeneration);
                result = await InferAsync(worker, gen, batch, sample.NActions, banned, ct);
                if (result != null)
                {
                    PerfMonitor.Record("bot.infer", result.LatencyMs, 150.0);
                }
            }
            catch (OperationCanceledException)
            {
                return;
            }
            catch (Exception ex)
            {
                seat.Status = $"Inference error: {ex.Message}";
                return;
            }

            if (result == null || result.ChosenAction < 0 || result.ChosenAction >= snapshot.Bindings.Count)
            {
                return;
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
            seat.Status = ok ? $"Done: {binding.Label}" : $"Skipped: {binding.Label}";
        }
        catch (Exception ex)
        {
            seat.Status = $"Exec error: {ex.Message}";
            Log.Warn($"{LogPrefix} Bot seat {seat.SeatIndex} action {binding.Label} failed: {ex.Message}");
        }
    }

    private static async Task<InferenceResult?> InferAsync(
        InferenceWorker worker,
        long generation,
        CollatedBatch batch,
        int nActions,
        IReadOnlyCollection<int> bannedActions,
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
            topK: 3);
        return await tcs.Task.ConfigureAwait(false);
    }
}

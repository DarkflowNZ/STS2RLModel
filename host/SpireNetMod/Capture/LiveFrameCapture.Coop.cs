using System;
using System.Collections.Generic;
using System.Linq;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireHost.Driver.Combat;
using SpireHost.Obs.Encoding;

namespace SpireNetMod.Capture;

internal static partial class LiveFrameCapture
{
    public static LiveFrameSnapshot? CaptureRemoteSeatFrame(int seat, bool hasOpenedChestThisFloor)
    {
        var rm = RunManager.Instance;
        var run = rm?.DebugOnlyGetState();
        if (rm == null || run == null || seat < 0 || seat >= run.Players.Count)
        {
            return null;
        }

        var player = run.Players[seat];
        var encoder = EnsureEncoder();
        var ctx = EnsureRunContext(run);
        var cm = CombatManager.Instance;
        bool inCombat = cm != null && cm.IsInProgress && run.CurrentRoom is CombatRoom;

        if (inCombat && cm != null)
        {
            if (cm.IsPlayerReadyToEndTurn(player))
            {
                return null;
            }
            SyncRunContextState(ctx, run, seat, mapOpen: false, inCombat: true);
            return CaptureCombat(encoder, ctx, cm, rm, run, player, seat, resolveUiNodes: false);
        }

        var rewardSnap = TryCaptureRemoteRewards(encoder, ctx, rm, run, player, seat);
        if (rewardSnap != null)
        {
            return rewardSnap;
        }

        if (run.CurrentRoom is RestSiteRoom)
        {
            SyncRunContextState(ctx, run, seat, mapOpen: false, inCombat: false);
            var restSnap = TryCaptureRemoteRestSite(encoder, ctx, rm, run, player, seat);
            if (restSnap != null)
            {
                return restSnap;
            }
            var restSync = rm.RestSiteSynchronizer;
            if (restSync != null && !restSync.GetChosenOptionIndex(player.NetId).HasValue)
            {
                var remOpts = restSync.GetOptionsForPlayer(player);
                if (remOpts != null && remOpts.Count > 0)
                {
                    return null;
                }
            }
        }

        if (run.CurrentRoom is EventRoom)
        {
            SyncRunContextState(ctx, run, seat, mapOpen: false, inCombat: false);
            var eventSnap = TryCaptureRemoteEvent(encoder, ctx, rm, run, player, seat);
            if (eventSnap != null)
            {
                return eventSnap;
            }
            var ev = rm.EventSynchronizer?.GetEventForPlayer(player);
            if (ev != null && !ev.IsFinished)
            {
                return null;
            }
        }

        if (run.CurrentRoom is TreasureRoom treasureRoom)
        {
            SyncRunContextState(ctx, run, seat, mapOpen: false, inCombat: false);
            var treasureSnap = TryCaptureRemoteTreasure(encoder, ctx, rm, run, treasureRoom, player, seat, hasOpenedChestThisFloor);
            if (treasureSnap != null)
            {
                return treasureSnap;
            }
            var trRelics = rm.TreasureRoomRelicSynchronizer?.CurrentRelics;
            if (trRelics != null && trRelics.Count > 0)
            {
                return null;
            }
        }

        var mapSync = rm.MapSelectionSynchronizer;
        var mapScreen = NMapScreen.Instance;
        bool mapReady = mapScreen != null && GodotObject.IsInstanceValid(mapScreen) && mapScreen.IsTravelEnabled && !mapScreen.IsTraveling;
        if (mapReady && mapSync != null && mapSync.GetVote(player) == null && run.Map != null)
        {
            SyncRunContextState(ctx, run, seat, mapOpen: true, inCombat: false);
            return TryCaptureRemoteMap(encoder, ctx, rm, run, player, seat);
        }

        return null;
    }

    private static LiveFrameSnapshot? TryCaptureRemoteRewards(
        ObsEncoder encoder,
        RunContext ctx,
        RunManager rm,
        RunState run,
        Player player,
        int seat)
    {
        var rewardState = rm.RewardsSetSynchronizer?.GetRewardStateForPlayer(player);
        var stack = rewardState?.rewardsStack;
        if (stack == null || stack.Count == 0)
        {
            return null;
        }

        var top = stack[^1];
        if (top?.set?.Rewards == null || top.completionSource.Task.IsCompleted)
        {
            return null;
        }

        SyncRunContextState(ctx, run, seat, mapOpen: false, inCombat: false);

        var set = top.set;
        var decision = new Decision(DecisionKind.Reward, source: null, actingSeat: seat, context: new RewardContext
        {
            Set = set,
            Terminal = false,
        })
        {
            Episode = ctx,
        };

        var bindingByKey = new Dictionary<(Verb, int), LiveActionBinding>();
        for (int i = 0; i < set.Rewards.Count; i++)
        {
            var rw = set.Rewards[i];
            if (rw.SuccessfullySelected)
            {
                continue;
            }
            if (rw is PotionReward && !player.HasOpenPotionSlots)
            {
                continue;
            }
            decision.Add(Verb.ChooseOption, seat, GameRef.OfReward(rw, i));
            bindingByKey[(Verb.ChooseOption, i)] = new LiveActionBinding
            {
                Kind = SpireActionKind.ClaimReward,
                Seat = seat,
                Label = $"Claim {rw.RewardType}",
                OptionIndex = i,
            };
        }

        if (!set.DisallowSkipping || decision.Actions.Count == 0)
        {
            decision.Add(Verb.Proceed, seat);
            bindingByKey[(Verb.Proceed, -1)] = new LiveActionBinding
            {
                Kind = SpireActionKind.Proceed,
                Seat = seat,
                Label = "Skip Rewards",
                OptionIndex = set.Id,
            };
        }

        if (decision.Actions.Count == 0)
        {
            return null;
        }

        decision.SealForTest(allowAbandon: false);
        var ordered = OrderBindings(decision, bindingByKey);
        return ordered == null ? null : EncodeAndValidate(encoder, decision, ordered, player, seat);
    }

    private static LiveFrameSnapshot? TryCaptureRemoteRestSite(
        ObsEncoder encoder,
        RunContext ctx,
        RunManager rm,
        RunState run,
        Player player,
        int seat)
    {
        var sync = rm.RestSiteSynchronizer;
        if (sync == null || sync.GetChosenOptionIndex(player.NetId).HasValue)
        {
            return null;
        }

        var options = sync.GetOptionsForPlayer(player);
        if (options == null || options.Count == 0)
        {
            return null;
        }

        var restCtx = new RestContext
        {
            Options = options,
            Successes = 0,
        };

        var decision = new Decision(DecisionKind.Rest, source: null, actingSeat: seat, context: restCtx)
        {
            Episode = ctx,
        };

        var bindingByKey = new Dictionary<(Verb, int), LiveActionBinding>();
        for (int i = 0; i < options.Count; i++)
        {
            var opt = options[i];
            if (!opt.IsEnabled)
            {
                continue;
            }
            if (run.Players.Count > 1 && string.Equals(opt.OptionId, "MEND", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }
            decision.Add(Verb.ChooseOption, seat, GameRef.OfRestOption(opt, i));
            bindingByKey[(Verb.ChooseOption, i)] = new LiveActionBinding
            {
                Kind = SpireActionKind.ChooseRestOption,
                Seat = seat,
                Label = opt.OptionId ?? $"Rest {i}",
                OptionIndex = i,
            };
        }

        if (decision.Actions.Count == 0)
        {
            decision.Add(Verb.Proceed, seat);
            bindingByKey[(Verb.Proceed, -1)] = new LiveActionBinding
            {
                Kind = SpireActionKind.Proceed,
                Seat = seat,
                Label = "Skip Rest",
                OptionIndex = -1,
            };
        }

        decision.SealForTest(allowAbandon: false);
        var ordered = OrderBindings(decision, bindingByKey);
        return ordered == null ? null : EncodeAndValidate(encoder, decision, ordered, player, seat);
    }

    private static LiveFrameSnapshot? TryCaptureRemoteEvent(
        ObsEncoder encoder,
        RunContext ctx,
        RunManager rm,
        RunState run,
        Player player,
        int seat)
    {
        var sync = rm.EventSynchronizer;
        var eventModel = sync?.GetEventForPlayer(player);
        if (sync == null || eventModel == null || eventModel.IsFinished)
        {
            return null;
        }

        if (string.Equals(eventModel.Id?.Entry, "THE_ARCHITECT", StringComparison.OrdinalIgnoreCase)
            && run.Players.Count > 1
            && seat != 0)
        {
            var hostEvent = sync.GetEventForPlayer(run.Players[0]);
            if (hostEvent != null && !hostEvent.IsFinished)
            {
                return null;
            }
        }

        if (eventModel.IsShared && sync.GetPlayerVote(player).HasValue)
        {
            return null;
        }

        var options = eventModel.CurrentOptions;
        if (options == null || options.Count == 0)
        {
            return null;
        }

        var eventCtx = new EventContext();
        eventCtx.BeginPage(eventModel);

        var decision = new Decision(DecisionKind.Event, source: null, actingSeat: seat, context: eventCtx)
        {
            Episode = ctx,
        };

        var bindingByKey = new Dictionary<(Verb, int), LiveActionBinding>();
        for (int i = 0; i < options.Count; i++)
        {
            var opt = options[i];
            var info = eventCtx.AddOption(opt, i, willKillPlayer: false);
            if (opt.IsLocked)
            {
                continue;
            }
            info.Legal = true;
            decision.Add(Verb.ChooseOption, seat, GameRef.OfEventOption(opt, i));
            bindingByKey[(Verb.ChooseOption, i)] = new LiveActionBinding
            {
                Kind = SpireActionKind.ChooseEventOption,
                Seat = seat,
                Label = opt.TextKey ?? $"Option {i}",
                OptionIndex = i,
            };
        }

        if (decision.Actions.Count == 0)
        {
            return null;
        }

        decision.SealForTest(allowAbandon: false);
        var ordered = OrderBindings(decision, bindingByKey);
        return ordered == null ? null : EncodeAndValidate(encoder, decision, ordered, player, seat);
    }

    private static LiveFrameSnapshot? TryCaptureRemoteTreasure(
        ObsEncoder encoder,
        RunContext ctx,
        RunManager rm,
        RunState run,
        TreasureRoom treasureRoom,
        Player player,
        int seat,
        bool hasOpenedChestThisFloor)
    {
        var sync = rm.TreasureRoomRelicSynchronizer;
        var relics = sync?.CurrentRelics;
        if (!hasOpenedChestThisFloor && (relics == null || relics.Count == 0))
        {
            var chestCtx = new TreasureContext
            {
                Room = treasureRoom,
                Relics = Array.Empty<RelicModel>(),
                GoldGained = 0,
            };
            var chestDecision = new Decision(
                DecisionKind.Treasure,
                source: null,
                actingSeat: seat,
                subKind: (int)TreasurePhase.Chest,
                context: chestCtx)
            {
                Episode = ctx,
            };
            chestDecision.Add(Verb.OpenChest, seat);
            chestDecision.SealForTest(allowAbandon: false);
            return EncodeAndValidate(
                encoder,
                chestDecision,
                new List<LiveActionBinding>
                {
                    new LiveActionBinding
                    {
                        Kind = SpireActionKind.OpenChest,
                        Seat = seat,
                        Label = "Open Chest",
                    },
                },
                player,
                seat);
        }

        if (sync == null || relics == null || relics.Count == 0 || sync.GetPlayerVote(player).voteReceived)
        {
            return null;
        }

        var relicCtx = new TreasureContext
        {
            Room = treasureRoom,
            Relics = relics,
            GoldGained = 0,
            Finished = false,
        };
        if (run.Players.Count > 1)
        {
            for (int s = 0; s < run.Players.Count; s++)
            {
                var vote = sync.GetPlayerVote(run.Players[s]);
                relicCtx.SeatVotes.Add(vote.voteReceived && vote.index.HasValue ? vote.index.Value : -1);
            }
        }

        var decision = new Decision(
            DecisionKind.Treasure,
            source: null,
            actingSeat: seat,
            subKind: (int)TreasurePhase.Relic,
            context: relicCtx)
        {
            Episode = ctx,
        };

        var bindingByKey = new Dictionary<(Verb, int), LiveActionBinding>();
        for (int i = 0; i < relics.Count; i++)
        {
            decision.Add(Verb.ChooseOption, seat, GameRef.OfTreasureRelic(relics[i], i));
            bindingByKey[(Verb.ChooseOption, i)] = new LiveActionBinding
            {
                Kind = SpireActionKind.ChooseTreasureRelic,
                Seat = seat,
                Label = $"Take {relics[i].Id.Entry}",
                OptionIndex = i,
            };
        }

        decision.SealForTest(allowAbandon: false);
        var ordered = OrderBindings(decision, bindingByKey);
        return ordered == null ? null : EncodeAndValidate(encoder, decision, ordered, player, seat);
    }

    internal static LiveFrameSnapshot? CaptureRemoteCardSelectFrame(
        RunState run,
        Player player,
        int seat,
        SelectionPrompt prompt,
        IReadOnlyList<CardModel> raw,
        IReadOnlyList<CardModel> picked)
    {
        if (raw.Count == 0 || seat < 0 || seat >= run.Players.Count)
        {
            return null;
        }

        var encoder = EnsureEncoder();
        var ctx = EnsureRunContext(run);
        var cm = CombatManager.Instance;
        bool inCombat = cm != null && cm.IsInProgress && run.CurrentRoom is CombatRoom;
        SyncRunContextState(ctx, run, seat, mapOpen: false, inCombat: inCombat);

        int effMin = Math.Clamp(prompt.ExpectMin, 0, raw.Count);
        int effMax = Math.Clamp(Math.Max(effMin, prompt.ExpectMax), 0, raw.Count);
        bool isDeckKind = prompt.Kind is CardSelectKind.DeckUpgrade
            or CardSelectKind.DeckTransform
            or CardSelectKind.DeckEnchant
            or CardSelectKind.DeckRemoval
            or CardSelectKind.DeckGeneric;
        bool cancelable = isDeckKind && prompt.HasPrefs && prompt.Prefs.Cancelable;
        bool canSkip = prompt.Kind == CardSelectKind.ChooseACard ? prompt.CanSkip : (effMin == 0 && !cancelable);
        bool requireConfirm = prompt.HasPrefs && prompt.Prefs.RequireManualConfirmation;

        string promptTable = prompt.HasPrefs ? (prompt.Prefs.Prompt?.LocTable ?? "") : "";
        string promptKey = prompt.HasPrefs ? (prompt.Prefs.Prompt?.LocEntryKey ?? "") : "";
        if (promptKey.Length == 0)
        {
            if (prompt.Kind == CardSelectKind.ChooseACard)
            {
                promptTable = "gameplay_ui";
                promptKey = "CHOOSE_CARD_HEADER";
            }
            else if (prompt.Kind == CardSelectKind.HandUpgrade)
            {
                promptTable = "gameplay_ui";
                promptKey = "CHOOSE_CARD_UPGRADE_HEADER";
            }
        }

        var pickedSet = new HashSet<CardModel>(ReferenceEqualityComparer.Instance);
        for (int i = 0; i < picked.Count; i++)
        {
            pickedSet.Add(picked[i]);
        }

        var selCtx = new CardSelectContext
        {
            Kind = prompt.Kind,
            Entry = prompt.Entry,
            Player = player,
            Options = raw,
            Pile = prompt.PileType,
            MinSelect = effMin,
            MaxSelect = effMax,
            Cancelable = cancelable,
            CanSkip = canSkip,
            RequireManualConfirmation = requireConfirm,
            Prefs = prompt.HasPrefs ? prompt.Prefs : null,
            InCombat = inCombat,
            RawMin = prompt.ExpectMin,
            RawMax = prompt.ExpectMax,
            InstanceCount = raw.Count,
            OptionPicked = new int[raw.Count],
            PromptTable = promptTable,
            PromptKey = promptKey,
            SourceModel = prompt.SourceModel,
            Enchantment = prompt.Enchantment,
            EnchantmentAmount = prompt.EnchantmentAmount,
            CardToTransformation = prompt.CardToTransformation,
        };

        for (int i = 0; i < raw.Count; i++)
        {
            if (pickedSet.Contains(raw[i]))
            {
                selCtx.Picked.Add(raw[i]);
                selCtx.PickedOrdinals.Add(i);
                selCtx.OptionPicked[i] = 1;
            }
        }

        var decision = new Decision(
            DecisionKind.CardSelect,
            source: null,
            actingSeat: seat,
            subKind: (int)prompt.Kind,
            context: selCtx)
        {
            Episode = ctx,
        };

        var bindingByKey = new Dictionary<(Verb, int), LiveActionBinding>();
        if (picked.Count < effMax)
        {
            for (int i = 0; i < raw.Count; i++)
            {
                if (pickedSet.Contains(raw[i]))
                {
                    continue;
                }
                decision.Add(Verb.SelectCard, seat, GameRef.OfCard(raw[i], i));
                bindingByKey[(Verb.SelectCard, i)] = new LiveActionBinding
                {
                    Kind = SpireActionKind.SelectDeckCard,
                    Seat = seat,
                    Label = $"Select {raw[i].Id.Entry}",
                    OptionIndex = i,
                    Card = raw[i],
                };
            }
        }

        if (picked.Count >= effMin && (picked.Count > 0 || (effMin == 0 && !canSkip && !cancelable)))
        {
            decision.Add(Verb.ConfirmSelection, seat);
            bindingByKey[(Verb.ConfirmSelection, -1)] = new LiveActionBinding
            {
                Kind = SpireActionKind.ConfirmSelection,
                Seat = seat,
                Label = "Confirm",
            };
        }

        if (picked.Count == 0 && canSkip)
        {
            decision.Add(Verb.Skip, seat);
            bindingByKey[(Verb.Skip, -1)] = new LiveActionBinding
            {
                Kind = SpireActionKind.SkipCardSelection,
                Seat = seat,
                Label = "Skip",
            };
        }

        if (cancelable)
        {
            decision.Add(Verb.Cancel, seat);
            bindingByKey[(Verb.Cancel, -1)] = new LiveActionBinding
            {
                Kind = SpireActionKind.SkipCardSelection,
                Seat = seat,
                Label = "Cancel",
            };
        }

        if (decision.Actions.Count == 0)
        {
            return null;
        }

        decision.SealForTest(allowAbandon: false);
        var ordered = OrderBindings(decision, bindingByKey);
        return ordered == null ? null : EncodeAndValidate(encoder, decision, ordered, player, seat);
    }

    private static LiveFrameSnapshot? TryCaptureRemoteMap(
        ObsEncoder encoder,
        RunContext ctx,
        RunManager rm,
        RunState run,
        Player player,
        int seat)
    {
        var map = run.Map;
        if (map == null)
        {
            return null;
        }

        var allowedPoints = GetTravelableMapPoints(run);
        if (allowedPoints.Count == 0)
        {
            return null;
        }

        var travelable = new List<MapPoint>(allowedPoints.Count);
        foreach (var pt in allowedPoints)
        {
            travelable.Add(pt);
        }

        if (travelable.Count == 0)
        {
            return null;
        }

        travelable.Sort(static (a, b) =>
        {
            int r = a.coord.row.CompareTo(b.coord.row);
            return r != 0 ? r : a.coord.col.CompareTo(b.coord.col);
        });

        var mapCtx = new MapContext { Map = map };
        foreach (var pt in travelable)
        {
            mapCtx.Travelable.Add(pt);
        }

        if (run.Players.Count > 1)
        {
            var sync = rm.MapSelectionSynchronizer;
            for (int s = 0; s < run.Players.Count; s++)
            {
                var coord = sync?.GetVote(run.Players[s])?.coord;
                mapCtx.SeatVotes.Add(coord.HasValue ? map.GetPoint(coord.Value) : null);
            }
        }

        var decision = new Decision(DecisionKind.Map, source: null, actingSeat: seat, context: mapCtx)
        {
            Episode = ctx,
        };
        for (int i = 0; i < travelable.Count; i++)
        {
            decision.Add(Verb.Travel, seat, GameRef.OfMapPoint(travelable[i]));
        }

        decision.SealForTest(allowAbandon: false);
        var ordered = new List<LiveActionBinding>(decision.Actions.Count);
        for (int i = 0; i < decision.Actions.Count; i++)
        {
            var mp = decision.Actions[i].Source.MapPoint;
            ordered.Add(new LiveActionBinding
            {
                Index = i,
                Kind = SpireActionKind.ChooseMapNode,
                Seat = seat,
                Label = $"{mp.PointType} ({mp.coord.row},{mp.coord.col})",
                OptionIndex = i,
                MapPoint = mp,
            });
        }

        return EncodeAndValidate(encoder, decision, ordered, player, seat);
    }
}

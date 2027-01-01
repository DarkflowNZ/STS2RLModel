using System;
using System.Collections;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using Godot;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Nodes.Screens.TreasureRoomRelic;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireHost.Obs.Encoding;

namespace SpireNetMod.Capture;

internal static partial class LiveFrameCapture
{
    private static LiveFrameSnapshot? EncodeAndValidate(
        ObsEncoder encoder,
        Decision decision,
        List<LiveActionBinding> bindings,
        Player player,
        int seat)
    {
        if (bindings.Count == 0 || bindings.Count != decision.Actions.Count)
        {
            return null;
        }

        for (var i = 0; i < bindings.Count; i++)
        {
            bindings[i].Index = i;
        }

        var prevUnmapped = encoder.Stats.UnmappedActionRefs;
        var prevOrder = encoder.Stats.ActionOrderViolations;
        var prevNetId = LocalContext.NetId;
        try
        {
            encoder.EncodeDecision(decision, _episodeSeq, ++_stepSeq, autoSteps: 0);
        }
        finally
        {
            LocalContext.NetId = prevNetId;
        }

        if (encoder.Stats.UnmappedActionRefs != prevUnmapped || encoder.Stats.ActionOrderViolations != prevOrder)
        {
            return null;
        }

        var payloadSpan = encoder.Payload;
        ulong payloadHash = ComputePayloadHash(payloadSpan);
        _lastPayloadHash = payloadHash;
        if (_skipPayloadHash.HasValue && payloadHash == _skipPayloadHash.Value)
        {
            _lastEncodeSkipped = true;
            return null;
        }

        return new LiveFrameSnapshot
        {
            FrameBytes = payloadSpan.ToArray(),
            Bindings = bindings,
            Character = player.Character?.Id.Entry ?? "IRONCLAD",
            Seat = seat,
            Kind = decision.Kind,
        };
    }

    private static ulong ComputePayloadHash(ReadOnlySpan<byte> payload)
    {
        ulong h = 14695981039346656037UL;
        int len = payload.Length;
        for (int i = 0; i < len; i++)
        {
            if ((i >= 24 && i < 28) || (i >= 56 && i < 60))
            {
                continue;
            }
            h ^= payload[i];
            h *= 1099511628211UL;
        }
        return h == 0 ? 1UL : h;
    }

    private static LiveFrameSnapshot? CaptureOverlay(
        ObsEncoder encoder,
        RunContext ctx,
        IOverlayScreen overlayTop,
        RunState run,
        Player player,
        int seat,
        bool inCombat)
    {
        return overlayTop switch
        {
            NCardRewardSelectionScreen cardRewardScreen => CaptureCardReward(encoder, ctx, cardRewardScreen, player, seat),
            NRewardsScreen rewardsScreen => CaptureRewards(encoder, ctx, rewardsScreen, player, seat),
            NChooseACardSelectionScreen chooseScreen => CaptureChooseACard(encoder, ctx, chooseScreen, player, seat, inCombat),
            NCardGridSelectionScreen gridScreen => CaptureCardGridSelect(encoder, ctx, gridScreen, player, seat, inCombat),
            NMerchantInventory merchantInv => CaptureMerchantInventory(encoder, ctx, run, merchantInv, player, seat),
            _ => null,
        };
    }

    private static readonly ConditionalWeakTable<CardReward, object> SkippedCardRewards = new();
    private static readonly object SkippedMarker = new();

    internal static void MarkCardRewardSkipped(object? reward)
    {
        if (reward is CardReward cardReward)
        {
            SkippedCardRewards.Remove(cardReward);
            SkippedCardRewards.Add(cardReward, SkippedMarker);
        }
    }

    private static bool IsCardRewardSkipped(CardReward reward)
    {
        return SkippedCardRewards.TryGetValue(reward, out _);
    }

    private static LiveFrameSnapshot? CaptureRewards(
        ObsEncoder encoder,
        RunContext ctx,
        NRewardsScreen screen,
        Player player,
        int seat)
    {
        var set = screen._rewardsSet;
        if (set == null || set.Rewards == null)
        {
            return null;
        }

        var uiButtons = FindDescendants<NRewardButton>(screen)
            .Where(GodotObject.IsInstanceValid)
            .OrderBy(b => b.GlobalPosition.Y)
            .ThenBy(b => b.GlobalPosition.X)
            .ToArray();

        var decision = new Decision(DecisionKind.Reward, source: null, actingSeat: seat, context: new RewardContext
        {
            Set = set,
            Terminal = screen._isTerminal,
        })
        {
            Episode = ctx,
        };

        var bindingByKey = new Dictionary<(Verb, int), LiveActionBinding>();
        for (var i = 0; i < set.Rewards.Count; i++)
        {
            var rw = set.Rewards[i];
            if (rw.SuccessfullySelected)
            {
                continue;
            }
            var uiIdx = -1;
            for (var u = 0; u < uiButtons.Length; u++)
            {
                if (ReferenceEquals(uiButtons[u].Reward, rw))
                {
                    uiIdx = u;
                    break;
                }
            }
            if (uiIdx < 0)
            {
                return null;
            }

            var btn = uiButtons[uiIdx];
            if (!btn.IsEnabled || (rw is PotionReward && !player.HasOpenPotionSlots))
            {
                continue;
            }
            if (rw is CardReward skippedCr && IsCardRewardSkipped(skippedCr))
            {
                continue;
            }

            decision.Add(Verb.ChooseOption, seat, GameRef.OfReward(rw, i));
            bindingByKey[(Verb.ChooseOption, i)] = new LiveActionBinding
            {
                Kind = SpireActionKind.ClaimReward,
                Seat = seat,
                Label = $"Claim {rw.RewardType}",
                OptionIndex = uiIdx,
                UiNode = btn,
            };
        }

        var proceedBtn = screen._proceedButton;
        if (proceedBtn != null && GodotObject.IsInstanceValid(proceedBtn) && proceedBtn.IsVisibleInTree() && proceedBtn.IsEnabled)
        {
            decision.Add(Verb.Proceed, seat);
            bindingByKey[(Verb.Proceed, -1)] = new LiveActionBinding
            {
                Kind = SpireActionKind.Proceed,
                Seat = seat,
                Label = "Proceed",
                UiNode = proceedBtn,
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

    private static LiveFrameSnapshot? CaptureCardReward(
        ObsEncoder encoder,
        RunContext ctx,
        NCardRewardSelectionScreen screen,
        Player player,
        int seat)
    {
        var results = screen._options;
        if (results == null || results.Count == 0)
        {
            return null;
        }

        var alts = screen._extraOptions ?? Array.Empty<CardRewardAlternative>();

        CardReward? cardReward = null;
        var parent = screen.GetParent();
        if (parent != null)
        {
            var ownerRewards = FindDescendants<NRewardsScreen>(parent)
                .FirstOrDefault(GodotObject.IsInstanceValid);
            if (ownerRewards?._rewardsSet?.Rewards != null)
            {
                foreach (var rw in ownerRewards._rewardsSet.Rewards)
                {
                    if (rw is CardReward cr && ReferenceEquals(cr._currentlyShownScreen, screen))
                    {
                        cardReward = cr;
                        break;
                    }
                }
            }
        }
        if (cardReward == null)
        {
            return null;
        }

        var uiHolders = FindDescendants<NCardHolder>(screen)
            .Where(h => GodotObject.IsInstanceValid(h) && h.CardModel != null)
            .OrderBy(h => h.GlobalPosition.Y)
            .ThenBy(h => h.GlobalPosition.X)
            .ToArray();
        if (uiHolders.Length != results.Count)
        {
            return null;
        }

        var decision = new Decision(DecisionKind.CardReward, source: null, actingSeat: seat, context: new CardRewardContext
        {
            Reward = cardReward,
            Options = results,
            Alternatives = alts,
        })
        {
            Episode = ctx,
        };

        var bindingByKey = new Dictionary<(Verb, int), LiveActionBinding>();
        for (var i = 0; i < results.Count; i++)
        {
            var card = results[i].Card;
            var uiIdx = -1;
            for (var u = 0; u < uiHolders.Length; u++)
            {
                if (ReferenceEquals(uiHolders[u].CardModel, card))
                {
                    uiIdx = u;
                    break;
                }
            }
            if (uiIdx < 0)
            {
                return null;
            }

            decision.Add(Verb.PickOfferCard, seat, GameRef.OfCard(card, i));
            bindingByKey[(Verb.PickOfferCard, i)] = new LiveActionBinding
            {
                Kind = SpireActionKind.ChooseRewardCard,
                Seat = seat,
                Label = $"Pick {card.Id.Entry}",
                OptionIndex = uiIdx,
                Card = card,
                UiNode = uiHolders[uiIdx],
            };
        }

        if (alts.Count > 0)
        {
            Node searchRoot = screen._rewardAlternativesContainer != null
                && GodotObject.IsInstanceValid(screen._rewardAlternativesContainer)
                ? screen._rewardAlternativesContainer
                : screen;
            var altButtons = FindDescendants<NCardRewardAlternativeButton>(searchRoot)
                .Where(b => GodotObject.IsInstanceValid(b) && b.IsVisibleInTree() && b.IsEnabled)
                .ToArray();
            if (altButtons.Length > 0)
            {
                Span<bool> usedButtons = altButtons.Length <= 16
                    ? stackalloc bool[altButtons.Length]
                    : new bool[altButtons.Length];
                for (var k = 0; k < alts.Count; k++)
                {
                    var alt = alts[k];
                    bool isSkip = string.Equals(alt.OptionId, "SKIP", StringComparison.OrdinalIgnoreCase);
                    bool isReroll = string.Equals(alt.OptionId, "REROLL", StringComparison.OrdinalIgnoreCase);
                    if ((isSkip && !cardReward.CanSkip) || (isReroll && !cardReward.CanReroll))
                    {
                        continue;
                    }

                    int matchedIdx = -1;
                    string? altTitle = null;
                    try
                    {
                        altTitle = alt.Title?.GetFormattedText();
                    }
                    catch
                    {
                    }
                    if (!string.IsNullOrEmpty(altTitle))
                    {
                        for (int b = 0; b < altButtons.Length; b++)
                        {
                            if (!usedButtons[b] && string.Equals(altButtons[b]._optionName, altTitle, StringComparison.Ordinal))
                            {
                                matchedIdx = b;
                                break;
                            }
                        }
                    }
                    if (matchedIdx < 0 && altButtons.Length == alts.Count && !usedButtons[k])
                    {
                        matchedIdx = k;
                    }
                    if (matchedIdx < 0 && isSkip && altButtons.Length == 1 && !usedButtons[0])
                    {
                        matchedIdx = 0;
                    }
                    if (matchedIdx < 0)
                    {
                        continue;
                    }

                    usedButtons[matchedIdx] = true;
                    decision.Add(Verb.ChooseOption, seat, GameRef.OfCardRewardAlt(alt, k));
                    bindingByKey[(Verb.ChooseOption, k)] = new LiveActionBinding
                    {
                        Kind = SpireActionKind.SkipRewardCards,
                        Seat = seat,
                        Label = isSkip ? "Skip Cards" : $"Alt {alt.OptionId}",
                        OptionIndex = k,
                        OptionId = alt.OptionId,
                        OwnerReward = cardReward,
                        UiNode = altButtons[matchedIdx],
                    };
                }
            }
        }

        if (decision.Actions.Count == 0)
        {
            return null;
        }

        decision.SealForTest(allowAbandon: false);
        var ordered = OrderBindings(decision, bindingByKey);
        return ordered == null ? null : EncodeAndValidate(encoder, decision, ordered, player, seat);
    }

    private static LiveFrameSnapshot? CaptureChooseACard(
        ObsEncoder encoder,
        RunContext ctx,
        NChooseACardSelectionScreen screen,
        Player player,
        int seat,
        bool inCombat)
    {
        var cards = screen._cards;
        if (cards == null || cards.Count == 0)
        {
            return null;
        }

        var uiHolders = FindDescendants<NGridCardHolder>(screen)
            .Where(h => GodotObject.IsInstanceValid(h) && h.Visible && h.CardModel != null)
            .OrderBy(h => h.GlobalPosition.Y)
            .ThenBy(h => h.GlobalPosition.X)
            .ToArray();
        if (uiHolders.Length != cards.Count)
        {
            return null;
        }

        var canSkip = screen._canSkip
            && screen._skipButton != null
            && GodotObject.IsInstanceValid(screen._skipButton)
            && screen._skipButton.IsVisibleInTree()
            && screen._skipButton.IsEnabled;

        var selCtx = new CardSelectContext
        {
            Kind = CardSelectKind.ChooseACard,
            Player = player,
            Options = cards,
            MinSelect = 0,
            MaxSelect = 1,
            Cancelable = false,
            CanSkip = screen._canSkip,
            RequireManualConfirmation = false,
            InCombat = inCombat,
            Entry = CardSelectEntry.ChooseACardScreen,
            RawMin = 0,
            RawMax = 1,
            InstanceCount = cards.Count,
            OptionPicked = new int[cards.Count],
            PromptTable = "gameplay_ui",
            PromptKey = "CHOOSE_CARD_HEADER",
        };

        var decision = new Decision(
            DecisionKind.CardSelect,
            source: null,
            actingSeat: seat,
            subKind: (int)CardSelectKind.ChooseACard,
            context: selCtx)
        {
            Episode = ctx,
        };

        var bindingByKey = new Dictionary<(Verb, int), LiveActionBinding>();
        for (var i = 0; i < cards.Count; i++)
        {
            var card = cards[i];
            var uiIdx = -1;
            for (var u = 0; u < uiHolders.Length; u++)
            {
                if (ReferenceEquals(uiHolders[u].CardModel, card))
                {
                    uiIdx = u;
                    break;
                }
            }
            if (uiIdx < 0)
            {
                return null;
            }

            decision.Add(Verb.SelectCard, seat, GameRef.OfCard(card, i));
            bindingByKey[(Verb.SelectCard, i)] = new LiveActionBinding
            {
                Kind = SpireActionKind.SelectDeckCard,
                Seat = seat,
                Label = $"Select {card.Id.Entry}",
                OptionIndex = uiIdx,
                Card = card,
                UiNode = uiHolders[uiIdx],
            };
        }

        if (canSkip)
        {
            decision.Add(Verb.Skip, seat);
            bindingByKey[(Verb.Skip, -1)] = new LiveActionBinding
            {
                Kind = SpireActionKind.SkipCardSelection,
                Seat = seat,
                Label = "Skip",
                UiNode = screen._skipButton,
            };
        }

        decision.SealForTest(allowAbandon: false);
        var ordered = OrderBindings(decision, bindingByKey);
        return ordered == null ? null : EncodeAndValidate(encoder, decision, ordered, player, seat);
    }

    private static LiveFrameSnapshot? CaptureRestSite(
        ObsEncoder encoder,
        RunContext ctx,
        RunState run,
        NRestSiteRoom room,
        Player player,
        int seat)
    {
        var options = RunManager.Instance?.RestSiteSynchronizer?.GetLocalOptions();
        if (options == null)
        {
            return null;
        }

        var proceedBtn = room.ProceedButton;
        var canProceed = proceedBtn != null
            && GodotObject.IsInstanceValid(proceedBtn)
            && proceedBtn.IsVisibleInTree()
            && proceedBtn.IsEnabled;

        var restCtx = new RestContext
        {
            Options = options,
            Successes = canProceed ? 1 : 0,
        };

        var decision = new Decision(DecisionKind.Rest, source: null, actingSeat: seat, context: restCtx)
        {
            Episode = ctx,
        };

        var bindingByKey = new Dictionary<(Verb, int), LiveActionBinding>();
        NRestSiteButton[]? restButtons = null;
        for (var i = 0; i < options.Count; i++)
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

            Node? btn = room.GetButtonForOption(opt);
            if (btn == null || !GodotObject.IsInstanceValid(btn))
            {
                restButtons ??= FindDescendants<NRestSiteButton>(room).Where(GodotObject.IsInstanceValid).ToArray();
                btn = restButtons.FirstOrDefault(b => ReferenceEquals(b.Option, opt));
            }

            decision.Add(Verb.ChooseOption, seat, GameRef.OfRestOption(opt, i));
            bindingByKey[(Verb.ChooseOption, i)] = new LiveActionBinding
            {
                Kind = SpireActionKind.ChooseRestOption,
                Seat = seat,
                Label = opt.OptionId ?? $"Rest {i}",
                OptionIndex = i,
                UiNode = btn,
            };
        }

        if (canProceed)
        {
            decision.Add(Verb.Proceed, seat);
            bindingByKey[(Verb.Proceed, -1)] = new LiveActionBinding
            {
                Kind = SpireActionKind.Proceed,
                Seat = seat,
                Label = "Proceed",
                UiNode = proceedBtn,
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

    private static LiveFrameSnapshot? CaptureEvent(
        ObsEncoder encoder,
        RunContext ctx,
        RunState run,
        NEventRoom room,
        Player player,
        int seat)
    {
        var eventModel = RunManager.Instance?.EventSynchronizer?.GetLocalEvent();
        if (eventModel == null)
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
        var eventButtons = FindDescendants<NEventOptionButton>(room)
            .Where(GodotObject.IsInstanceValid)
            .ToArray();
        if (eventModel.IsFinished)
        {
            eventCtx.AddSynthesizedProceed();
            decision.Add(Verb.Proceed, seat);
            bindingByKey[(Verb.Proceed, -1)] = new LiveActionBinding
            {
                Kind = SpireActionKind.ChooseEventOption,
                Seat = seat,
                Label = "Proceed",
                OptionIndex = 0,
                UiNode = eventButtons.FirstOrDefault(b => b.IsVisibleInTree() && b.IsEnabled),
            };
        }
        else
        {
            var options = eventModel.CurrentOptions;
            if (options == null || options.Count == 0)
            {
                return null;
            }

            for (var i = 0; i < options.Count; i++)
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
                    UiNode = eventButtons.FirstOrDefault(b => ReferenceEquals(b.Option, opt) || b.Index == i),
                };
            }
        }

        if (decision.Actions.Count == 0)
        {
            return null;
        }

        decision.SealForTest(allowAbandon: false);
        var ordered = OrderBindings(decision, bindingByKey);
        return ordered == null ? null : EncodeAndValidate(encoder, decision, ordered, player, seat);
    }

    private static LiveFrameSnapshot? CaptureTreasureRoom(
        ObsEncoder encoder,
        RunContext ctx,
        RunState run,
        NTreasureRoom room,
        Player player,
        int seat)
    {
        if (run.CurrentRoom is not MegaCrit.Sts2.Core.Rooms.TreasureRoom treasureRoomModel)
        {
            return null;
        }

        var chestButton = room.GetNodeOrNull<NButton>("%Chest");
        if (chestButton != null && GodotObject.IsInstanceValid(chestButton) && chestButton.IsVisibleInTree() && chestButton.IsEnabled)
        {
            var chestCtx = new TreasureContext
            {
                Room = treasureRoomModel,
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
                        UiNode = chestButton,
                    },
                },
                player,
                seat);
        }

        var sync = RunManager.Instance?.TreasureRoomRelicSynchronizer;
        var relics = sync?.CurrentRelics;
        var proceedBtn = room.ProceedButton;
        var canProceed = proceedBtn != null
            && GodotObject.IsInstanceValid(proceedBtn)
            && proceedBtn.IsVisibleInTree()
            && proceedBtn.IsEnabled;

        if (relics != null && relics.Count > 0 && (!canProceed || run.Players.Count == 1))
        {
            if (run.Players.Count > 1 && sync != null && sync.GetPlayerVote(player).voteReceived)
            {
                return null;
            }
            var relicCtx = new TreasureContext
            {
                Room = treasureRoomModel,
                Relics = relics,
                GoldGained = 0,
                Finished = false,
            };
            if (run.Players.Count > 1 && sync != null)
            {
                for (var s = 0; s < run.Players.Count; s++)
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
            var relicHolders = FindDescendants<NTreasureRoomRelicHolder>(room)
                .Where(GodotObject.IsInstanceValid)
                .ToArray();
            var bindingByKey = new Dictionary<(Verb, int), LiveActionBinding>();
            for (var i = 0; i < relics.Count; i++)
            {
                var holder = relicHolders.FirstOrDefault(h => h.Index == i)
                    ?? (relics.Count == 1 ? relicHolders.FirstOrDefault() : null);
                decision.Add(Verb.ChooseOption, seat, GameRef.OfTreasureRelic(relics[i], i));
                bindingByKey[(Verb.ChooseOption, i)] = new LiveActionBinding
                {
                    Kind = SpireActionKind.ChooseTreasureRelic,
                    Seat = seat,
                    Label = $"Take {relics[i].Id.Entry}",
                    OptionIndex = i,
                    UiNode = holder,
                };
            }
            if (canProceed && run.Players.Count == 1)
            {
                decision.Add(Verb.Skip, seat);
                bindingByKey[(Verb.Skip, -1)] = new LiveActionBinding
                {
                    Kind = SpireActionKind.Proceed,
                    Seat = seat,
                    Label = "Skip Relic",
                    UiNode = proceedBtn,
                };
            }

            decision.SealForTest(allowAbandon: false);
            var ordered = OrderBindings(decision, bindingByKey);
            return ordered == null ? null : EncodeAndValidate(encoder, decision, ordered, player, seat);
        }

        if (canProceed)
        {
            var doneCtx = new TreasureContext
            {
                Room = treasureRoomModel,
                Relics = Array.Empty<RelicModel>(),
                GoldGained = 0,
                Finished = true,
            };
            var doneDecision = new Decision(
                DecisionKind.Treasure,
                source: null,
                actingSeat: seat,
                subKind: (int)TreasurePhase.Relic,
                context: doneCtx)
            {
                Episode = ctx,
            };
            doneDecision.Add(Verb.Proceed, seat);
            doneDecision.SealForTest(allowAbandon: false);
            return EncodeAndValidate(
                encoder,
                doneDecision,
                new List<LiveActionBinding>
                {
                    new LiveActionBinding
                    {
                        Kind = SpireActionKind.Proceed,
                        Seat = seat,
                        Label = "Proceed",
                        UiNode = proceedBtn,
                    },
                },
                player,
                seat);
        }

        return null;
    }

    private static LiveFrameSnapshot? CaptureMerchantRoom(
        ObsEncoder encoder,
        RunContext ctx,
        RunState run,
        NMerchantRoom room,
        Player player,
        int seat)
    {
        var invScreen = room.Inventory;
        if (invScreen != null && GodotObject.IsInstanceValid(invScreen) && invScreen.IsOpen)
        {
            return CaptureMerchantInventory(encoder, ctx, run, invScreen, player, seat);
        }

        var inv = invScreen?.Inventory;
        if (inv == null)
        {
            return null;
        }

        var key = (run, run.CurrentActIndex, run.TotalFloor);
        var alreadyOpened = _lastOpenedShop is { } prev
            && ReferenceEquals(prev.Run, key.run)
            && prev.Act == key.CurrentActIndex
            && prev.Floor == key.TotalFloor;

        var shopCtx = new ShopContext
        {
            Inventory = inv,
            FakeMerchant = inv.CardRemovalEntry == null,
        };

        var decision = new Decision(DecisionKind.Shop, source: null, actingSeat: seat, context: shopCtx)
        {
            Episode = ctx,
        };

        LiveActionBinding binding;
        if (!alreadyOpened && invScreen != null && GodotObject.IsInstanceValid(invScreen))
        {
            decision.Add(Verb.Proceed, seat);
            binding = new LiveActionBinding
            {
                Kind = SpireActionKind.OpenShopInventory,
                Seat = seat,
                Label = "Open Shop",
            };
        }
        else
        {
            var proceedBtn = room.ProceedButton;
            if (proceedBtn == null || !GodotObject.IsInstanceValid(proceedBtn) || !proceedBtn.IsVisibleInTree() || !proceedBtn.IsEnabled)
            {
                return null;
            }
            decision.Add(Verb.Proceed, seat);
            binding = new LiveActionBinding
            {
                Kind = SpireActionKind.Proceed,
                Seat = seat,
                Label = "Leave Shop",
                UiNode = proceedBtn,
            };
        }

        decision.SealForTest(allowAbandon: false);
        return EncodeAndValidate(encoder, decision, new List<LiveActionBinding> { binding }, player, seat);
    }

    private static LiveFrameSnapshot? CaptureMerchantInventory(
        ObsEncoder encoder,
        RunContext ctx,
        RunState run,
        NMerchantInventory screen,
        Player player,
        int seat)
    {
        var inv = screen.Inventory;
        if (inv == null)
        {
            return null;
        }

        _lastOpenedShop = (run, run.CurrentActIndex, run.TotalFloor);

        var shopCtx = new ShopContext
        {
            Inventory = inv,
            FakeMerchant = inv.CardRemovalEntry == null,
        };

        var decision = new Decision(DecisionKind.Shop, source: null, actingSeat: seat, context: shopCtx)
        {
            Episode = ctx,
        };

        var slotByEntry = new Dictionary<MerchantEntry, NMerchantSlot>(ReferenceEqualityComparer.Instance);
        foreach (var slot in FindDescendants<NMerchantSlot>(screen))
        {
            if (GodotObject.IsInstanceValid(slot) && slot.Entry != null)
            {
                slotByEntry.TryAdd(slot.Entry, slot);
            }
        }

        var bindingByKey = new Dictionary<(Verb, int), LiveActionBinding>();
        int entryIndex = 0;
        int cardIdx = 0;
        int relicIdx = 0;
        int potionIdx = 0;
        foreach (var entry in inv.AllEntries)
        {
            int i = entryIndex++;
            int curCardIdx = entry is MerchantCardEntry ? cardIdx++ : -1;
            int curRelicIdx = entry is MerchantRelicEntry ? relicIdx++ : -1;
            int curPotionIdx = entry is MerchantPotionEntry ? potionIdx++ : -1;

            if (!entry.IsStocked || !entry.EnoughGold)
            {
                continue;
            }

            slotByEntry.TryGetValue(entry, out var slotNode);

            if (entry is MerchantCardEntry ce && ce.CreationResult?.Card != null)
            {
                decision.Add(Verb.ChooseOption, seat, GameRef.OfShopEntry(entry, i));
                bindingByKey[(Verb.ChooseOption, i)] = new LiveActionBinding
                {
                    Kind = SpireActionKind.BuyCard,
                    Seat = seat,
                    Label = $"Buy {ce.CreationResult.Card.Id.Entry} ({entry.Cost}g)",
                    OptionIndex = curCardIdx,
                    Card = ce.CreationResult.Card,
                    ShopEntry = entry,
                    UiNode = slotNode,
                };
            }
            else if (entry is MerchantRelicEntry re && re.Model != null)
            {
                decision.Add(Verb.ChooseOption, seat, GameRef.OfShopEntry(entry, i));
                bindingByKey[(Verb.ChooseOption, i)] = new LiveActionBinding
                {
                    Kind = SpireActionKind.BuyRelic,
                    Seat = seat,
                    Label = $"Buy {re.Model.Id.Entry} ({entry.Cost}g)",
                    OptionIndex = curRelicIdx,
                    ShopEntry = entry,
                    UiNode = slotNode,
                };
            }
            else if (entry is MerchantPotionEntry pe && pe.Model != null && player.HasOpenPotionSlots)
            {
                decision.Add(Verb.ChooseOption, seat, GameRef.OfShopEntry(entry, i));
                bindingByKey[(Verb.ChooseOption, i)] = new LiveActionBinding
                {
                    Kind = SpireActionKind.BuyPotion,
                    Seat = seat,
                    Label = $"Buy {pe.Model.Id.Entry} ({entry.Cost}g)",
                    OptionIndex = curPotionIdx,
                    ShopEntry = entry,
                    UiNode = slotNode,
                };
            }
            else if (entry is MerchantCardRemovalEntry)
            {
                decision.Add(Verb.ChooseOption, seat, GameRef.OfShopEntry(entry, i));
                bindingByKey[(Verb.ChooseOption, i)] = new LiveActionBinding
                {
                    Kind = SpireActionKind.RemoveCardAtShop,
                    Seat = seat,
                    Label = $"Remove Card ({entry.Cost}g)",
                    ShopEntry = entry,
                    UiNode = slotNode,
                };
            }
        }

        decision.Add(Verb.Proceed, seat);
        bindingByKey[(Verb.Proceed, -1)] = new LiveActionBinding
        {
            Kind = SpireActionKind.CloseShopInventory,
            Seat = seat,
            Label = "Close Shop",
            UiNode = screen.GetNodeOrNull<NButton>("%BackButton"),
        };

        decision.SealForTest(allowAbandon: false);
        var ordered = OrderBindings(decision, bindingByKey);
        return ordered == null ? null : EncodeAndValidate(encoder, decision, ordered, player, seat);
    }

    private static LiveFrameSnapshot? CaptureCardGridSelect(
        ObsEncoder encoder,
        RunContext ctx,
        NCardGridSelectionScreen screen,
        Player player,
        int seat,
        bool inCombat)
    {
        var cards = screen._cards;
        if (cards == null || cards.Count == 0)
        {
            return null;
        }

        var uiHolders = FindDescendants<NGridCardHolder>(screen)
            .Where(h => GodotObject.IsInstanceValid(h) && h.Visible && h.CardModel != null)
            .OrderBy(h => h.GlobalPosition.Y)
            .ThenBy(h => h.GlobalPosition.X)
            .ToArray();
        if (uiHolders.Length == 0)
        {
            return null;
        }

        var prefsObj = GetPrivateField<object>(screen, "_prefs");
        CardSelectorPrefs? prefs = prefsObj is CardSelectorPrefs p ? p : null;
        var selectedRaw = GetPrivateField<IEnumerable>(screen, "_selectedCards");
        var selectedSet = new HashSet<CardModel>();
        if (selectedRaw != null)
        {
            foreach (var item in selectedRaw)
            {
                if (item is CardModel cm)
                {
                    selectedSet.Add(cm);
                }
            }
        }

        var minSelect = prefs?.MinSelect ?? 1;
        var maxSelect = prefs?.MaxSelect ?? 1;
        var requireConfirm = prefs?.RequireManualConfirmation ?? false;
        var cancelable = prefs?.Cancelable ?? false;
        var promptTable = prefs?.Prompt?.LocTable ?? "";
        var promptKey = prefs?.Prompt?.LocEntryKey ?? "";
        var isRemovePrompt = string.Equals(promptKey, "TO_REMOVE", StringComparison.OrdinalIgnoreCase);

        (CardSelectKind kind, CardSelectEntry entryKind, PileType? pile) = screen switch
        {
            NDeckUpgradeSelectScreen => (CardSelectKind.DeckUpgrade, CardSelectEntry.DeckForUpgrade, (PileType?)PileType.Deck),
            NDeckTransformSelectScreen => (CardSelectKind.DeckTransform, CardSelectEntry.DeckForTransformation, (PileType?)PileType.Deck),
            NDeckEnchantSelectScreen => (CardSelectKind.DeckEnchant, CardSelectEntry.DeckForEnchantment, (PileType?)PileType.Deck),
            NDeckCardSelectScreen => (
                isRemovePrompt ? CardSelectKind.DeckRemoval : CardSelectKind.DeckGeneric,
                isRemovePrompt ? CardSelectEntry.DeckForRemoval : CardSelectEntry.DeckGeneric,
                (PileType?)PileType.Deck),
            _ when string.Equals(screen.GetType().Name, "NCombatPileCardSelectScreen", StringComparison.Ordinal) => (
                CardSelectKind.CombatPile,
                CardSelectEntry.CombatPile,
                GetPrivateField<CardPile>(screen, "_pile")?.Type),
            _ => (
                isRemovePrompt ? CardSelectKind.DeckRemoval : CardSelectKind.SimpleGrid,
                isRemovePrompt ? CardSelectEntry.DeckForRemoval : CardSelectEntry.SimpleGrid,
                isRemovePrompt ? (PileType?)PileType.Deck : null),
        };

        var enchantment = screen is NDeckEnchantSelectScreen
            ? GetPrivateField<EnchantmentModel>(screen, "_enchantment")
            : null;
        var enchantmentAmount = screen is NDeckEnchantSelectScreen
            ? GetPrivateIntField(screen, "_amount", 1)
            : 0;
        var cardToTransform = screen is NDeckTransformSelectScreen
            ? GetPrivateField<Func<CardModel, CardTransformation>>(screen, "_cardToTransformation")
            : null;

        var selCtx = new CardSelectContext
        {
            Kind = kind,
            Entry = entryKind,
            Player = player,
            Options = cards,
            Pile = pile,
            MinSelect = minSelect,
            MaxSelect = maxSelect,
            Cancelable = cancelable,
            CanSkip = cancelable,
            RequireManualConfirmation = requireConfirm,
            Prefs = prefs,
            InCombat = inCombat,
            RawMin = minSelect,
            RawMax = maxSelect,
            InstanceCount = cards.Count,
            OptionPicked = new int[cards.Count],
            PromptTable = promptTable,
            PromptKey = promptKey,
            Enchantment = enchantment,
            EnchantmentAmount = enchantmentAmount,
            CardToTransformation = cardToTransform,
        };

        for (var i = 0; i < cards.Count; i++)
        {
            if (selectedSet.Contains(cards[i]))
            {
                selCtx.Picked.Add(cards[i]);
                selCtx.PickedOrdinals.Add(i);
                selCtx.OptionPicked[i] = 1;
            }
        }

        var decision = new Decision(
            DecisionKind.CardSelect,
            source: null,
            actingSeat: seat,
            subKind: (int)kind,
            context: selCtx)
        {
            Episode = ctx,
        };

        var confirmBtn = FindGridConfirmButton(screen, out var isPreviewConfirm);
        var bindingByKey = new Dictionary<(Verb, int), LiveActionBinding>();
        if (!isPreviewConfirm && selectedSet.Count < maxSelect)
        {
            for (var i = 0; i < cards.Count; i++)
            {
                var card = cards[i];
                if (selectedSet.Contains(card))
                {
                    continue;
                }

                var uiIdx = -1;
                for (var u = 0; u < uiHolders.Length; u++)
                {
                    if (ReferenceEquals(uiHolders[u].CardModel, card))
                    {
                        uiIdx = u;
                        break;
                    }
                }
                if (uiIdx < 0)
                {
                    continue;
                }

                decision.Add(Verb.SelectCard, seat, GameRef.OfCard(card, i));
                bindingByKey[(Verb.SelectCard, i)] = new LiveActionBinding
                {
                    Kind = SpireActionKind.SelectDeckCard,
                    Seat = seat,
                    Label = $"Select {card.Id.Entry}",
                    OptionIndex = uiIdx,
                    Card = card,
                    UiNode = uiHolders[uiIdx],
                };
            }
        }

        if (confirmBtn != null)
        {
            decision.Add(Verb.ConfirmSelection, seat);
            bindingByKey[(Verb.ConfirmSelection, -1)] = new LiveActionBinding
            {
                Kind = SpireActionKind.ConfirmSelection,
                Seat = seat,
                Label = "Confirm",
                UiNode = confirmBtn,
            };
        }

        if (!isPreviewConfirm && cancelable)
        {
            var skipBtn = GetPrivateField<Control>(screen, "_cancelButton");
            if (skipBtn != null && GodotObject.IsInstanceValid(skipBtn) && skipBtn.IsVisibleInTree())
            {
                decision.Add(Verb.Skip, seat);
                bindingByKey[(Verb.Skip, -1)] = new LiveActionBinding
                {
                    Kind = SpireActionKind.SkipCardSelection,
                    Seat = seat,
                    Label = "Skip",
                    UiNode = skipBtn,
                };
            }
        }

        if (decision.Actions.Count == 0)
        {
            return null;
        }

        decision.SealForTest(allowAbandon: false);
        var ordered = OrderBindings(decision, bindingByKey);
        return ordered == null ? null : EncodeAndValidate(encoder, decision, ordered, player, seat);
    }

    private static LiveFrameSnapshot? CaptureCombatHandSelect(
        ObsEncoder encoder,
        RunContext ctx,
        NPlayerHand hand,
        Player player,
        int seat)
    {
        var uiHolders = hand.ActiveHolders
            .Where(h => GodotObject.IsInstanceValid(h) && h.Visible && h.CardModel != null)
            .OrderBy(h => h.GetIndex())
            .ToArray();

        var prefsObj = GetPrivateField<object>(hand, "_prefs");
        CardSelectorPrefs? prefs = prefsObj is CardSelectorPrefs p ? p : null;
        var selectedRaw = GetPrivateField<IEnumerable>(hand, "_selectedCards");
        var selectedSet = new HashSet<CardModel>(ReferenceEqualityComparer.Instance);
        if (selectedRaw != null)
        {
            foreach (var item in selectedRaw)
            {
                if (item is CardModel cm)
                {
                    selectedSet.Add(cm);
                }
            }
        }

        var cards = new List<CardModel>(uiHolders.Length + selectedSet.Count);
        var seenCards = new HashSet<CardModel>(ReferenceEqualityComparer.Instance);
        for (var i = 0; i < uiHolders.Length; i++)
        {
            var card = uiHolders[i].CardModel!;
            cards.Add(card);
            seenCards.Add(card);
        }
        foreach (var selected in selectedSet)
        {
            if (seenCards.Add(selected))
            {
                cards.Add(selected);
            }
        }

        var isUpgrade = hand.CurrentMode == NPlayerHand.Mode.UpgradeSelect;
        var minSelect = prefs?.MinSelect ?? 1;
        var maxSelect = prefs?.MaxSelect ?? 1;
        var requireConfirm = prefs?.RequireManualConfirmation ?? false;
        var cancelable = prefs?.Cancelable ?? false;

        var confirmBtn = hand.GetNodeOrNull<NConfirmButton>("%SelectModeConfirmButton")
            ?? hand.GetNodeOrNull<NConfirmButton>("SelectModeConfirmButton");
        var canConfirm = confirmBtn != null && GodotObject.IsInstanceValid(confirmBtn) && confirmBtn.IsVisibleInTree() && confirmBtn.IsEnabled;

        if (cards.Count == 0 && !canConfirm)
        {
            return null;
        }

        var promptTable = prefs?.Prompt?.LocTable ?? (isUpgrade ? "gameplay_ui" : "");
        var promptKey = prefs?.Prompt?.LocEntryKey ?? (isUpgrade ? "CHOOSE_CARD_UPGRADE_HEADER" : "");
        var isDiscard = !isUpgrade && promptKey.Contains("DISCARD", StringComparison.OrdinalIgnoreCase);

        var kind = isUpgrade
            ? CardSelectKind.HandUpgrade
            : isDiscard
                ? CardSelectKind.HandDiscard
                : CardSelectKind.Hand;
        var entry = isUpgrade
            ? CardSelectEntry.HandForUpgrade
            : isDiscard
                ? CardSelectEntry.HandForDiscard
                : CardSelectEntry.Hand;

        var selCtx = new CardSelectContext
        {
            Kind = kind,
            Entry = entry,
            Player = player,
            Options = cards,
            Pile = PileType.Hand,
            MinSelect = minSelect,
            MaxSelect = maxSelect,
            Cancelable = cancelable,
            CanSkip = cancelable,
            RequireManualConfirmation = requireConfirm,
            Prefs = prefs,
            InCombat = true,
            RawMin = minSelect,
            RawMax = maxSelect,
            InstanceCount = cards.Count,
            OptionPicked = new int[cards.Count],
            PromptTable = promptTable,
            PromptKey = promptKey,
        };

        for (var i = 0; i < cards.Count; i++)
        {
            if (selectedSet.Contains(cards[i]))
            {
                selCtx.Picked.Add(cards[i]);
                selCtx.PickedOrdinals.Add(i);
                selCtx.OptionPicked[i] = 1;
            }
        }

        var decision = new Decision(
            DecisionKind.CardSelect,
            source: null,
            actingSeat: seat,
            subKind: (int)kind,
            context: selCtx)
        {
            Episode = ctx,
        };

        var bindingByKey = new Dictionary<(Verb, int), LiveActionBinding>();
        if (selectedSet.Count < maxSelect)
        {
            for (var i = 0; i < cards.Count; i++)
            {
                var card = cards[i];
                if (selectedSet.Contains(card))
                {
                    continue;
                }

                NHandCardHolder? holder = null;
                for (var u = 0; u < uiHolders.Length; u++)
                {
                    if (ReferenceEquals(uiHolders[u].CardModel, card))
                    {
                        holder = uiHolders[u];
                        break;
                    }
                }

                decision.Add(Verb.SelectCard, seat, GameRef.OfCard(card, i));
                bindingByKey[(Verb.SelectCard, i)] = new LiveActionBinding
                {
                    Kind = SpireActionKind.SelectDeckCard,
                    Seat = seat,
                    Label = $"Select {card.Id.Entry}",
                    OptionIndex = i,
                    Card = card,
                    UiNode = holder,
                };
            }
        }

        if (canConfirm)
        {
            decision.Add(Verb.ConfirmSelection, seat);
            bindingByKey[(Verb.ConfirmSelection, -1)] = new LiveActionBinding
            {
                Kind = SpireActionKind.ConfirmSelection,
                Seat = seat,
                Label = "Confirm",
                UiNode = confirmBtn,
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

    private static List<LiveActionBinding>? OrderBindings(
        Decision decision,
        Dictionary<(Verb, int), LiveActionBinding> bindingByKey)
    {
        var ordered = new List<LiveActionBinding>(decision.Actions.Count);
        foreach (var a in decision.Actions)
        {
            if (!bindingByKey.TryGetValue((a.Verb, a.Source.Index), out var binding))
            {
                return null;
            }
            ordered.Add(binding);
        }
        return ordered;
    }

    private static readonly string[] PreviewConfirmButtonFields =
    {
        "_singlePreviewConfirmButton",
        "_multiPreviewConfirmButton",
        "_previewConfirmButton",
    };

    internal static NConfirmButton? FindGridConfirmButton(NCardGridSelectionScreen screen, out bool isPreviewConfirm)
    {
        foreach (var fieldName in PreviewConfirmButtonFields)
        {
            var previewBtn = GetPrivateField<NConfirmButton>(screen, fieldName);
            if (previewBtn != null && GodotObject.IsInstanceValid(previewBtn) && previewBtn.IsVisibleInTree() && previewBtn.IsEnabled)
            {
                isPreviewConfirm = true;
                return previewBtn;
            }
        }

        var confirmBtn = GetPrivateField<NConfirmButton>(screen, "_confirmButton");
        if (confirmBtn != null && GodotObject.IsInstanceValid(confirmBtn) && confirmBtn.IsVisibleInTree() && confirmBtn.IsEnabled)
        {
            isPreviewConfirm = false;
            return confirmBtn;
        }

        isPreviewConfirm = false;
        return null;
    }

    private static readonly ConcurrentDictionary<(Type, string), FieldInfo?> CachedFields = new();

    private static FieldInfo? ResolveField(Type rootType, string fieldName)
    {
        return CachedFields.GetOrAdd((rootType, fieldName), static key =>
        {
            for (var type = key.Item1; type != null; type = type.BaseType)
            {
                var field = type.GetField(
                    key.Item2,
                    BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
                if (field != null)
                {
                    return field;
                }
            }
            return null;
        });
    }

    private static T? GetPrivateField<T>(object instance, string fieldName) where T : class
    {
        return ResolveField(instance.GetType(), fieldName)?.GetValue(instance) as T;
    }

    private static int GetPrivateIntField(object instance, string fieldName, int fallback)
    {
        var value = ResolveField(instance.GetType(), fieldName)?.GetValue(instance);
        return value is int i ? i : fallback;
    }

    private static IEnumerable<T> FindDescendants<T>(Node root) where T : Node
    {
        var stack = new Stack<Node>();
        stack.Push(root);
        while (stack.Count > 0)
        {
            var cur = stack.Pop();
            if (cur is T typed)
            {
                yield return typed;
            }
            var count = cur.GetChildCount();
            for (var i = count - 1; i >= 0; i--)
            {
                var child = cur.GetChild(i);
                if (child != null)
                {
                    stack.Push(child);
                }
            }
        }
    }
}

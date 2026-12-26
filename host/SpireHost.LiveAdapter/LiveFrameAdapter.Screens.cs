using Godot;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireHost.Obs.Encoding;

namespace SpireHost.LiveAdapter;

public static partial class LiveFrameAdapter
{
    private static LiveFrameEnvelope? EncodeAndValidate(
        ObsEncoder encoder,
        Decision decision,
        IReadOnlyList<LiveActionOption> options,
        Player localPlayer,
        string tag)
    {
        if (options.Count == 0 || options.Count != decision.Actions.Count)
        {
            LogDiag($"null: {tag} count mismatch options={options.Count} actions={decision.Actions.Count}");
            return null;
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
            LogDiag($"null: {tag} encoder mismatch unmapped+={encoder.Stats.UnmappedActionRefs - prevUnmapped} order+={encoder.Stats.ActionOrderViolations - prevOrder}");
            return null;
        }

        var payload = encoder.Payload.ToArray();
        LogDiag($"OK {tag} bytes={payload.Length} actions={options.Count}");
        return new LiveFrameEnvelope
        {
            FrameBytes = payload,
            ActionOptions = options,
            Character = localPlayer.Character?.Id.Entry
        };
    }

    private static LiveFrameEnvelope? CaptureOverlay(
        ObsEncoder encoder,
        RunContext ctx,
        IOverlayScreen overlayTop,
        RunState run,
        Player localPlayer,
        int localSeat,
        bool inCombat)
    {
        return overlayTop switch
        {
            NCardRewardSelectionScreen cardRewardScreen => CaptureCardReward(encoder, ctx, cardRewardScreen, localPlayer, localSeat),
            NRewardsScreen rewardsScreen => CaptureRewards(encoder, ctx, rewardsScreen, localPlayer, localSeat),
            NChooseACardSelectionScreen chooseScreen => CaptureChooseACard(encoder, ctx, chooseScreen, localPlayer, localSeat, inCombat),
            _ => LogNullAndReturn($"overlayTop={overlayTop.GetType().FullName}")
        };
    }

    private static LiveFrameEnvelope? LogNullAndReturn(string reason)
    {
        LogDiag($"null: {reason}");
        return null;
    }

    private static LiveFrameEnvelope? CaptureRewards(
        ObsEncoder encoder,
        RunContext ctx,
        NRewardsScreen screen,
        Player localPlayer,
        int localSeat)
    {
        var set = screen._rewardsSet;
        if (set == null || set.Rewards == null)
        {
            return LogNullAndReturn("rewards set missing");
        }

        var uiButtons = FindDescendants<NRewardButton>(screen)
            .Where(GodotObject.IsInstanceValid)
            .OrderBy(b => b.GlobalPosition.Y)
            .ThenBy(b => b.GlobalPosition.X)
            .ToArray();

        var decision = new Decision(DecisionKind.Reward, source: null, actingSeat: localSeat, context: new RewardContext
        {
            Set = set,
            Terminal = screen._isTerminal
        })
        {
            Episode = ctx
        };

        var optionByKey = new Dictionary<(Verb, int), LiveActionOption>();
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
                return LogNullAndReturn($"reward ui button missing idx={i}");
            }

            var btn = uiButtons[uiIdx];
            var isPotion = rw is PotionReward;
            if (!btn.IsEnabled || (isPotion && !localPlayer.HasOpenPotionSlots))
            {
                continue;
            }

            decision.Add(Verb.ChooseOption, localSeat, GameRef.OfReward(rw, i));
            optionByKey[(Verb.ChooseOption, i)] = new LiveActionOption
            {
                Id = $"claim_reward:{uiIdx}",
                Description = $"Claim reward {rw.RewardType}",
                Action = "claim_reward",
                OptionIndex = uiIdx
            };
        }

        var proceedBtn = screen._proceedButton;
        if (proceedBtn != null && GodotObject.IsInstanceValid(proceedBtn) && proceedBtn.IsVisibleInTree() && proceedBtn.IsEnabled)
        {
            decision.Add(Verb.Proceed, localSeat);
            optionByKey[(Verb.Proceed, -1)] = new LiveActionOption
            {
                Id = "proceed",
                Description = "Proceed",
                Action = "proceed"
            };
        }

        if (decision.Actions.Count == 0)
        {
            return LogNullAndReturn("rewards 0 legal actions");
        }

        decision.SealForTest(allowAbandon: false);
        var ordered = new List<LiveActionOption>(decision.Actions.Count);
        foreach (var a in decision.Actions)
        {
            if (!optionByKey.TryGetValue((a.Verb, a.Source.Index), out var opt))
            {
                return LogNullAndReturn($"rewards unmapped action {a.Verb}:{a.Source.Index}");
            }
            ordered.Add(opt);
        }

        return EncodeAndValidate(encoder, decision, ordered, localPlayer, $"reward seat={localSeat}");
    }

    private static LiveFrameEnvelope? CaptureCardReward(
        ObsEncoder encoder,
        RunContext ctx,
        NCardRewardSelectionScreen screen,
        Player localPlayer,
        int localSeat)
    {
        var results = screen._options;
        if (results == null || results.Count == 0)
        {
            return LogNullAndReturn("card_reward empty options");
        }

        var alts = screen._extraOptions ?? Array.Empty<CardRewardAlternative>();
        var skipAltIdx = -1;
        for (var k = 0; k < alts.Count; k++)
        {
            if (string.Equals(alts[k].OptionId, "SKIP", StringComparison.OrdinalIgnoreCase))
            {
                skipAltIdx = k;
            }
            else
            {
                return LogNullAndReturn($"card_reward unsupported alt={alts[k].OptionId}");
            }
        }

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
            return LogNullAndReturn("card_reward owning CardReward not found");
        }

        var uiHolders = FindDescendants<NCardHolder>(screen)
            .Where(h => GodotObject.IsInstanceValid(h) && h.CardModel != null)
            .OrderBy(h => h.GlobalPosition.Y)
            .ThenBy(h => h.GlobalPosition.X)
            .ToArray();
        if (uiHolders.Length != results.Count)
        {
            return LogNullAndReturn($"card_reward holder mismatch holders={uiHolders.Length} results={results.Count}");
        }

        var decision = new Decision(DecisionKind.CardReward, source: null, actingSeat: localSeat, context: new CardRewardContext
        {
            Reward = cardReward,
            Options = results,
            Alternatives = alts
        })
        {
            Episode = ctx
        };

        var optionByKey = new Dictionary<(Verb, int), LiveActionOption>();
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
                return LogNullAndReturn($"card_reward ui holder missing idx={i}");
            }

            decision.Add(Verb.PickOfferCard, localSeat, GameRef.OfCard(card, i));
            optionByKey[(Verb.PickOfferCard, i)] = new LiveActionOption
            {
                Id = $"choose_reward_card:{uiIdx}",
                Description = $"Choose {card.Id.Entry}",
                Action = "choose_reward_card",
                OptionIndex = uiIdx
            };
        }

        if (skipAltIdx >= 0 && cardReward.CanSkip)
        {
            var altButtons = FindDescendants<NCardRewardAlternativeButton>(screen)
                .Where(b => GodotObject.IsInstanceValid(b) && b.IsVisibleInTree() && b.IsEnabled)
                .ToArray();
            if (altButtons.Length > 0)
            {
                decision.Add(Verb.ChooseOption, localSeat, GameRef.OfCardRewardAlt(alts[skipAltIdx], skipAltIdx));
                optionByKey[(Verb.ChooseOption, skipAltIdx)] = new LiveActionOption
                {
                    Id = "skip_reward_cards",
                    Description = "Skip reward cards",
                    Action = "skip_reward_cards"
                };
            }
        }

        if (decision.Actions.Count == 0)
        {
            return LogNullAndReturn("card_reward 0 legal actions");
        }

        decision.SealForTest(allowAbandon: false);
        var ordered = new List<LiveActionOption>(decision.Actions.Count);
        foreach (var a in decision.Actions)
        {
            if (!optionByKey.TryGetValue((a.Verb, a.Source.Index), out var opt))
            {
                return LogNullAndReturn($"card_reward unmapped action {a.Verb}:{a.Source.Index}");
            }
            ordered.Add(opt);
        }

        return EncodeAndValidate(encoder, decision, ordered, localPlayer, $"card_reward seat={localSeat}");
    }

    private static LiveFrameEnvelope? CaptureChooseACard(
        ObsEncoder encoder,
        RunContext ctx,
        NChooseACardSelectionScreen screen,
        Player localPlayer,
        int localSeat,
        bool inCombat)
    {
        var cards = screen._cards;
        if (cards == null || cards.Count == 0)
        {
            return LogNullAndReturn("choose_a_card empty cards");
        }

        var uiHolders = FindDescendants<NGridCardHolder>(screen)
            .Where(h => GodotObject.IsInstanceValid(h) && h.Visible && h.CardModel != null)
            .OrderBy(h => h.GlobalPosition.Y)
            .ThenBy(h => h.GlobalPosition.X)
            .ToArray();
        if (uiHolders.Length != cards.Count)
        {
            return LogNullAndReturn($"choose_a_card holder mismatch holders={uiHolders.Length} cards={cards.Count}");
        }

        var canSkip = screen._canSkip
            && screen._skipButton != null
            && GodotObject.IsInstanceValid(screen._skipButton)
            && screen._skipButton.IsVisibleInTree()
            && screen._skipButton.IsEnabled;

        var selCtx = new CardSelectContext
        {
            Kind = CardSelectKind.ChooseACard,
            Player = localPlayer,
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
            PromptKey = "CHOOSE_CARD_HEADER"
        };

        var decision = new Decision(DecisionKind.CardSelect, source: null, actingSeat: localSeat, context: selCtx)
        {
            Episode = ctx
        };

        var optionByKey = new Dictionary<(Verb, int), LiveActionOption>();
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
                return LogNullAndReturn($"choose_a_card ui holder missing idx={i}");
            }

            decision.Add(Verb.SelectCard, localSeat, GameRef.OfCard(card, i));
            optionByKey[(Verb.SelectCard, i)] = new LiveActionOption
            {
                Id = $"select_deck_card:{uiIdx}",
                Description = $"Select {card.Id.Entry}",
                Action = "select_deck_card",
                OptionIndex = uiIdx
            };
        }

        if (canSkip)
        {
            decision.Add(Verb.Skip, localSeat);
            optionByKey[(Verb.Skip, -1)] = new LiveActionOption
            {
                Id = "skip_card_selection",
                Description = "Skip card selection",
                Action = "skip_card_selection"
            };
        }

        decision.SealForTest(allowAbandon: false);
        var ordered = new List<LiveActionOption>(decision.Actions.Count);
        foreach (var a in decision.Actions)
        {
            if (!optionByKey.TryGetValue((a.Verb, a.Source.Index), out var opt))
            {
                return LogNullAndReturn($"choose_a_card unmapped action {a.Verb}:{a.Source.Index}");
            }
            ordered.Add(opt);
        }

        return EncodeAndValidate(encoder, decision, ordered, localPlayer, $"card_select seat={localSeat}");
    }

    private static LiveFrameEnvelope? CaptureRestSite(
        ObsEncoder encoder,
        RunContext ctx,
        RunState run,
        NRestSiteRoom room,
        Player localPlayer,
        int localSeat)
    {
        var options = RunManager.Instance?.RestSiteSynchronizer?.GetLocalOptions();
        if (options == null)
        {
            return LogNullAndReturn("rest options null");
        }

        var proceedBtn = room.ProceedButton;
        var canProceed = proceedBtn != null
            && GodotObject.IsInstanceValid(proceedBtn)
            && proceedBtn.IsVisibleInTree()
            && proceedBtn.IsEnabled;

        var restCtx = new RestContext
        {
            Options = options,
            Successes = canProceed ? 1 : 0
        };

        var decision = new Decision(DecisionKind.Rest, source: null, actingSeat: localSeat, context: restCtx)
        {
            Episode = ctx
        };

        var optionByKey = new Dictionary<(Verb, int), LiveActionOption>();
        for (var i = 0; i < options.Count; i++)
        {
            var opt = options[i];
            if (!opt.IsEnabled)
            {
                continue;
            }
            if (run.Players.Count > 1 && string.Equals(opt.OptionId, "MEND", StringComparison.OrdinalIgnoreCase))
            {
                return LogNullAndReturn("rest MEND requires ally target in co-op");
            }

            decision.Add(Verb.ChooseOption, localSeat, GameRef.OfRestOption(opt, i));
            optionByKey[(Verb.ChooseOption, i)] = new LiveActionOption
            {
                Id = $"choose_rest_option:{i}",
                Description = $"Rest option {opt.OptionId}",
                Action = "choose_rest_option",
                OptionIndex = i
            };
        }

        if (canProceed)
        {
            decision.Add(Verb.Proceed, localSeat);
            optionByKey[(Verb.Proceed, -1)] = new LiveActionOption
            {
                Id = "proceed",
                Description = "Proceed",
                Action = "proceed"
            };
        }

        if (decision.Actions.Count == 0)
        {
            return LogNullAndReturn("rest 0 legal actions");
        }

        decision.SealForTest(allowAbandon: false);
        var ordered = new List<LiveActionOption>(decision.Actions.Count);
        foreach (var a in decision.Actions)
        {
            if (!optionByKey.TryGetValue((a.Verb, a.Source.Index), out var opt))
            {
                return LogNullAndReturn($"rest unmapped action {a.Verb}:{a.Source.Index}");
            }
            ordered.Add(opt);
        }

        return EncodeAndValidate(encoder, decision, ordered, localPlayer, $"rest seat={localSeat}");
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

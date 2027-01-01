using System;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Multiplayer.Messages.Game;
using MegaCrit.Sts2.Core.Multiplayer.Messages.Game.Sync;
using MegaCrit.Sts2.Core.Multiplayer.Serialization;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireNetMod.Capture;
using SpireNetMod.Core.Policy;
using SpireNetMod.Core.Tokenizer;

namespace SpireNetMod.Multiplayer;

internal sealed class VirtualBotSeat
{
    public VirtualBotSeat(
        int slotIndex,
        ulong netId,
        int seatIndex,
        string characterId,
        CycleBanState cycleBan,
        int stallThreshold)
    {
        SlotIndex = slotIndex;
        NetId = netId;
        SeatIndex = seatIndex;
        CharacterId = characterId;
        CycleBan = cycleBan;
        StallGuard = new StallGuard(stallThreshold);
    }

    public int SlotIndex { get; }
    public ulong NetId { get; }
    public int SeatIndex { get; set; }
    public string CharacterId { get; set; }
    public CycleBanState CycleBan { get; set; }
    public StallGuard StallGuard { get; }
    public string Status { get; set; } = "Waiting";
    public (int Act, int Floor)? LastChestOpenedFloor { get; set; }
    public DateTime CooldownUntilUtc { get; set; } = DateTime.MinValue;

    public bool HasOpenedChestThisFloor(RunState run)
    {
        return LastChestOpenedFloor is { } last
            && last.Act == run.CurrentActIndex
            && last.Floor == run.TotalFloor;
    }

    public void SendClientMessage<T>(NetHostGameService host, T message) where T : INetMessage
    {
        host._messageBus.SendMessageToAllHandlers(message, NetId);
        if (message.ShouldBroadcast)
        {
            host.BroadcastMessage(message, excludePeerId: NetId, channel: 0, overrideSenderId: NetId);
        }
    }

    public void SendAction(NetHostGameService host, RunManager rm, GameAction action)
    {
        var msg = new RequestEnqueueActionMessage
        {
            action = action.ToNetAction(),
            location = rm.RunLocationTargetedBuffer.CurrentLocation,
        };
        SendClientMessage(host, msg);
    }

    public bool ExecuteBotAction(
        NetHostGameService host,
        RunManager rm,
        RunState run,
        Player player,
        LiveActionBinding binding)
    {
        var loc = rm.RunLocationTargetedBuffer.CurrentLocation;
        switch (binding.Kind)
        {
            case SpireActionKind.PlayCard:
                if (binding.Card == null || binding.Card.Pile?.Type != PileType.Hand || !binding.Card.CanPlayTargeting(binding.Target))
                {
                    return false;
                }
                SendAction(host, rm, new PlayCardAction(binding.Card, binding.Target));
                CooldownUntilUtc = DateTime.UtcNow.AddMilliseconds(220);
                return true;

            case SpireActionKind.UsePotion:
            {
                if (binding.Potion == null || binding.Potion.HasBeenRemovedFromState || player.GetPotionSlotIndex(binding.Potion) < 0)
                {
                    return false;
                }
                var target = binding.Target;
                if (target == null && binding.Potion.IsValidTarget(player.Creature))
                {
                    target = player.Creature;
                }
                SendAction(host, rm, new UsePotionAction(binding.Potion, target, CombatManager.Instance.IsInProgress));
                CooldownUntilUtc = DateTime.UtcNow.AddMilliseconds(250);
                return true;
            }

            case SpireActionKind.DiscardPotion:
                if (binding.OptionIndex < 0
                    || binding.OptionIndex >= player.PotionSlots.Count
                    || binding.Potion == null
                    || !ReferenceEquals(player.PotionSlots[binding.OptionIndex], binding.Potion))
                {
                    return false;
                }
                SendAction(host, rm, new DiscardPotionGameAction(player, (uint)binding.OptionIndex, CombatManager.Instance.IsInProgress));
                CooldownUntilUtc = DateTime.UtcNow.AddMilliseconds(200);
                return true;

            case SpireActionKind.EndTurn:
            {
                var cs = CombatManager.Instance.DebugOnlyGetState();
                if (cs == null || CombatManager.Instance.IsPlayerReadyToEndTurn(player))
                {
                    return false;
                }
                int turnNumber = player.PlayerCombatState?.TurnNumber ?? cs.RoundNumber;
                SendAction(host, rm, new EndPlayerTurnAction(player, turnNumber));
                CooldownUntilUtc = DateTime.UtcNow.AddMilliseconds(350);
                return true;
            }

            case SpireActionKind.ChooseMapNode:
                if (binding.MapPoint == null || !LiveFrameCapture.GetTravelableMapPoints(run).Contains(binding.MapPoint))
                {
                    return false;
                }
                var sourceLoc = new MapLocation
                {
                    actIndex = run.CurrentActIndex,
                    coord = run.CurrentMapPoint?.coord,
                };
                var destVote = new MapVote
                {
                    mapGenerationCount = rm.MapSelectionSynchronizer?.MapGenerationCount ?? 0,
                    coord = binding.MapPoint.coord,
                };
                SendAction(host, rm, new VoteForMapCoordAction(player, sourceLoc, destVote));
                CooldownUntilUtc = DateTime.UtcNow.AddMilliseconds(400);
                return true;

            case SpireActionKind.ChooseRestOption:
                if (binding.OptionIndex < 0)
                {
                    return false;
                }
                SendClientMessage(host, new OptionIndexChosenMessage
                {
                    type = OptionIndexType.RestSite,
                    optionIndex = (uint)binding.OptionIndex,
                    location = loc,
                });
                CooldownUntilUtc = DateTime.UtcNow.AddMilliseconds(350);
                return true;

            case SpireActionKind.ChooseEventOption:
            {
                if (binding.OptionIndex < 0)
                {
                    return false;
                }
                var ev = rm.EventSynchronizer?.GetEventForPlayer(player);
                if (ev == null || ev.IsFinished)
                {
                    return false;
                }
                if (ev.IsShared)
                {
                    SendClientMessage(host, new VotedForSharedEventOptionMessage
                    {
                        optionIndex = (uint)binding.OptionIndex,
                        pageIndex = rm.EventSynchronizer!._pageIndex,
                        location = loc,
                    });
                }
                else
                {
                    SendClientMessage(host, new OptionIndexChosenMessage
                    {
                        type = OptionIndexType.Event,
                        optionIndex = (uint)binding.OptionIndex,
                        location = loc,
                    });
                }
                CooldownUntilUtc = DateTime.UtcNow.AddMilliseconds(500);
                return true;
            }

            case SpireActionKind.OpenChest:
                SendClientMessage(host, new TreasureChestOpenedMessage
                {
                    Location = loc,
                });
                LastChestOpenedFloor = (run.CurrentActIndex, run.TotalFloor);
                CooldownUntilUtc = DateTime.UtcNow.AddMilliseconds(350);
                return true;

            case SpireActionKind.ChooseTreasureRelic:
                if (binding.OptionIndex < 0)
                {
                    return false;
                }
                SendAction(host, rm, new PickRelicAction(player, binding.OptionIndex));
                CooldownUntilUtc = DateTime.UtcNow.AddMilliseconds(350);
                return true;

            case SpireActionKind.ClaimReward:
            {
                var rewardState = rm.RewardsSetSynchronizer?.GetRewardStateForPlayer(player);
                var stack = rewardState?.rewardsStack;
                if (stack == null || stack.Count == 0 || binding.OptionIndex < 0)
                {
                    return false;
                }
                SendClientMessage(host, new RewardSelectedMessage
                {
                    location = loc,
                    setId = stack[^1].set.Id,
                    rewardIndex = binding.OptionIndex,
                });
                CooldownUntilUtc = DateTime.UtcNow.AddMilliseconds(250);
                return true;
            }

            case SpireActionKind.Proceed:
            {
                var rewardState = rm.RewardsSetSynchronizer?.GetRewardStateForPlayer(player);
                var stack = rewardState?.rewardsStack;
                if (stack != null && stack.Count > 0 && !stack[^1].completionSource.Task.IsCompleted)
                {
                    SendClientMessage(host, new RewardSetSkippedMessage
                    {
                        location = loc,
                        setId = binding.OptionIndex >= 0 ? binding.OptionIndex : stack[^1].set.Id,
                    });
                    CooldownUntilUtc = DateTime.UtcNow.AddMilliseconds(300);
                    return true;
                }
                if (run.CurrentRoom is RestSiteRoom)
                {
                    SendClientMessage(host, new RestSiteSkippedMessage
                    {
                        Location = loc,
                    });
                    CooldownUntilUtc = DateTime.UtcNow.AddMilliseconds(350);
                    return true;
                }
                return false;
            }

            default:
                return false;
        }
    }
}

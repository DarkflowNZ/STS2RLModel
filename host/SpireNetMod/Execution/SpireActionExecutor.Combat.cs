using System;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireNetMod.Capture;
using SpireNetMod.Runtime;

namespace SpireNetMod.Execution;

internal static partial class SpireActionExecutor
{
    private static async Task<ActionExecutionResult> ExecutePlayCardAsync(LiveActionBinding binding)
    {
        var card = binding.Card;
        if (card == null || card.Pile?.Type != PileType.Hand)
        {
            return ActionExecutionResult.Fail("Card is no longer in hand");
        }

        if (!card.TryManualPlay(binding.Target))
        {
            return ActionExecutionResult.Fail($"Card {card.Id.Entry} cannot be played");
        }

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(10);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (!CombatManager.Instance.IsInProgress)
            {
                return ActionExecutionResult.Ok(true);
            }
            if (card.Pile?.Type != PileType.Hand && ArePlayerDrivenActionsSettled())
            {
                return ActionExecutionResult.Ok(true);
            }
            if (IsAwaitingPlayerInput())
            {
                return ActionExecutionResult.Ok(false, "Awaiting selection");
            }
        }

        return ActionExecutionResult.Ok(card.Pile?.Type != PileType.Hand, "Timed out waiting for card");
    }

    private static async Task<ActionExecutionResult> ExecuteUsePotionAsync(LiveActionBinding binding)
    {
        var player = GetLocalPlayer();
        var potion = binding.Potion;
        if (player == null || potion == null)
        {
            return ActionExecutionResult.Fail("Potion or local player unavailable");
        }

        potion.EnqueueManualUse(binding.Target);

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(8);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (IsAwaitingPlayerInput())
            {
                return ActionExecutionResult.Ok(false, "Awaiting selection");
            }
            if (HasPotionTransitioned(player, binding.OptionIndex, potion) && ArePlayerDrivenActionsSettled())
            {
                return ActionExecutionResult.Ok(true);
            }
        }

        return ActionExecutionResult.Ok(HasPotionTransitioned(player, binding.OptionIndex, potion), "Timed out waiting for potion");
    }

    private static async Task<ActionExecutionResult> ExecuteDiscardPotionAsync(LiveActionBinding binding)
    {
        var player = GetLocalPlayer();
        var potion = binding.Potion;
        if (player == null || potion == null || binding.OptionIndex < 0)
        {
            return ActionExecutionResult.Fail("Potion or local player unavailable");
        }

        RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(new DiscardPotionGameAction(
            player,
            (uint)binding.OptionIndex,
            CombatManager.Instance.IsInProgress));

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(5);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (HasPotionTransitioned(player, binding.OptionIndex, potion))
            {
                return ActionExecutionResult.Ok(true);
            }
        }

        return ActionExecutionResult.Ok(HasPotionTransitioned(player, binding.OptionIndex, potion), "Timed out waiting for potion discard");
    }

    private static async Task<ActionExecutionResult> ExecuteEndTurnAsync()
    {
        var player = GetLocalPlayer();
        var cm = CombatManager.Instance;
        if (player == null || cm == null || !cm.IsInProgress)
        {
            return ActionExecutionResult.Fail("Not in combat");
        }

        if (cm.IsPlayerReadyToEndTurn(player))
        {
            return ActionExecutionResult.Ok(true, "Already ended turn");
        }

        if (cm.IsPaused)
        {
            cm.Unpause();
        }

        var cs = cm.DebugOnlyGetState();
        var prevRound = cs?.RoundNumber ?? 0;
        var endTurnBtn = NCombatRoom.Instance?.Ui?.EndTurnButton;
        if (endTurnBtn == null || !GodotObject.IsInstanceValid(endTurnBtn))
        {
            return ActionExecutionResult.Fail("End turn button unavailable");
        }

        endTurnBtn.DebugPress();
        await WaitForEndTurnLongPressAsync(endTurnBtn);
        if (GodotObject.IsInstanceValid(endTurnBtn))
        {
            endTurnBtn.CallReleaseLogic();
            endTurnBtn.DebugRelease();
        }

        if (cm.IsPaused)
        {
            cm.Unpause();
        }

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(5);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (!cm.IsInProgress)
            {
                return ActionExecutionResult.Ok(true);
            }
            var curState = cm.DebugOnlyGetState();
            if (curState == null || curState.RoundNumber != prevRound || curState.CurrentSide != CombatSide.Player)
            {
                return ActionExecutionResult.Ok(true);
            }
            if (cm.IsPlayerReadyToEndTurn(player))
            {
                return ActionExecutionResult.Ok(true);
            }
        }

        return ActionExecutionResult.Ok(false, "End turn pending");
    }

    private static async Task WaitForEndTurnLongPressAsync(NEndTurnButton btn)
    {
        if (btn._longPressBar is not NEndTurnLongPressBar bar || !bar._enabled)
        {
            return;
        }

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(0.6);
        while (DateTime.UtcNow < deadline)
        {
            if (!GodotObject.IsInstanceValid(btn) || !CombatManager.Instance.IsInProgress)
            {
                return;
            }
            await GameThread.WaitForNextFrameAsync();
        }
    }

    private static bool HasPotionTransitioned(Player player, int slotIndex, PotionModel potion)
    {
        if (potion.HasBeenRemovedFromState)
        {
            return true;
        }
        if (slotIndex < 0 || slotIndex >= player.PotionSlots.Count)
        {
            return true;
        }
        return !ReferenceEquals(player.PotionSlots[slotIndex], potion);
    }
}

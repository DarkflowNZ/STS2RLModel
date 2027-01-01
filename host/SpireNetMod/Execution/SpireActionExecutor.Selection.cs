using System;
using System.Linq;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using SpireNetMod.Capture;
using SpireNetMod.Runtime;

namespace SpireNetMod.Execution;

internal static partial class SpireActionExecutor
{
    private static async Task<ActionExecutionResult> ExecuteSelectDeckCardAsync(LiveActionBinding binding)
    {
        var overlay = NOverlayStack.Instance?.Peek();
        if (overlay is NChooseACardSelectionScreen chooseScreen)
        {
            var holder = binding.UiNode as NCardHolder;
            if (holder == null || !GodotObject.IsInstanceValid(holder))
            {
                holder = FindDescendants<NGridCardHolder>(chooseScreen)
                    .FirstOrDefault(h => GodotObject.IsInstanceValid(h) && ReferenceEquals(h.CardModel, binding.Card));
            }
            if (holder == null || !GodotObject.IsInstanceValid(holder))
            {
                return ActionExecutionResult.Fail("Choose-a-card holder unavailable");
            }

            holder.EmitSignal(NCardHolder.SignalName.Pressed, holder);
            var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(8);
            while (DateTime.UtcNow < deadline)
            {
                await GameThread.WaitForNextFrameAsync();
                if (!ReferenceEquals(NOverlayStack.Instance?.Peek(), chooseScreen))
                {
                    return ActionExecutionResult.Ok(true);
                }
            }
            return ActionExecutionResult.Ok(false, "Choose-a-card pending");
        }

        if (overlay is NCardGridSelectionScreen gridScreen)
        {
            var holder = binding.UiNode as NGridCardHolder;
            if (holder == null || !GodotObject.IsInstanceValid(holder))
            {
                holder = FindDescendants<NGridCardHolder>(gridScreen)
                    .FirstOrDefault(h => GodotObject.IsInstanceValid(h) && h.Visible && ReferenceEquals(h.CardModel, binding.Card));
            }
            if (holder == null || !GodotObject.IsInstanceValid(holder))
            {
                return ActionExecutionResult.Fail("Grid card holder unavailable");
            }

            holder.EmitSignal(NCardHolder.SignalName.Pressed, holder);
            await GameThread.WaitForNextFrameAsync();
            await GameThread.WaitForNextFrameAsync();
            return ActionExecutionResult.Ok(true);
        }

        var hand = NCombatRoom.Instance?.Ui?.Hand;
        if (hand != null && GodotObject.IsInstanceValid(hand) && hand.IsInCardSelection)
        {
            var handHolder = binding.UiNode as NHandCardHolder;
            if (handHolder == null || !GodotObject.IsInstanceValid(handHolder))
            {
                handHolder = hand.ActiveHolders.FirstOrDefault(h => GodotObject.IsInstanceValid(h) && ReferenceEquals(h.CardModel, binding.Card));
            }
            if (handHolder == null || !GodotObject.IsInstanceValid(handHolder))
            {
                return ActionExecutionResult.Fail("Hand selection holder unavailable");
            }

            hand.Call(
                hand.CurrentMode == NPlayerHand.Mode.UpgradeSelect
                    ? NPlayerHand.MethodName.SelectCardInUpgradeMode
                    : NPlayerHand.MethodName.SelectCardInSimpleMode,
                handHolder);
            hand.Call(NPlayerHand.MethodName.CheckIfSelectionComplete);
            await GameThread.WaitForNextFrameAsync();
            await GameThread.WaitForNextFrameAsync();
            return ActionExecutionResult.Ok(true);
        }

        return ActionExecutionResult.Fail("No active card selection screen");
    }

    private static async Task<ActionExecutionResult> ExecuteConfirmSelectionAsync(LiveActionBinding binding)
    {
        var btn = binding.UiNode as NConfirmButton;
        if (btn == null || !GodotObject.IsInstanceValid(btn))
        {
            var overlay = NOverlayStack.Instance?.Peek();
            if (overlay is NCardGridSelectionScreen gridScreen)
            {
                btn = LiveFrameCapture.FindGridConfirmButton(gridScreen, out _);
            }
            else
            {
                var hand = NCombatRoom.Instance?.Ui?.Hand;
                btn = hand?.GetNodeOrNull<NConfirmButton>("%SelectModeConfirmButton")
                    ?? hand?.GetNodeOrNull<NConfirmButton>("SelectModeConfirmButton");
            }
        }

        if (btn == null || !GodotObject.IsInstanceValid(btn) || !btn.IsEnabled)
        {
            return ActionExecutionResult.Fail("Confirm button unavailable");
        }

        var prevOverlay = NOverlayStack.Instance?.Peek();
        btn.ForceClick();

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(8);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (!ReferenceEquals(NOverlayStack.Instance?.Peek(), prevOverlay))
            {
                return ActionExecutionResult.Ok(true);
            }
            var hand = NCombatRoom.Instance?.Ui?.Hand;
            if (prevOverlay == null && (hand == null || !GodotObject.IsInstanceValid(hand) || !hand.IsInCardSelection))
            {
                return ActionExecutionResult.Ok(true);
            }
        }
        return ActionExecutionResult.Ok(false, "Confirm pending");
    }

    private static async Task<ActionExecutionResult> ExecuteSkipCardSelectionAsync(LiveActionBinding binding)
    {
        var prevOverlay = NOverlayStack.Instance?.Peek();
        if (binding.UiNode is NButton nbtn && GodotObject.IsInstanceValid(nbtn))
        {
            nbtn.ForceClick();
        }
        else if (binding.UiNode is BaseButton bbtn && GodotObject.IsInstanceValid(bbtn))
        {
            bbtn.EmitSignal(BaseButton.SignalName.Pressed);
        }
        else
        {
            return ActionExecutionResult.Fail("Skip button unavailable");
        }

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(8);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (!ReferenceEquals(NOverlayStack.Instance?.Peek(), prevOverlay))
            {
                return ActionExecutionResult.Ok(true);
            }
        }
        return ActionExecutionResult.Ok(false, "Skip pending");
    }
}

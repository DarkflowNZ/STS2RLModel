using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Runs;
using SpireNetMod.Capture;

namespace SpireNetMod.Execution;

internal readonly record struct ActionExecutionResult(bool Success, bool Stable, string Message)
{
    public static ActionExecutionResult Ok(bool stable, string message = "OK") => new(true, stable, message);
    public static ActionExecutionResult Fail(string message) => new(false, false, message);
}

internal static partial class SpireActionExecutor
{
    private const string LogPrefix = "[SpireNetMod.Exec]";

    public static async Task<ActionExecutionResult> ExecuteAsync(LiveActionBinding binding)
    {
        if (!ActionExecutionGate.Shared.TryAcquire(binding.Kind.ToString(), out var lease))
        {
            return ActionExecutionResult.Fail("Action already in flight");
        }

        try
        {
            return binding.Kind switch
            {
                SpireActionKind.PlayCard => await ExecutePlayCardAsync(binding),
                SpireActionKind.UsePotion => await ExecuteUsePotionAsync(binding),
                SpireActionKind.DiscardPotion => await ExecuteDiscardPotionAsync(binding),
                SpireActionKind.EndTurn => await ExecuteEndTurnAsync(),
                SpireActionKind.ChooseMapNode => await ExecuteChooseMapNodeAsync(binding),
                SpireActionKind.ClaimReward => await ExecuteClaimRewardAsync(binding),
                SpireActionKind.ChooseRewardCard => await ExecuteChooseRewardCardAsync(binding),
                SpireActionKind.SkipRewardCards => await ExecuteSkipRewardCardsAsync(binding),
                SpireActionKind.Proceed => await ExecuteProceedAsync(binding),
                SpireActionKind.ChooseRestOption => await ExecuteChooseRestOptionAsync(binding),
                SpireActionKind.ChooseEventOption => await ExecuteChooseEventOptionAsync(binding),
                SpireActionKind.OpenChest => await ExecuteOpenChestAsync(binding),
                SpireActionKind.ChooseTreasureRelic => await ExecuteChooseTreasureRelicAsync(binding),
                SpireActionKind.OpenShopInventory => await ExecuteOpenShopInventoryAsync(),
                SpireActionKind.CloseShopInventory => await ExecuteCloseShopInventoryAsync(),
                SpireActionKind.BuyCard => await ExecuteBuyShopEntryAsync(binding),
                SpireActionKind.BuyRelic => await ExecuteBuyShopEntryAsync(binding),
                SpireActionKind.BuyPotion => await ExecuteBuyShopEntryAsync(binding),
                SpireActionKind.RemoveCardAtShop => await ExecuteRemoveCardAtShopAsync(binding),
                SpireActionKind.SelectDeckCard => await ExecuteSelectDeckCardAsync(binding),
                SpireActionKind.ConfirmSelection => await ExecuteConfirmSelectionAsync(binding),
                SpireActionKind.SkipCardSelection => await ExecuteSkipCardSelectionAsync(binding),
                _ => ActionExecutionResult.Fail($"Unsupported action kind: {binding.Kind}"),
            };
        }
        catch (Exception ex)
        {
            Log.Warn($"{LogPrefix} {binding.Kind} failed: {ex.GetType().Name}: {ex.Message}");
            return ActionExecutionResult.Fail(ex.Message);
        }
        finally
        {
            lease?.Release();
        }
    }

    private static Player? GetLocalPlayer()
    {
        var run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null || run.Players.Count == 0)
        {
            return null;
        }
        return LocalContext.GetMe(run) ?? run.Players[0];
    }

    private static bool ArePlayerDrivenActionsSettled()
    {
        var rm = RunManager.Instance;
        if (rm == null)
        {
            return true;
        }
        var aq = rm.ActionQueueSet;
        if (aq != null && !aq.IsEmpty)
        {
            return false;
        }
        return true;
    }

    private static bool IsAwaitingPlayerInput()
    {
        if (NOverlayStack.Instance?.Peek() != null)
        {
            return true;
        }
        var hand = NCombatRoom.Instance?.Ui?.Hand;
        return hand != null && GodotObject.IsInstanceValid(hand) && hand.IsInCardSelection;
    }

    private static void ObserveTask(Task task, string label)
    {
        _ = task.ContinueWith(
            t =>
            {
                if (t.IsFaulted && t.Exception != null)
                {
                    Log.Warn($"{LogPrefix} Background task {label} faulted: {t.Exception.GetBaseException().Message}");
                }
            },
            TaskScheduler.Default);
    }

    private static T? GetPrivateField<T>(object instance, string fieldName) where T : class
    {
        for (var type = instance.GetType(); type != null; type = type.BaseType)
        {
            var field = type.GetField(
                fieldName,
                System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public);
            if (field != null)
            {
                return field.GetValue(instance) as T;
            }
        }
        return null;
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

using System;
using System.Linq;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Runs;
using SpireNetMod.Capture;
using SpireNetMod.Runtime;

namespace SpireNetMod.Execution;

internal static partial class SpireActionExecutor
{
    private static async Task<ActionExecutionResult> ExecuteChooseMapNodeAsync(LiveActionBinding binding)
    {
        var mapScreen = NMapScreen.Instance ?? ActiveScreenContext.Instance?.GetCurrentScreen() as NMapScreen;
        if (mapScreen == null || !GodotObject.IsInstanceValid(mapScreen))
        {
            return ActionExecutionResult.Fail("Map screen unavailable");
        }

        var node = binding.UiNode as NMapPoint;
        if (node == null || !GodotObject.IsInstanceValid(node))
        {
            node = FindDescendants<NMapPoint>(mapScreen)
                .FirstOrDefault(n => GodotObject.IsInstanceValid(n) && n.IsEnabled && n.IsTravelable && ReferenceEquals(n.Point, binding.MapPoint));
        }
        if (node == null || !GodotObject.IsInstanceValid(node))
        {
            return ActionExecutionResult.Fail("Map node unavailable");
        }

        var run = RunManager.Instance.DebugOnlyGetState();
        var prevRoom = run?.CurrentRoom;
        var isMultiplayer = run != null && RunManager.Instance.NetService.Type.IsMultiplayer() && run.Players.Count > 1;
        var roomEntered = false;

        void OnRoomEntered() => roomEntered = true;
        RunManager.Instance.RoomEntered += OnRoomEntered;
        try
        {
            if (isMultiplayer)
            {
                mapScreen.OnMapPointSelectedLocally(node);
            }
            else
            {
                node.ForceClick();
            }

            var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(10);
            while (DateTime.UtcNow < deadline)
            {
                await GameThread.WaitForNextFrameAsync();
                if (roomEntered || !ReferenceEquals(RunManager.Instance.DebugOnlyGetState()?.CurrentRoom, prevRoom))
                {
                    return ActionExecutionResult.Ok(true);
                }
                if (isMultiplayer && binding.MapPoint != null)
                {
                    var local = GetLocalPlayer();
                    if (local != null)
                    {
                        var vote = RunManager.Instance.MapSelectionSynchronizer?.GetVote(local);
                        if (vote.HasValue && vote.Value.coord == binding.MapPoint.coord)
                        {
                            return ActionExecutionResult.Ok(true, "Map vote cast");
                        }
                    }
                }
            }
            return ActionExecutionResult.Ok(false, "Map transition pending");
        }
        finally
        {
            RunManager.Instance.RoomEntered -= OnRoomEntered;
        }
    }

    private static async Task<ActionExecutionResult> ExecuteClaimRewardAsync(LiveActionBinding binding)
    {
        var btn = binding.UiNode as NRewardButton;
        if (btn == null || !GodotObject.IsInstanceValid(btn) || !btn.IsEnabled)
        {
            return ActionExecutionResult.Fail("Reward button unavailable");
        }

        var prevScreen = ActiveScreenContext.Instance?.GetCurrentScreen();
        var rewardsScreen = prevScreen as NRewardsScreen;
        var prevRewardCount = rewardsScreen?._rewardsSet?.Rewards?.Count ?? -1;

        btn.ForceClick();

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(8);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            var curScreen = ActiveScreenContext.Instance?.GetCurrentScreen();
            if (!ReferenceEquals(curScreen, prevScreen))
            {
                if (curScreen is NCardRewardSelectionScreen cr && (cr._options == null || cr._options.Count == 0))
                {
                    continue;
                }
                return ActionExecutionResult.Ok(true);
            }
            if (!GodotObject.IsInstanceValid(btn) || !btn.IsEnabled)
            {
                return ActionExecutionResult.Ok(true);
            }
            if (rewardsScreen != null && prevRewardCount >= 0
                && (rewardsScreen._rewardsSet?.Rewards?.Count ?? 0) != prevRewardCount)
            {
                return ActionExecutionResult.Ok(true);
            }
        }
        return ActionExecutionResult.Ok(false, "Claim reward pending");
    }

    private static async Task<ActionExecutionResult> ExecuteChooseRewardCardAsync(LiveActionBinding binding)
    {
        var prevScreen = ActiveScreenContext.Instance?.GetCurrentScreen();
        var holder = binding.UiNode as NCardHolder;
        if (holder == null || !GodotObject.IsInstanceValid(holder))
        {
            if (prevScreen is NCardRewardSelectionScreen cr)
            {
                holder = FindDescendants<NCardHolder>(cr)
                    .FirstOrDefault(h => GodotObject.IsInstanceValid(h) && ReferenceEquals(h.CardModel, binding.Card));
            }
        }
        if (holder == null || !GodotObject.IsInstanceValid(holder))
        {
            return ActionExecutionResult.Fail("Reward card holder unavailable");
        }

        holder.EmitSignal(NCardHolder.SignalName.Pressed, holder);

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(8);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (!ReferenceEquals(ActiveScreenContext.Instance?.GetCurrentScreen(), prevScreen))
            {
                return ActionExecutionResult.Ok(true);
            }
        }
        return ActionExecutionResult.Ok(false, "Choose reward card pending");
    }

    private static async Task<ActionExecutionResult> ExecuteSkipRewardCardsAsync(LiveActionBinding binding)
    {
        var prevScreen = ActiveScreenContext.Instance?.GetCurrentScreen();
        var prevOverlay = NOverlayStack.Instance?.Peek();
        var prevCardScreen = prevScreen as NCardRewardSelectionScreen;
        var prevOptCount = prevCardScreen?._options?.Count ?? 0;
        var prevFirstCard = prevOptCount > 0 ? prevCardScreen!._options[0].Card : null;
        var btn = binding.UiNode as NCardRewardAlternativeButton;
        if (btn == null || !GodotObject.IsInstanceValid(btn) || !btn.IsEnabled)
        {
            if (prevScreen is Node root)
            {
                var buttons = FindDescendants<NCardRewardAlternativeButton>(root)
                    .Where(b => GodotObject.IsInstanceValid(b) && b.IsVisibleInTree() && b.IsEnabled)
                    .ToArray();
                btn = binding.OptionIndex >= 0 && binding.OptionIndex < buttons.Length
                    ? buttons[binding.OptionIndex]
                    : buttons.FirstOrDefault();
            }
        }
        if (btn == null || !GodotObject.IsInstanceValid(btn))
        {
            return ActionExecutionResult.Fail("Skip reward button unavailable");
        }

        bool isSkip = string.IsNullOrEmpty(binding.OptionId)
            || string.Equals(binding.OptionId, "SKIP", StringComparison.OrdinalIgnoreCase);

        btn.ForceClick();

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(8);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (!ReferenceEquals(ActiveScreenContext.Instance?.GetCurrentScreen(), prevScreen)
                || !ReferenceEquals(NOverlayStack.Instance?.Peek(), prevOverlay))
            {
                if (isSkip)
                {
                    LiveFrameCapture.MarkCardRewardSkipped(binding.OwnerReward);
                }
                return ActionExecutionResult.Ok(true);
            }
            if (!isSkip && prevCardScreen != null)
            {
                var curOpts = prevCardScreen._options;
                if ((curOpts?.Count ?? 0) != prevOptCount
                    || (curOpts is { Count: > 0 } && !ReferenceEquals(curOpts[0].Card, prevFirstCard))
                    || !GodotObject.IsInstanceValid(btn)
                    || !btn.IsEnabled)
                {
                    return ActionExecutionResult.Ok(true);
                }
            }
        }
        return ActionExecutionResult.Ok(false, "Skip reward cards pending");
    }

    private static async Task<ActionExecutionResult> ExecuteProceedAsync(LiveActionBinding binding)
    {
        var prevScreen = ActiveScreenContext.Instance?.GetCurrentScreen();
        var btn = binding.UiNode as NButton;
        if (btn == null || !GodotObject.IsInstanceValid(btn))
        {
            btn = prevScreen switch
            {
                NRewardsScreen r => r._proceedButton,
                NRestSiteRoom rs => rs.ProceedButton,
                NTreasureRoom tr => tr.ProceedButton,
                NMerchantRoom mr => mr.ProceedButton,
                _ => null,
            };
        }
        if (btn == null || !GodotObject.IsInstanceValid(btn) || !btn.IsEnabled)
        {
            return ActionExecutionResult.Fail("Proceed button unavailable");
        }

        btn.ForceClick();

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(8);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (!ReferenceEquals(ActiveScreenContext.Instance?.GetCurrentScreen(), prevScreen))
            {
                return ActionExecutionResult.Ok(true);
            }
        }
        return ActionExecutionResult.Ok(false, "Proceed pending");
    }

    private static async Task<ActionExecutionResult> ExecuteChooseRestOptionAsync(LiveActionBinding binding)
    {
        var sync = RunManager.Instance?.RestSiteSynchronizer;
        var options = sync?.GetLocalOptions();
        if (sync == null || options == null || binding.OptionIndex < 0 || binding.OptionIndex >= options.Count)
        {
            return ActionExecutionResult.Fail("Rest option unavailable");
        }

        var selected = options[binding.OptionIndex];
        var optId = selected.OptionId ?? "";
        var chooseTask = sync.ChooseLocalOption(binding.OptionIndex);
        ObserveTask(chooseTask, $"rest:{optId}");

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(8);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (NOverlayStack.Instance?.Peek() != null)
            {
                return ActionExecutionResult.Ok(true);
            }
            if (ActiveScreenContext.Instance?.GetCurrentScreen() is not NRestSiteRoom)
            {
                return ActionExecutionResult.Ok(true);
            }
            if (chooseTask.IsCompleted)
            {
                if (chooseTask.IsFaulted)
                {
                    return ActionExecutionResult.Fail(chooseTask.Exception?.GetBaseException().Message ?? "Rest option failed");
                }
                return ActionExecutionResult.Ok(true);
            }
        }
        return ActionExecutionResult.Ok(false, "Rest option pending");
    }

    private static async Task<ActionExecutionResult> ExecuteChooseEventOptionAsync(LiveActionBinding binding)
    {
        var sync = RunManager.Instance?.EventSynchronizer;
        var eventModel = sync?.GetLocalEvent();
        if (sync == null || eventModel == null)
        {
            return ActionExecutionResult.Fail("Event state unavailable");
        }

        if (eventModel.IsFinished)
        {
            if (NMapScreen.Instance == null)
            {
                return ActionExecutionResult.Fail("Map screen not ready for event proceed");
            }
            var proceedTask = NEventRoom.Proceed();
            var done = await GameThread.WaitForGameTaskAsync(proceedTask, TimeSpan.FromSeconds(10));
            if (!done)
            {
                ObserveTask(proceedTask, "event:proceed");
                return ActionExecutionResult.Ok(false, "Event proceed timed out");
            }
            if (proceedTask.IsFaulted)
            {
                return ActionExecutionResult.Fail(proceedTask.Exception?.GetBaseException().Message ?? "Event proceed failed");
            }
            var exitDeadline = DateTime.UtcNow + TimeSpan.FromSeconds(5);
            while (DateTime.UtcNow < exitDeadline)
            {
                await GameThread.WaitForNextFrameAsync();
                if (ActiveScreenContext.Instance?.GetCurrentScreen() is not NEventRoom)
                {
                    return ActionExecutionResult.Ok(true);
                }
            }
            return ActionExecutionResult.Ok(false, "Event exit pending");
        }

        var prevId = eventModel.Id?.Entry;
        var prevDescKey = eventModel.Description?.LocEntryKey;
        var prevOptions = eventModel.CurrentOptions;
        var prevCount = prevOptions?.Count ?? 0;
        var prevFirstOpt = prevCount > 0 ? prevOptions![0] : null;
        var prevFirstKey = prevFirstOpt?.TextKey;
        if (binding.OptionIndex < 0 || binding.OptionIndex >= prevCount)
        {
            return ActionExecutionResult.Fail("Event option index out of range");
        }

        sync.ChooseLocalOption(binding.OptionIndex);

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(8);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (NOverlayStack.Instance?.Peek() != null)
            {
                return ActionExecutionResult.Ok(true);
            }
            if (ActiveScreenContext.Instance?.GetCurrentScreen() is not NEventRoom)
            {
                return ActionExecutionResult.Ok(true);
            }
            var cur = sync.GetLocalEvent();
            if (cur == null
                || cur.IsFinished
                || cur.Id?.Entry != prevId
                || cur.Description?.LocEntryKey != prevDescKey
                || cur.CurrentOptions.Count != prevCount
                || (prevCount > 0 && cur.CurrentOptions.Count > 0
                    && (!ReferenceEquals(cur.CurrentOptions[0], prevFirstOpt)
                        || cur.CurrentOptions[0].TextKey != prevFirstKey)))
            {
                return ActionExecutionResult.Ok(true);
            }
        }
        return ActionExecutionResult.Ok(false, "Event option pending");
    }

    private static async Task<ActionExecutionResult> ExecuteOpenChestAsync(LiveActionBinding binding)
    {
        var btn = binding.UiNode as NButton;
        if (btn == null || !GodotObject.IsInstanceValid(btn))
        {
            if (ActiveScreenContext.Instance?.GetCurrentScreen() is NTreasureRoom tr)
            {
                btn = tr.GetNodeOrNull<NButton>("%Chest");
            }
        }
        if (btn == null || !GodotObject.IsInstanceValid(btn) || !btn.IsEnabled)
        {
            return ActionExecutionResult.Fail("Chest button unavailable");
        }

        btn.ForceClick();

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(8);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            var relics = RunManager.Instance?.TreasureRoomRelicSynchronizer?.CurrentRelics;
            if (relics != null && relics.Count > 0)
            {
                return ActionExecutionResult.Ok(true);
            }
            if (ActiveScreenContext.Instance?.GetCurrentScreen() is NTreasureRoom room && room.ProceedButton?.IsVisibleInTree() == true)
            {
                return ActionExecutionResult.Ok(true);
            }
        }
        return ActionExecutionResult.Ok(false, "Open chest pending");
    }

    private static async Task<ActionExecutionResult> ExecuteChooseTreasureRelicAsync(LiveActionBinding binding)
    {
        var sync = RunManager.Instance?.TreasureRoomRelicSynchronizer;
        var relics = sync?.CurrentRelics;
        if (sync == null || relics == null || binding.OptionIndex < 0 || binding.OptionIndex >= relics.Count)
        {
            return ActionExecutionResult.Fail("Treasure relic unavailable");
        }

        var run = RunManager.Instance?.DebugOnlyGetState();
        var isMultiplayer = run != null && RunManager.Instance?.NetService.Type.IsMultiplayer() == true && run.Players.Count > 1;
        sync.PickRelicLocally(binding.OptionIndex);

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(8);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (ActiveScreenContext.Instance?.GetCurrentScreen() is NTreasureRoom room && room.ProceedButton?.IsVisibleInTree() == true)
            {
                return ActionExecutionResult.Ok(true);
            }
            if (ActiveScreenContext.Instance?.GetCurrentScreen() is not NTreasureRoom)
            {
                return ActionExecutionResult.Ok(true);
            }
            if (isMultiplayer)
            {
                var local = GetLocalPlayer();
                if (local != null && sync.GetPlayerVote(local).voteReceived)
                {
                    return ActionExecutionResult.Ok(true, "Relic vote cast");
                }
            }
        }
        return ActionExecutionResult.Ok(false, "Treasure relic pending");
    }

    private static async Task<ActionExecutionResult> ExecuteOpenShopInventoryAsync()
    {
        if (ActiveScreenContext.Instance?.GetCurrentScreen() is not NMerchantRoom room)
        {
            return ActionExecutionResult.Fail("Not in merchant room");
        }

        room.OpenInventory();

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(5);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (ActiveScreenContext.Instance?.GetCurrentScreen() is NMerchantInventory inv && inv.IsOpen)
            {
                return ActionExecutionResult.Ok(true);
            }
        }
        return ActionExecutionResult.Ok(false, "Open shop pending");
    }

    private static async Task<ActionExecutionResult> ExecuteCloseShopInventoryAsync()
    {
        var inv = ActiveScreenContext.Instance?.GetCurrentScreen() as NMerchantInventory
            ?? NOverlayStack.Instance?.Peek() as NMerchantInventory
            ?? (ActiveScreenContext.Instance?.GetCurrentScreen() as NMerchantRoom)?.Inventory;
        if (inv == null || !GodotObject.IsInstanceValid(inv) || !inv.IsOpen)
        {
            return ActionExecutionResult.Fail("Shop inventory is not open");
        }

        var backBtn = inv.GetNodeOrNull<NButton>("%BackButton");
        if (backBtn == null || !GodotObject.IsInstanceValid(backBtn))
        {
            return ActionExecutionResult.Fail("Shop back button unavailable");
        }

        backBtn.ForceClick();

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(5);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (!GodotObject.IsInstanceValid(inv) || !inv.IsOpen)
            {
                return ActionExecutionResult.Ok(true);
            }
        }
        return ActionExecutionResult.Ok(false, "Close shop pending");
    }

    private static async Task<ActionExecutionResult> ExecuteBuyShopEntryAsync(LiveActionBinding binding)
    {
        var invScreen = ActiveScreenContext.Instance?.GetCurrentScreen() as NMerchantInventory
            ?? NOverlayStack.Instance?.Peek() as NMerchantInventory;
        var inv = invScreen?.Inventory;
        var entry = binding.ShopEntry;
        if (inv == null || entry == null || !entry.IsStocked)
        {
            return ActionExecutionResult.Fail("Shop entry unavailable");
        }

        var prevGold = inv.Player.Gold;
        var task = entry.OnTryPurchaseWrapper(inv, false);
        var done = await GameThread.WaitForGameTaskAsync(task, TimeSpan.FromSeconds(8));
        if (!done)
        {
            ObserveTask(task, $"shop:{binding.Kind}");
            return ActionExecutionResult.Ok(false, "Purchase timed out");
        }
        if (task.IsFaulted)
        {
            return ActionExecutionResult.Fail(task.Exception?.GetBaseException().Message ?? "Purchase failed");
        }
        if (!task.Result)
        {
            return ActionExecutionResult.Fail("Purchase rejected");
        }

        if (!entry.IsStocked || inv.Player.Gold != prevGold)
        {
            return ActionExecutionResult.Ok(true);
        }

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(4);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (!entry.IsStocked || inv.Player.Gold != prevGold)
            {
                return ActionExecutionResult.Ok(true);
            }
        }
        return ActionExecutionResult.Ok(true);
    }

    private static async Task<ActionExecutionResult> ExecuteRemoveCardAtShopAsync(LiveActionBinding binding)
    {
        var invScreen = ActiveScreenContext.Instance?.GetCurrentScreen() as NMerchantInventory
            ?? NOverlayStack.Instance?.Peek() as NMerchantInventory;
        var inv = invScreen?.Inventory;
        var entry = binding.ShopEntry as MerchantCardRemovalEntry ?? inv?.CardRemovalEntry;
        if (inv == null || entry == null || !entry.IsStocked)
        {
            return ActionExecutionResult.Fail("Card removal unavailable");
        }

        var task = entry.OnTryPurchaseWrapper(inv, false);
        ObserveTask(task, "shop:remove_card");

        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(8);
        while (DateTime.UtcNow < deadline)
        {
            await GameThread.WaitForNextFrameAsync();
            if (NOverlayStack.Instance?.Peek() is NCardGridSelectionScreen)
            {
                return ActionExecutionResult.Ok(true);
            }
            if (task.IsCompleted && task.IsFaulted)
            {
                return ActionExecutionResult.Fail(task.Exception?.GetBaseException().Message ?? "Card removal failed");
            }
        }
        return ActionExecutionResult.Ok(false, "Card removal pending");
    }
}

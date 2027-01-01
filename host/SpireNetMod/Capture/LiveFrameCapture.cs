using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Potions;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireHost.Driver.Combat;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Vocab;

namespace SpireNetMod.Capture;

internal enum CaptureDeltaStatus
{
    None = 0,
    Unchanged = 1,
    Captured = 2,
}

internal static partial class LiveFrameCapture
{
    public const int TrainingResetFlags = 15131;
    private const string LogPrefix = "[SpireNetMod.Capture]";

    private static readonly object InitGate = new();
    private static string _vocabDir = "";
    private static int _resetFlags = TrainingResetFlags;
    private static ObsEncoder? _encoder;
    private static RunState? _cachedRun;
    private static RunContext? _cachedCtx;
    private static FieldInfo? _seatMapOpenField;
    private static FieldInfo? _seatFlagsField;
    private static int _episodeSeq = 1;
    private static int _stepSeq;
    private static (RunState Run, int Act, int Floor)? _lastOpenedShop;
    private static RunState? _cachedHistoryRun;
    private static int _cachedHistoryActs;
    private static int _cachedHistoryLastActLen;
    private static int _cachedHistoryLastRoomsLen;
    private static bool _cachedHistoryInCombat;
    private static int _cachedCombatsWon;
    private static int _cachedElitesWon;
    private static int _cachedBossesWon;
    private static int _cachedLastWonRoomType = -1;
    private static int _cachedLastWonTotalFloor = -1;
    private static ulong? _skipPayloadHash;
    private static bool _lastEncodeSkipped;
    private static ulong _lastPayloadHash;

    public static void Configure(string vocabDir)
    {
        lock (InitGate)
        {
            _vocabDir = vocabDir;
            _encoder = null;
        }
    }

    public static void ConfigureResetFlags(int? resetFlags)
    {
        int resolved = resetFlags ?? TrainingResetFlags;
        lock (InitGate)
        {
            _resetFlags = resolved;
            if (_encoder != null)
            {
                _encoder.Options = EncoderOptions.FromResetFlags(_resetFlags, viewMode: 0, viewSeat: -1);
            }
        }
    }

    public static (CaptureDeltaStatus Status, LiveFrameSnapshot? Snapshot) CaptureFrameIfChanged(
        ref ulong lastQuickStamp,
        ref ulong lastPayloadHash,
        bool forceFull)
        => CaptureFrameIfChanged(ref lastQuickStamp, ref lastPayloadHash, bypassQuickStamp: forceFull, forceEmit: forceFull);

    public static (CaptureDeltaStatus Status, LiveFrameSnapshot? Snapshot) CaptureFrameIfChanged(
        ref ulong lastQuickStamp,
        ref ulong lastPayloadHash,
        bool bypassQuickStamp,
        bool forceEmit)
    {
        if (!TryComputeQuickStateStamp(out ulong quickStamp))
        {
            lastQuickStamp = 0;
            lastPayloadHash = 0;
            return (CaptureDeltaStatus.None, null);
        }

        if (!bypassQuickStamp && quickStamp != 0 && quickStamp == lastQuickStamp)
        {
            return (CaptureDeltaStatus.Unchanged, null);
        }

        _skipPayloadHash = (!forceEmit && lastPayloadHash != 0) ? lastPayloadHash : null;
        _lastEncodeSkipped = false;
        _lastPayloadHash = 0;
        try
        {
            var snap = CaptureFrame();
            if (_lastEncodeSkipped)
            {
                lastQuickStamp = quickStamp;
                return (CaptureDeltaStatus.Unchanged, null);
            }
            if (snap == null || snap.Bindings.Count == 0)
            {
                lastQuickStamp = 0;
                lastPayloadHash = 0;
                return (CaptureDeltaStatus.None, null);
            }
            lastQuickStamp = quickStamp;
            lastPayloadHash = _lastPayloadHash;
            return (CaptureDeltaStatus.Captured, snap);
        }
        finally
        {
            _skipPayloadHash = null;
        }
    }

    private static bool TryComputeQuickStateStamp(out ulong stamp)
    {
        stamp = 0;
        var rm = RunManager.Instance;
        var run = rm?.DebugOnlyGetState();
        if (rm == null || run == null || run.Players.Count == 0)
        {
            return false;
        }

        var player = LocalContext.GetMe(run) ?? run.Players[0];
        int seat = run.GetPlayerSlotIndex(player);
        if (seat < 0 || seat >= run.Players.Count)
        {
            return false;
        }

        ulong h = 14695981039346656037UL;
        Mix(ref h, (ulong)RuntimeHelpers.GetHashCode(run));
        Mix(ref h, (ulong)_resetFlags);
        Mix(ref h, (ulong)seat);
        Mix(ref h, (ulong)run.CurrentActIndex);
        Mix(ref h, (ulong)run.TotalFloor);
        Mix(ref h, (ulong)RuntimeHelpers.GetHashCode(run.CurrentRoom));

        var screen = ActiveScreenContext.Instance?.GetCurrentScreen();
        var overlayTop = NOverlayStack.Instance?.Peek();
        Mix(ref h, (ulong)RuntimeHelpers.GetHashCode(screen));
        Mix(ref h, (ulong)RuntimeHelpers.GetHashCode(overlayTop));
        Mix(ref h, rm.ActionQueueSet?.IsEmpty == false ? 1UL : 0UL);

        for (int s = 0; s < run.Players.Count; s++)
        {
            var p = run.Players[s];
            Mix(ref h, (ulong)p.Creature.CurrentHp);
            Mix(ref h, (ulong)p.Creature.MaxHp);
            Mix(ref h, (ulong)p.Creature.Block);
            Mix(ref h, (ulong)p.Gold);
            Mix(ref h, (ulong)p.Deck.Cards.Count);
            Mix(ref h, (ulong)p.Relics.Count);
            Mix(ref h, (ulong)p.PotionSlots.Count);
            for (int pi = 0; pi < p.PotionSlots.Count; pi++)
            {
                var pot = p.PotionSlots[pi];
                Mix(ref h, pot == null ? 0UL : (ulong)RuntimeHelpers.GetHashCode(pot));
            }
        }

        var cm = CombatManager.Instance;
        bool inCombat = cm != null && cm.IsInProgress && run.CurrentRoom is CombatRoom;
        Mix(ref h, inCombat ? 1UL : 0UL);
        if (inCombat && cm != null)
        {
            var cs = cm.DebugOnlyGetState();
            if (cs != null)
            {
                Mix(ref h, (ulong)cs.RoundNumber);
                Mix(ref h, (ulong)cs.CurrentSide);
                for (int s = 0; s < run.Players.Count; s++)
                {
                    var p = run.Players[s];
                    var pcs = p.PlayerCombatState;
                    Mix(ref h, cm.IsPlayerReadyToEndTurn(p) ? 1UL : 0UL);
                    if (pcs != null)
                    {
                        Mix(ref h, (ulong)pcs.Energy);
                        Mix(ref h, (ulong)pcs.Stars);
                        Mix(ref h, (ulong)pcs.Hand.Cards.Count);
                        Mix(ref h, (ulong)pcs.DrawPile.Cards.Count);
                        Mix(ref h, (ulong)pcs.DiscardPile.Cards.Count);
                        Mix(ref h, (ulong)pcs.ExhaustPile.Cards.Count);
                        Mix(ref h, (ulong)pcs.OrbQueue.Orbs.Count);
                        for (int ci = 0; ci < pcs.Hand.Cards.Count; ci++)
                        {
                            var c = pcs.Hand.Cards[ci];
                            Mix(ref h, (ulong)RuntimeHelpers.GetHashCode(c));
                            Mix(ref h, (ulong)c.CurrentUpgradeLevel);
                            Mix(ref h, (ulong)c.EnergyCost.GetWithModifiers(MegaCrit.Sts2.Core.Entities.Cards.CostModifiers.All));
                        }
                    }
                    var pPowers = p.Creature.Powers;
                    Mix(ref h, (ulong)pPowers.Count);
                    for (int pw = 0; pw < pPowers.Count; pw++)
                    {
                        Mix(ref h, (ulong)pPowers[pw].Amount);
                    }
                }
                for (int e = 0; e < cs.Enemies.Count; e++)
                {
                    var enemy = cs.Enemies[e];
                    Mix(ref h, (ulong)enemy.CurrentHp);
                    Mix(ref h, (ulong)enemy.Block);
                    Mix(ref h, enemy.IsAlive ? 1UL : 0UL);
                    var ePowers = enemy.Powers;
                    Mix(ref h, (ulong)ePowers.Count);
                    for (int pw = 0; pw < ePowers.Count; pw++)
                    {
                        Mix(ref h, (ulong)ePowers[pw].Amount);
                    }
                }
            }

            var hand = NCombatRoom.Instance?.Ui?.Hand;
            if (hand != null && GodotObject.IsInstanceValid(hand))
            {
                Mix(ref h, hand.IsInCardSelection ? 1UL : 0UL);
                Mix(ref h, (ulong)hand.CurrentMode);
                if (hand.IsInCardSelection)
                {
                    var selectedRaw = GetPrivateField<System.Collections.ICollection>(hand, "_selectedCards");
                    Mix(ref h, (ulong)(selectedRaw?.Count ?? 0));
                }
            }
        }
        else
        {
            var mapInst = NMapScreen.Instance;
            if (mapInst != null && GodotObject.IsInstanceValid(mapInst))
            {
                Mix(ref h, mapInst.IsOpen ? 1UL : 0UL);
                Mix(ref h, mapInst.IsTravelEnabled ? 1UL : 0UL);
                Mix(ref h, mapInst.IsTraveling ? 1UL : 0UL);
            }
            var mapSync = rm.MapSelectionSynchronizer;
            if (mapSync != null && run.Players.Count > 1)
            {
                for (int s = 0; s < run.Players.Count; s++)
                {
                    var v = mapSync.GetVote(run.Players[s]);
                    Mix(ref h, v.HasValue ? ((ulong)(uint)v.Value.coord.row << 16) | (uint)v.Value.coord.col : 0xFFFF_FFFFUL);
                }
            }

            if (run.CurrentRoom is RestSiteRoom)
            {
                var restSync = rm.RestSiteSynchronizer;
                Mix(ref h, (ulong)(restSync?.GetChosenOptionIndex(player.NetId) ?? -1));
                Mix(ref h, (ulong)(restSync?.GetLocalOptions()?.Count ?? 0));
            }
            else if (run.CurrentRoom is EventRoom)
            {
                var ev = rm.EventSynchronizer?.GetLocalEvent();
                Mix(ref h, (ulong)RuntimeHelpers.GetHashCode(ev));
                Mix(ref h, ev?.IsFinished == true ? 1UL : 0UL);
                Mix(ref h, (ulong)(ev?.CurrentOptions?.Count ?? 0));
                string? descKey = ev?.Description?.LocEntryKey;
                Mix(ref h, descKey == null ? 0UL : (ulong)StringComparer.Ordinal.GetHashCode(descKey));
            }
            else if (run.CurrentRoom is TreasureRoom)
            {
                var trSync = rm.TreasureRoomRelicSynchronizer;
                Mix(ref h, (ulong)(trSync?.CurrentRelics?.Count ?? 0));
                if (trSync != null)
                {
                    for (int s = 0; s < run.Players.Count; s++)
                    {
                        var v = trSync.GetPlayerVote(run.Players[s]);
                        Mix(ref h, v.voteReceived ? (ulong)((v.index ?? -1) + 2) : 0UL);
                    }
                }
            }
        }

        if (overlayTop is NRewardsScreen rewScreen && rewScreen._rewardsSet?.Rewards != null)
        {
            var rws = rewScreen._rewardsSet.Rewards;
            Mix(ref h, (ulong)rws.Count);
            for (int i = 0; i < rws.Count; i++)
            {
                Mix(ref h, rws[i].SuccessfullySelected ? 1UL : 0UL);
            }
            var proceedBtn = rewScreen._proceedButton;
            Mix(ref h, proceedBtn != null && GodotObject.IsInstanceValid(proceedBtn) && proceedBtn.IsEnabled ? 1UL : 0UL);
        }
        else if (overlayTop is NCardRewardSelectionScreen crScreen)
        {
            var opts = crScreen._options;
            int oc = opts?.Count ?? 0;
            Mix(ref h, (ulong)oc);
            for (int i = 0; i < oc; i++)
            {
                var card = opts![i]?.Card;
                if (card != null)
                {
                    Mix(ref h, (ulong)System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(card));
                }
            }
            var extraOpts = crScreen._extraOptions;
            int ec = extraOpts?.Count ?? 0;
            Mix(ref h, (ulong)ec);
            for (int i = 0; i < ec; i++)
            {
                Mix(ref h, (ulong)(extraOpts![i]?.OptionId?.GetHashCode(StringComparison.Ordinal) ?? 0));
            }
        }
        else if (overlayTop is NChooseACardSelectionScreen chScreen)
        {
            Mix(ref h, (ulong)(chScreen._cards?.Count ?? 0));
        }
        else if (overlayTop is NCardGridSelectionScreen gridScreen && GodotObject.IsInstanceValid(gridScreen))
        {
            Mix(ref h, (ulong)(gridScreen._cards?.Count ?? 0));
            var selCol = GetPrivateField<IReadOnlyCollection<CardModel>>(gridScreen, "_selectedCards");
            Mix(ref h, (ulong)(selCol?.Count ?? 0));
            if (selCol != null)
            {
                ulong selXor = 0;
                ulong selSum = 0;
                foreach (var sc in selCol)
                {
                    ulong hc = sc != null ? (ulong)System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(sc) : 0UL;
                    selXor ^= hc;
                    selSum += hc;
                }
                Mix(ref h, selXor);
                Mix(ref h, selSum);
            }
            var cBtn = FindGridConfirmButton(gridScreen, out bool isPrev);
            Mix(ref h, cBtn != null && GodotObject.IsInstanceValid(cBtn) ? (isPrev ? 2UL : 1UL) : 0UL);
        }
        else if (((overlayTop as NMerchantInventory) ?? (screen as NMerchantInventory)) is { } merchInv
            && GodotObject.IsInstanceValid(merchInv)
            && merchInv.Inventory != null)
        {
            Mix(ref h, merchInv.IsOpen ? 1UL : 0UL);
            int stocked = 0;
            foreach (var entry in merchInv.Inventory.AllEntries)
            {
                if (entry.IsStocked) stocked++;
            }
            Mix(ref h, (ulong)stocked);
        }
        else if (screen is NMerchantRoom merchRoom
            && GodotObject.IsInstanceValid(merchRoom)
            && merchRoom.Inventory != null
            && GodotObject.IsInstanceValid(merchRoom.Inventory))
        {
            Mix(ref h, merchRoom.Inventory.IsOpen ? 1UL : 0UL);
        }

        stamp = h == 0 ? 1UL : h;
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Mix(ref ulong h, ulong value)
    {
        h ^= value;
        h *= 1099511628211UL;
    }

    public static LiveFrameSnapshot? CaptureFrame(int? seatOverride = null)
    {
        var rm = RunManager.Instance;
        var run = rm?.DebugOnlyGetState();
        if (rm == null || run == null || run.Players.Count == 0)
        {
            return null;
        }

        Player? player;
        int seat;
        if (seatOverride.HasValue)
        {
            seat = seatOverride.Value;
            if (seat < 0 || seat >= run.Players.Count)
            {
                return null;
            }
            player = run.Players[seat];
        }
        else
        {
            player = LocalContext.GetMe(run) ?? run.Players[0];
            seat = run.GetPlayerSlotIndex(player);
            if (seat < 0 || seat >= run.Players.Count)
            {
                return null;
            }
        }

        var encoder = EnsureEncoder();
        var ctx = EnsureRunContext(run);
        var cm = CombatManager.Instance;
        var inCombat = cm != null && cm.IsInProgress && run.CurrentRoom is CombatRoom;

        var screen = ActiveScreenContext.Instance?.GetCurrentScreen();
        var overlayTop = NOverlayStack.Instance?.Peek();
        if (overlayTop != null)
        {
            var mapBehindOverlay = screen as NMapScreen;
            var mapBlockingRewards = overlayTop is MegaCrit.Sts2.Core.Nodes.Screens.NRewardsScreen
                && mapBehindOverlay != null
                && GodotObject.IsInstanceValid(mapBehindOverlay)
                && mapBehindOverlay.IsOpen
                && mapBehindOverlay.IsTravelEnabled
                && !mapBehindOverlay.IsTraveling;
            if (!mapBlockingRewards)
            {
                SyncRunContextState(ctx, run, seat, mapOpen: false, inCombat: inCombat);
                var overlaySnap = CaptureOverlay(encoder, ctx, overlayTop, run, player, seat, inCombat);
                if (overlaySnap != null)
                {
                    return overlaySnap;
                }
                if (_lastEncodeSkipped)
                {
                    return null;
                }
                if (mapBehindOverlay == null
                    || !GodotObject.IsInstanceValid(mapBehindOverlay)
                    || !mapBehindOverlay.IsOpen
                    || !mapBehindOverlay.IsTravelEnabled
                    || mapBehindOverlay.IsTraveling)
                {
                    return null;
                }
            }
        }

        if (inCombat && cm != null)
        {
            SyncRunContextState(ctx, run, seat, mapOpen: false, inCombat: true);
            var hand = NCombatRoom.Instance?.Ui?.Hand;
            if (hand != null
                && GodotObject.IsInstanceValid(hand)
                && hand.IsInCardSelection
                && hand.CurrentMode is NPlayerHand.Mode.SimpleSelect or NPlayerHand.Mode.UpgradeSelect)
            {
                return CaptureCombatHandSelect(encoder, ctx, hand, player, seat);
            }
            return CaptureCombat(encoder, ctx, cm, rm, run, player, seat);
        }

        if (run.CurrentRoom is RestSiteRoom)
        {
            var restSync = rm.RestSiteSynchronizer;
            if (restSync != null && !restSync.GetChosenOptionIndex(player.NetId).HasValue)
            {
                var restRoomBeforeMap = screen as NRestSiteRoom ?? NRestSiteRoom.Instance;
                if (restRoomBeforeMap != null && GodotObject.IsInstanceValid(restRoomBeforeMap))
                {
                    SyncRunContextState(ctx, run, seat, mapOpen: false, inCombat: false);
                    var restSnap = CaptureRestSite(encoder, ctx, run, restRoomBeforeMap, player, seat);
                    if (restSnap != null)
                    {
                        return restSnap;
                    }
                    if (_lastEncodeSkipped)
                    {
                        return null;
                    }
                }
                var remainingOpts = restSync.GetLocalOptions();
                if (remainingOpts != null && remainingOpts.Count > 0)
                {
                    return null;
                }
            }
        }

        var mapScreen = screen as NMapScreen;
        if (mapScreen == null)
        {
            var mapInstance = NMapScreen.Instance;
            if (mapInstance != null && GodotObject.IsInstanceValid(mapInstance) && mapInstance.IsOpen)
            {
                mapScreen = mapInstance;
            }
        }
        if (mapScreen != null && mapScreen.IsTravelEnabled && !mapScreen.IsTraveling)
        {
            if (run.Players.Count > 1 && rm.MapSelectionSynchronizer?.GetVote(player) != null)
            {
                return null;
            }
            SyncRunContextState(ctx, run, seat, mapOpen: true, inCombat: false);
            return CaptureMap(encoder, ctx, run, mapScreen, player, seat);
        }

        if (screen is NRestSiteRoom restRoom)
        {
            SyncRunContextState(ctx, run, seat, mapOpen: false, inCombat: false);
            return CaptureRestSite(encoder, ctx, run, restRoom, player, seat);
        }

        if (screen is NEventRoom eventRoom)
        {
            SyncRunContextState(ctx, run, seat, mapOpen: false, inCombat: false);
            return CaptureEvent(encoder, ctx, run, eventRoom, player, seat);
        }

        if (screen is NMerchantInventory merchantInventory)
        {
            SyncRunContextState(ctx, run, seat, mapOpen: false, inCombat: false);
            return CaptureMerchantInventory(encoder, ctx, run, merchantInventory, player, seat);
        }

        if (screen is NMerchantRoom merchantRoom)
        {
            SyncRunContextState(ctx, run, seat, mapOpen: false, inCombat: false);
            return CaptureMerchantRoom(encoder, ctx, run, merchantRoom, player, seat);
        }

        if (screen is NTreasureRoom treasureRoom)
        {
            SyncRunContextState(ctx, run, seat, mapOpen: false, inCombat: false);
            return CaptureTreasureRoom(encoder, ctx, run, treasureRoom, player, seat);
        }

        return null;
    }

    private static LiveFrameSnapshot? CaptureCombat(
        ObsEncoder encoder,
        RunContext ctx,
        CombatManager cm,
        RunState run,
        Player player,
        int seat,
        bool resolveUiNodes = true)
    {
        var rm = RunManager.Instance;
        if (rm == null)
        {
            return null;
        }
        return CaptureCombat(encoder, ctx, cm, rm, run, player, seat, resolveUiNodes);
    }

    private static LiveFrameSnapshot? CaptureCombat(
        ObsEncoder encoder,
        RunContext ctx,
        CombatManager cm,
        RunManager rm,
        RunState run,
        Player player,
        int seat,
        bool resolveUiNodes = true)
    {
        var combatContext = new CombatContext();
        var decision = new Decision(DecisionKind.Combat, source: null, actingSeat: seat, context: combatContext)
        {
            Episode = ctx,
        };

        var localPlayer = LocalContext.GetMe(run) ?? run.Players[0];
        var ready = CombatHandler.Enumerate(cm, rm, run.Players, localPlayer, combatContext, decision, out _);
        if (ready != NotReady.Ready || combatContext.State == null)
        {
            return null;
        }

        decision.Actions.RemoveAll(a => a.Seat != seat || a.Verb == Verb.UndoEndTurn);
        if (decision.Actions.Count == 0)
        {
            return null;
        }

        decision.ActingSeat = seat;
        decision.SealForTest(allowAbandon: false);

        var bindings = BuildCombatBindings(combatContext, run, player, seat, decision.Actions, resolveUiNodes);
        if (bindings == null || bindings.Count != decision.Actions.Count || bindings.Count == 0)
        {
            return null;
        }

        return EncodeAndValidate(encoder, decision, bindings, player, seat);
    }

    internal static HashSet<MapPoint> GetTravelableMapPoints(RunState run)
    {
        var result = new HashSet<MapPoint>();
        var map = run.Map;
        if (map == null || !Hook.ShouldProceedToNextMapPoint(run))
        {
            return result;
        }

        IReadOnlyList<MapCoord> visited = run.VisitedMapCoords;
        if (visited.Count == 0)
        {
            if (map.StartingMapPoint != null)
            {
                result.Add(map.StartingMapPoint);
            }
            return result;
        }

        MapCoord last = visited[visited.Count - 1];
        if (map.SecondBossMapPoint != null && last == map.BossMapPoint.coord)
        {
            result.Add(map.SecondBossMapPoint);
            return result;
        }

        if (last.row == map.GetRowCount() - 1)
        {
            if (map.BossMapPoint != null)
            {
                result.Add(map.BossMapPoint);
            }
            return result;
        }

        MapPoint? point = map.GetPoint(last);
        if (point == null)
        {
            if (map.StartingMapPoint != null)
            {
                result.Add(map.StartingMapPoint);
            }
            return result;
        }

        foreach (MapPoint next in MapTravel.GetTravelablePointsFrom(run, point))
        {
            if (next != null)
            {
                result.Add(next);
            }
        }
        return result;
    }

    private static LiveFrameSnapshot? CaptureMap(
        ObsEncoder encoder,
        RunContext ctx,
        RunState run,
        NMapScreen mapScreen,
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

        var nodes = new List<NMapPoint>(8);
        var seenPoints = new HashSet<MapPoint>();
        var stack = new Stack<Node>();
        stack.Push(mapScreen);
        while (stack.Count > 0)
        {
            var cur = stack.Pop();
            if (cur is NMapPoint node
                && GodotObject.IsInstanceValid(node)
                && node.IsEnabled
                && node.IsTravelable
                && node.Point != null
                && allowedPoints.Contains(node.Point))
            {
                if (seenPoints.Add(node.Point))
                {
                    nodes.Add(node);
                }
            }
            var count = cur.GetChildCount();
            for (var c = 0; c < count; c++)
            {
                var child = cur.GetChild(c);
                if (child != null)
                {
                    stack.Push(child);
                }
            }
        }

        nodes.Sort(static (a, b) =>
        {
            var r = a.Point!.coord.row.CompareTo(b.Point!.coord.row);
            return r != 0 ? r : a.Point.coord.col.CompareTo(b.Point.coord.col);
        });
        if (nodes.Count == 0)
        {
            return null;
        }

        var nodeByPoint = new Dictionary<MapPoint, NMapPoint>(nodes.Count);
        var mapCtx = new MapContext { Map = map };
        for (var i = 0; i < nodes.Count; i++)
        {
            var pt = nodes[i].Point!;
            mapCtx.Travelable.Add(pt);
            nodeByPoint[pt] = nodes[i];
        }

        if (run.Players.Count > 1)
        {
            var sync = RunManager.Instance?.MapSelectionSynchronizer;
            for (var s = 0; s < run.Players.Count; s++)
            {
                var coord = sync?.GetVote(run.Players[s])?.coord;
                mapCtx.SeatVotes.Add(coord.HasValue ? map.GetPoint(coord.Value) : null);
            }
        }

        var decision = new Decision(DecisionKind.Map, source: null, actingSeat: seat, context: mapCtx)
        {
            Episode = ctx,
        };
        for (var i = 0; i < nodes.Count; i++)
        {
            decision.Add(Verb.Travel, seat, GameRef.OfMapPoint(nodes[i].Point!));
        }

        decision.SealForTest(allowAbandon: false);
        var ordered = new List<LiveActionBinding>(decision.Actions.Count);
        for (var i = 0; i < decision.Actions.Count; i++)
        {
            var mp = decision.Actions[i].Source.MapPoint;
            if (!nodeByPoint.TryGetValue(mp, out var node))
            {
                return null;
            }
            var uiIdx = nodes.IndexOf(node);
            ordered.Add(new LiveActionBinding
            {
                Index = i,
                Kind = SpireActionKind.ChooseMapNode,
                Seat = seat,
                Label = $"{mp.PointType} ({mp.coord.row},{mp.coord.col})",
                OptionIndex = uiIdx,
                MapPoint = mp,
                UiNode = node,
            });
        }

        return EncodeAndValidate(encoder, decision, ordered, player, seat);
    }

    private static List<LiveActionBinding>? BuildCombatBindings(
        CombatContext info,
        RunState run,
        Player player,
        int seat,
        IReadOnlyList<LegalAction> actions,
        bool resolveUiNodes = true)
    {
        var cs = info.State;
        if (cs == null)
        {
            return null;
        }

        NCombatRoom? combatRoom = null;
        NEndTurnButton? endTurnBtn = null;
        IReadOnlyList<NHandCardHolder>? handHolders = null;
        NPotionHolder[]? potionHolders = null;

        if (resolveUiNodes)
        {
            combatRoom = NCombatRoom.Instance;
            if (combatRoom != null && !GodotObject.IsInstanceValid(combatRoom))
            {
                combatRoom = null;
            }
            endTurnBtn = combatRoom?.Ui?.EndTurnButton;
            if (endTurnBtn != null && !GodotObject.IsInstanceValid(endTurnBtn))
            {
                endTurnBtn = null;
            }
            handHolders = combatRoom?.Ui?.Hand?.ActiveHolders;
        }

        NPotionHolder[] GetPotionHolders()
        {
            if (potionHolders != null)
            {
                return potionHolders;
            }
            var potionContainer = NRun.Instance?.GlobalUi?.TopBar?.PotionContainer;
            potionHolders = potionContainer != null && GodotObject.IsInstanceValid(potionContainer)
                ? FindDescendants<NPotionHolder>(potionContainer)
                    .Where(GodotObject.IsInstanceValid)
                    .OrderBy(h => h.GlobalPosition.X)
                    .ToArray()
                : Array.Empty<NPotionHolder>();
            return potionHolders;
        }

        var list = new List<LiveActionBinding>(actions.Count);
        for (var i = 0; i < actions.Count; i++)
        {
            var a = actions[i];
            switch (a.Verb)
            {
                case Verb.EndTurn:
                    list.Add(new LiveActionBinding
                    {
                        Index = i,
                        Kind = SpireActionKind.EndTurn,
                        Seat = seat,
                        Label = "End Turn",
                        UiNode = endTurnBtn,
                    });
                    break;

                case Verb.PlayCard:
                {
                    var cardIdx = a.Source.Index;
                    var card = a.Source.Object as CardModel;
                    var cardName = card?.Id.Entry ?? $"Card {cardIdx}";
                    Creature? target = null;
                    string label;
                    if (!a.Target.IsNone && a.Target.Object is Creature tgt)
                    {
                        if (!CanResolveTarget(cs, run, tgt))
                        {
                            return null;
                        }
                        target = tgt;
                        var tgtName = tgt.Monster?.Id.Entry ?? tgt.Player?.Character?.Id.Entry ?? "target";
                        label = $"Play {cardName} -> {tgtName}";
                    }
                    else
                    {
                        label = $"Play {cardName}";
                    }
                    Node? cardNode = null;
                    if (resolveUiNodes && card != null && handHolders != null)
                    {
                        foreach (var holder in handHolders)
                        {
                            if (GodotObject.IsInstanceValid(holder) && ReferenceEquals(holder.CardModel, card))
                            {
                                cardNode = holder;
                                break;
                            }
                        }
                    }
                    Node? targetNode = resolveUiNodes && target != null ? combatRoom?.GetCreatureNode(target) : null;
                    if (targetNode != null && !GodotObject.IsInstanceValid(targetNode))
                    {
                        targetNode = null;
                    }
                    list.Add(new LiveActionBinding
                    {
                        Index = i,
                        Kind = SpireActionKind.PlayCard,
                        Seat = seat,
                        Label = label,
                        OptionIndex = cardIdx,
                        Card = card,
                        Target = target,
                        UiNode = cardNode,
                        TargetUiNode = targetNode,
                    });
                    break;
                }

                case Verb.UsePotion:
                {
                    var slotIdx = a.Source.Index;
                    var potion = slotIdx >= 0 && slotIdx < player.PotionSlots.Count
                        ? player.PotionSlots[slotIdx]
                        : null;
                    var potionName = potion?.Id.Entry ?? $"Potion {slotIdx}";
                    Creature? target = null;
                    if (!a.Target.IsNone && a.Target.Object is Creature tgt)
                    {
                        if (!CanResolveTarget(cs, run, tgt))
                        {
                            return null;
                        }
                        target = tgt;
                    }
                    Node? potionNode = null;
                    if (resolveUiNodes && slotIdx >= 0)
                    {
                        var holders = GetPotionHolders();
                        if (slotIdx < holders.Length)
                        {
                            potionNode = holders[slotIdx];
                        }
                    }
                    Node? targetNode = resolveUiNodes && target != null ? combatRoom?.GetCreatureNode(target) : null;
                    if (targetNode != null && !GodotObject.IsInstanceValid(targetNode))
                    {
                        targetNode = null;
                    }
                    list.Add(new LiveActionBinding
                    {
                        Index = i,
                        Kind = SpireActionKind.UsePotion,
                        Seat = seat,
                        Label = target != null
                            ? $"Use {potionName} -> {target.Monster?.Id.Entry ?? target.Player?.Character?.Id.Entry ?? "target"}"
                            : $"Use {potionName}",
                        OptionIndex = slotIdx,
                        Potion = potion,
                        Target = target,
                        UiNode = potionNode,
                        TargetUiNode = targetNode,
                    });
                    break;
                }

                case Verb.DiscardPotion:
                {
                    var slotIdx = a.Source.Index;
                    var potion = slotIdx >= 0 && slotIdx < player.PotionSlots.Count
                        ? player.PotionSlots[slotIdx]
                        : null;
                    Node? potionNode = null;
                    if (resolveUiNodes && slotIdx >= 0)
                    {
                        var holders = GetPotionHolders();
                        if (slotIdx < holders.Length)
                        {
                            potionNode = holders[slotIdx];
                        }
                    }
                    list.Add(new LiveActionBinding
                    {
                        Index = i,
                        Kind = SpireActionKind.DiscardPotion,
                        Seat = seat,
                        Label = $"Discard {potion?.Id.Entry ?? $"Potion {slotIdx}"}",
                        OptionIndex = slotIdx,
                        Potion = potion,
                        UiNode = potionNode,
                    });
                    break;
                }

                default:
                    return null;
            }
        }
        return list;
    }

    private static bool CanResolveTarget(CombatState cs, RunState run, Creature target)
    {
        for (var i = 0; i < cs.Enemies.Count; i++)
        {
            if (ReferenceEquals(cs.Enemies[i], target))
            {
                return true;
            }
        }
        return target.Player != null && run.GetPlayerSlotIndex(target.Player) >= 0;
    }

    private static ObsEncoder EnsureEncoder()
    {
        if (_encoder != null)
        {
            return _encoder;
        }
        lock (InitGate)
        {
            if (_encoder != null)
            {
                return _encoder;
            }
            if (string.IsNullOrWhiteSpace(_vocabDir))
            {
                throw new InvalidOperationException("LiveFrameCapture vocab directory not configured.");
            }
            var vocabPath = Path.Combine(_vocabDir, "vocab.json");
            var catalogPath = Path.Combine(_vocabDir, "catalog.json");
            var vocab = VocabSet.FromJson(CanonicalJson.ParseFile(vocabPath));
            var catalog = CanonicalJson.ParseFile(catalogPath);
            var catalogHash = CanonicalJson.Hash(catalog);
            var encoder = new ObsEncoder(vocab, new Templates())
            {
                CatalogHash = catalogHash,
                Options = EncoderOptions.FromResetFlags(_resetFlags, viewMode: 0, viewSeat: -1),
            };
            _encoder = encoder;
            return encoder;
        }
    }

    private static RunContext EnsureRunContext(RunState run)
    {
        if (ReferenceEquals(_cachedRun, run) && _cachedCtx != null)
        {
            return _cachedCtx;
        }

        var chars = new string[run.Players.Count];
        for (var i = 0; i < run.Players.Count; i++)
        {
            chars[i] = run.Players[i].Character?.Id.Entry ?? "IRONCLAD";
        }

        var session = (HostSession)RuntimeHelpers.GetUninitializedObject(typeof(HostSession));
        SetField(session, "<Registry>k__BackingField", new DriverRegistry());

        var driverType = typeof(HostSession).Assembly.GetType("SpireHost.Driver.RunDriver", throwOnError: true)!;
        var driver = RuntimeHelpers.GetUninitializedObject(driverType);
        SetField(driver, "_c", new EpisodeCounters());

        const int maxSeats = 4;
        var ctx = (RunContext)RuntimeHelpers.GetUninitializedObject(typeof(RunContext));
        SetField(ctx, "_driver", driver);
        SetField(ctx, "_roomData", new ConditionalWeakTable<AbstractRoom, Dictionary<Type, object>>());
        SetField(ctx, "_seatMapOpen", new bool[maxSeats]);
        SetField(ctx, "_seatActReady", new bool[maxSeats]);
        SetField(ctx, "_seatFlags", new int[maxSeats]);
        SetField(ctx, "<Session>k__BackingField", session);
        SetField(ctx, "<Run>k__BackingField", run);
        SetField(ctx, "<Spec>k__BackingField", new EpisodeSpec
        {
            Characters = chars,
            Ascension = run.AscensionLevel,
        });
        SetField(ctx, "<Options>k__BackingField", new EpisodeOptions());
        SetField(ctx, "<DrawKnowledge>k__BackingField", new DrawPileKnowledge());

        _cachedRun = run;
        _cachedCtx = ctx;
        _episodeSeq++;
        _stepSeq = 0;
        return ctx;
    }

    private static void SyncRunContextState(RunContext ctx, RunState run, int localSeat, bool mapOpen, bool inCombat)
    {
        var counters = ctx.Counters;
        var history = run.MapPointHistory;
        int actCount = history?.Count ?? 0;
        int lastActLen = actCount > 0 && history![actCount - 1] != null ? history[actCount - 1].Count : 0;
        int lastRoomsLen = lastActLen > 0 && history![actCount - 1][lastActLen - 1]?.Rooms != null
            ? history[actCount - 1][lastActLen - 1].Rooms.Count
            : 0;

        if (!ReferenceEquals(_cachedHistoryRun, run)
            || _cachedHistoryActs != actCount
            || _cachedHistoryLastActLen != lastActLen
            || _cachedHistoryLastRoomsLen != lastRoomsLen
            || _cachedHistoryInCombat != inCombat)
        {
            int combatsWon = 0;
            int elitesWon = 0;
            int bossesWon = 0;
            int lastType = -1;
            int lastFloor = -1;
            int prevType = -1;
            int prevFloor = -1;

            if (history != null)
            {
                int floor = 0;
                for (int a = 0; a < history.Count; a++)
                {
                    var act = history[a];
                    if (act == null) continue;
                    for (int e = 0; e < act.Count; e++)
                    {
                        floor++;
                        var rooms = act[e]?.Rooms;
                        if (rooms == null) continue;
                        for (int r = 0; r < rooms.Count; r++)
                        {
                            var rt = rooms[r].RoomType;
                            if (rt == RoomType.Monster || rt == RoomType.Elite || rt == RoomType.Boss)
                            {
                                prevType = lastType;
                                prevFloor = lastFloor;
                                lastType = (int)rt;
                                lastFloor = floor;
                                combatsWon++;
                                if (rt == RoomType.Elite) elitesWon++;
                                else if (rt == RoomType.Boss) bossesWon++;
                            }
                        }
                    }
                }

                if (inCombat && combatsWon > 0)
                {
                    combatsWon--;
                    if (lastType == (int)RoomType.Elite) elitesWon--;
                    else if (lastType == (int)RoomType.Boss) bossesWon--;
                    lastType = prevType;
                    lastFloor = prevFloor;
                }
            }

            _cachedHistoryRun = run;
            _cachedHistoryActs = actCount;
            _cachedHistoryLastActLen = lastActLen;
            _cachedHistoryLastRoomsLen = lastRoomsLen;
            _cachedHistoryInCombat = inCombat;
            _cachedCombatsWon = combatsWon;
            _cachedElitesWon = elitesWon;
            _cachedBossesWon = bossesWon;
            _cachedLastWonRoomType = combatsWon > 0 ? lastType : -1;
            _cachedLastWonTotalFloor = combatsWon > 0 ? lastFloor : -1;
        }

        counters.CombatsWon = _cachedCombatsWon;
        counters.ElitesWon = _cachedElitesWon;
        counters.BossesWon = _cachedBossesWon;
        counters.LastWonRoomType = _cachedLastWonRoomType;
        counters.LastWonTotalFloor = _cachedLastWonTotalFloor;

        if (run.Players.Count > 1)
        {
            _seatMapOpenField ??= typeof(RunContext).GetField("_seatMapOpen", BindingFlags.Instance | BindingFlags.NonPublic);
            _seatFlagsField ??= typeof(RunContext).GetField("_seatFlags", BindingFlags.Instance | BindingFlags.NonPublic);
            var seatMapOpen = _seatMapOpenField?.GetValue(ctx) as bool[];
            var seatFlags = _seatFlagsField?.GetValue(ctx) as int[];
            var sync = RunManager.Instance?.MapSelectionSynchronizer;
            var count = Math.Min(run.Players.Count, seatFlags?.Length ?? 0);
            for (var s = 0; s < count; s++)
            {
                var hasVote = sync?.GetVote(run.Players[s]) != null;
                if (seatMapOpen != null && s < seatMapOpen.Length)
                {
                    seatMapOpen[s] = (s == localSeat && mapOpen) || hasVote;
                }
                if (seatFlags != null)
                {
                    const int votedMapBit = (int)SeatStatus.VotedMap;
                    seatFlags[s] = hasVote ? (seatFlags[s] | votedMapBit) : (seatFlags[s] & ~votedMapBit);
                }
            }
        }
    }

    private static void SetField(object target, string name, object value)
    {
        var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)
            ?? throw new MissingFieldException(target.GetType().FullName, name);
        field.SetValue(target, value);
    }
}

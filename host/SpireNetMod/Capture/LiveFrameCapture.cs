using System;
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

internal static partial class LiveFrameCapture
{
    public const int TrainingResetFlags = 15131;
    private const string LogPrefix = "[SpireNetMod.Capture]";

    private static readonly object InitGate = new();
    private static string _vocabDir = "";
    private static ObsEncoder? _encoder;
    private static RunState? _cachedRun;
    private static RunContext? _cachedCtx;
    private static FieldInfo? _seatMapOpenField;
    private static FieldInfo? _seatFlagsField;
    private static int _episodeSeq = 1;
    private static int _stepSeq;
    private static (RunState Run, int Act, int Floor)? _lastOpenedShop;

    public static void Configure(string vocabDir)
    {
        lock (InitGate)
        {
            _vocabDir = vocabDir;
            _encoder = null;
        }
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
        RunManager rm,
        RunState run,
        Player player,
        int seat)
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

        var bindings = BuildCombatBindings(combatContext, run, player, seat, decision.Actions);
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
        IReadOnlyList<LegalAction> actions)
    {
        var cs = info.State;
        if (cs == null)
        {
            return null;
        }

        var combatRoom = NCombatRoom.Instance;
        if (combatRoom != null && !GodotObject.IsInstanceValid(combatRoom))
        {
            combatRoom = null;
        }
        var endTurnBtn = combatRoom?.Ui?.EndTurnButton;
        if (endTurnBtn != null && !GodotObject.IsInstanceValid(endTurnBtn))
        {
            endTurnBtn = null;
        }
        var handHolders = combatRoom?.Ui?.Hand?.ActiveHolders;
        var potionContainer = NRun.Instance?.GlobalUi?.TopBar?.PotionContainer;
        NPotionHolder[] potionHolders = potionContainer != null && GodotObject.IsInstanceValid(potionContainer)
            ? FindDescendants<NPotionHolder>(potionContainer)
                .Where(GodotObject.IsInstanceValid)
                .OrderBy(h => h.GlobalPosition.X)
                .ToArray()
            : Array.Empty<NPotionHolder>();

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
                    if (card != null && handHolders != null)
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
                    Node? targetNode = target != null ? combatRoom?.GetCreatureNode(target) : null;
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
                    Node? potionNode = slotIdx >= 0 && slotIdx < potionHolders.Length ? potionHolders[slotIdx] : null;
                    Node? targetNode = target != null ? combatRoom?.GetCreatureNode(target) : null;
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
                    Node? potionNode = slotIdx >= 0 && slotIdx < potionHolders.Length ? potionHolders[slotIdx] : null;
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
                Options = EncoderOptions.FromResetFlags(TrainingResetFlags, viewMode: 0, viewSeat: -1),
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
        counters.CombatsWon = 0;
        counters.ElitesWon = 0;
        counters.BossesWon = 0;
        counters.LastWonRoomType = -1;
        counters.LastWonTotalFloor = -1;

        var history = run.MapPointHistory;
        if (history != null)
        {
            var won = new List<(RoomType Type, int Floor)>();
            var floor = 0;
            foreach (var act in history)
            {
                if (act == null) continue;
                foreach (var entry in act)
                {
                    floor++;
                    if (entry?.Rooms == null) continue;
                    foreach (var r in entry.Rooms)
                    {
                        if (r.RoomType == RoomType.Monster || r.RoomType == RoomType.Elite || r.RoomType == RoomType.Boss)
                        {
                            won.Add((r.RoomType, floor));
                        }
                    }
                }
            }
            if (inCombat && won.Count > 0)
            {
                won.RemoveAt(won.Count - 1);
            }
            if (won.Count > 0)
            {
                foreach (var (type, _) in won)
                {
                    counters.CombatsWon++;
                    if (type == RoomType.Elite) counters.ElitesWon++;
                    else if (type == RoomType.Boss) counters.BossesWon++;
                }
                var last = won[^1];
                counters.LastWonRoomType = (int)last.Type;
                counters.LastWonTotalFloor = last.Floor;
            }
        }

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

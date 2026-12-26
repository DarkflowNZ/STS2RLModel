using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireHost.Driver.Combat;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Vocab;

namespace SpireHost.LiveAdapter;

/// <summary>
/// Structural match for <c>STS2AIAgent.Agent.SpireFrameCapture.ReflectedFrameProvider</c>:
/// exposes <c>FrameBytes</c>, <c>ActionOptions</c>, and <c>Character</c>.
/// </summary>
public sealed class LiveFrameEnvelope
{
    public byte[] FrameBytes { get; init; } = Array.Empty<byte>();
    public IReadOnlyList<LiveActionOption> ActionOptions { get; init; } = Array.Empty<LiveActionOption>();
    public string? Character { get; init; }
}

/// <summary>
/// Structural match for <c>STS2AIAgent.Agent.JevOption</c>.
/// </summary>
public sealed class LiveActionOption
{
    public required string Id { get; init; }
    public required string Description { get; init; }
    public required string Action { get; init; }
    public int? CardIndex { get; init; }
    public int? TargetIndex { get; init; }
    public int? OptionIndex { get; init; }
    public int? X { get; init; }
    public int? Y { get; init; }
    public string? Tool { get; init; }
}

/// <summary>
/// Live game-thread bridge wrapping the real <see cref="ObsEncoder"/> (<c>obs-schema-v1</c>) and
/// <see cref="CombatHandler.Enumerate"/> with zero Harmony patches and zero duplication of the
/// 16.5k-line encoder. Loaded dynamically by <c>STS2AIAgent.Agent.SpireFrameCapture</c>.
/// </summary>
/// <remarks>
/// Unsupported screens, active overlays, or unmappable actions always return <c>null</c> so
/// <c>STS2AIAgent</c> fails closed straight to the LLM fallback rather than risking a wrong index.
/// </remarks>
public static class LiveFrameAdapter
{
    /// <summary>Exact training reset flags from <c>coop_multichar_v1.json</c>.</summary>
    public const int TrainingResetFlags = 15131;

    private static readonly object InitGate = new();
    private static bool _resolverInstalled;
    private static ObsEncoder? _encoder;
    private static RunState? _cachedRun;
    private static RunContext? _cachedCtx;
    private static FieldInfo? _seatMapOpenField;
    private static FieldInfo? _seatFlagsField;
    private static int _episodeSeq = 1;
    private static int _stepSeq;
    private static string? _lastDiag;
    private static long _lastDiagTick;

    private static void LogDiag(string message, bool force = false)
    {
        var now = System.Environment.TickCount64;
        if (!force && message == _lastDiag && now - _lastDiagTick < 5000)
        {
            return;
        }
        _lastDiag = message;
        _lastDiagTick = now;
        try
        {
            var dir = Path.Combine(
                System.Environment.GetFolderPath(System.Environment.SpecialFolder.ApplicationData),
                "STS2AIAgent");
            Directory.CreateDirectory(dir);
            var path = Path.Combine(dir, "spirenet_adapter.log");
            File.AppendAllText(path, $"{DateTimeOffset.UtcNow:HH:mm:ss.fff} {message}{System.Environment.NewLine}");
        }
        catch
        {
        }
    }

    /// <summary>
    /// Diagnostic entry point for verifying the adapter DLL and vocab/catalog files load cleanly
    /// outside a running game (returns vocab hash, catalog hash, and vocab directory).
    /// </summary>
    public static (int VocabHash, int CatalogHash, string VocabDir) ProbeVocab()
    {
        EnsureResolver();
        var (vocab, catalogHash, dir) = LoadVocabAndCatalog();
        return (vocab.Hash, catalogHash, dir);
    }

    /// <summary>
    /// Entry point invoked by <c>STS2AIAgent.Agent.SpireFrameCapture</c> on the Godot game thread.
    /// Returns <c>null</c> when the current screen is unsupported or not ready so the caller falls
    /// back cleanly to the LLM.
    /// </summary>
    public static LiveFrameEnvelope? CaptureFrame()
    {
        EnsureResolver();
        try
        {
            return CaptureFrameCore();
        }
        catch (Exception ex)
        {
            LogDiag($"EXCEPTION {ex.GetType().FullName}: {ex.Message}\n{ex.StackTrace}", force: true);
            throw;
        }
    }

    private static LiveFrameEnvelope? CaptureFrameCore()
    {
        var rm = RunManager.Instance;
        var run = rm?.DebugOnlyGetState();
        if (rm == null || run == null || run.Players.Count == 0)
        {
            var sts2Asm = typeof(RunManager).Assembly;
            var allSts2 = AppDomain.CurrentDomain.GetAssemblies()
                .Where(a => string.Equals(a.GetName().Name, "sts2", StringComparison.OrdinalIgnoreCase))
                .Select(a => $"{AssemblyLoadContext.GetLoadContext(a)?.Name ?? "?"}:{a.GetHashCode()}")
                .ToArray();
            var adapterAlc = AssemblyLoadContext.GetLoadContext(typeof(LiveFrameAdapter).Assembly)?.Name ?? "?";
            var rmAlc = AssemblyLoadContext.GetLoadContext(sts2Asm)?.Name ?? "?";
            LogDiag($"null: rmNull={rm == null} runNull={run == null} players={run?.Players.Count ?? -1} adapterAlc={adapterAlc} rmAlc={rmAlc} rmHash={sts2Asm.GetHashCode()} sts2Count={allSts2.Length} sts2=[{string.Join(",", allSts2)}] loc={sts2Asm.Location}");
            return null;
        }

        // Resolve the local seat (in co-op, the AI companion owns its own LocalContext.NetId).
        var localPlayer = LocalContext.GetMe(run) ?? run.Players[0];
        var localSeat = run.GetPlayerSlotIndex(localPlayer);
        if (localSeat < 0 || localSeat >= run.Players.Count)
        {
            LogDiag($"null: invalid localSeat={localSeat} players={run.Players.Count}");
            return null;
        }

        // Fail closed when any blocking overlay (card selection, rewards, modal, pause, etc.) is open.
        var overlayTop = NOverlayStack.Instance?.Peek();
        if (overlayTop != null)
        {
            LogDiag($"null: overlayTop={overlayTop.GetType().FullName}");
            return null;
        }

        var encoder = EnsureEncoder();
        var ctx = EnsureRunContext(run);

        var cm = CombatManager.Instance;
        if (cm != null && cm.IsInProgress && run.CurrentRoom is CombatRoom)
        {
            SyncRunContextState(ctx, run, localSeat, mapOpen: false, inCombat: true);
            return CaptureCombat(encoder, ctx, cm, rm!, run, localPlayer, localSeat);
        }

        // Map screen when no combat is running and the map is open with travel enabled.
        var screen = ActiveScreenContext.Instance?.GetCurrentScreen();
        if (screen is NMapScreen mapScreen && mapScreen.IsTravelEnabled && !mapScreen.IsTraveling)
        {
            SyncRunContextState(ctx, run, localSeat, mapOpen: true, inCombat: false);
            return CaptureMap(encoder, ctx, run, mapScreen, localPlayer, localSeat);
        }

        LogDiag($"null: unsupported screen={screen?.GetType().Name ?? "null"} room={run.CurrentRoom?.GetType().Name ?? "null"} combat={cm?.IsInProgress}");
        return null;
    }

    private static LiveFrameEnvelope? CaptureCombat(
        ObsEncoder encoder,
        RunContext ctx,
        CombatManager cm,
        RunManager rm,
        RunState run,
        Player localPlayer,
        int localSeat)
    {
        var combatContext = new CombatContext();
        var decision = new Decision(DecisionKind.Combat, source: null, actingSeat: localSeat, context: combatContext)
        {
            Episode = ctx
        };

        var ready = CombatHandler.Enumerate(cm, rm, run.Players, localPlayer, combatContext, decision, out _);
        if (ready != NotReady.Ready || combatContext.State == null)
        {
            LogDiag($"null: CombatHandler.Enumerate={ready} stateNull={combatContext.State == null} localSeat={localSeat}");
            return null;
        }

        // In co-op, keep strictly the local AI seat's legal actions so the policy never picks a
        // teammate's card/potion/end_turn.
        var totalActions = decision.Actions.Count;
        decision.Actions.RemoveAll(a => a.Seat != localSeat);
        if (decision.Actions.Count == 0)
        {
            LogDiag($"null: 0 actions for localSeat={localSeat} (total={totalActions})");
            return null;
        }

        decision.ActingSeat = localSeat;
        decision.SealForTest(allowAbandon: false);

        var options = BuildCombatOptions(combatContext, run, localPlayer, decision.Actions);
        if (options == null || options.Count != decision.Actions.Count || options.Count == 0)
        {
            LogDiag($"null: BuildCombatOptions failed options={options?.Count ?? -1} actions={decision.Actions.Count}");
            return null;
        }

        var prevNetId = LocalContext.NetId;
        try
        {
            encoder.EncodeDecision(decision, _episodeSeq, ++_stepSeq, autoSteps: 0);
        }
        finally
        {
            LocalContext.NetId = prevNetId;
        }

        var payload = encoder.Payload.ToArray();
        LogDiag($"OK combat seat={localSeat} bytes={payload.Length} actions={options.Count}");
        return new LiveFrameEnvelope
        {
            FrameBytes = payload,
            ActionOptions = options,
            Character = localPlayer.Character?.Id.Entry
        };
    }

    private static LiveFrameEnvelope? CaptureMap(
        ObsEncoder encoder,
        RunContext ctx,
        RunState run,
        NMapScreen mapScreen,
        Player localPlayer,
        int localSeat)
    {
        var map = run.Map;
        if (map == null)
        {
            return null;
        }

        // Match STS2AIAgent's GameStateService.Map.cs canonical (row, col) order identically.
        var travelable = new List<MapPoint>(8);
        var stack = new Stack<Node>();
        stack.Push(mapScreen);
        while (stack.Count > 0)
        {
            var cur = stack.Pop();
            if (cur is NMapPoint node && GodotObject.IsInstanceValid(node) && node.IsEnabled && node.Point != null)
            {
                if (!travelable.Contains(node.Point))
                {
                    travelable.Add(node.Point);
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
        travelable.Sort(static (a, b) =>
        {
            var r = a.coord.row.CompareTo(b.coord.row);
            return r != 0 ? r : a.coord.col.CompareTo(b.coord.col);
        });
        if (travelable.Count == 0)
        {
            return null;
        }

        var mapCtx = new MapContext { Map = map };
        mapCtx.Travelable.AddRange(travelable);
        if (run.Players.Count > 1)
        {
            var sync = RunManager.Instance?.MapSelectionSynchronizer;
            for (var s = 0; s < run.Players.Count; s++)
            {
                var coord = sync?.GetVote(run.Players[s])?.coord;
                mapCtx.SeatVotes.Add(coord.HasValue ? map.GetPoint(coord.Value) : null);
            }
        }

        var decision = new Decision(DecisionKind.Map, source: null, actingSeat: localSeat, context: mapCtx)
        {
            Episode = ctx
        };
        var options = new List<LiveActionOption>(travelable.Count);
        for (var i = 0; i < travelable.Count; i++)
        {
            var pt = travelable[i];
            decision.Add(Verb.Travel, localSeat, GameRef.OfMapPoint(pt));
            options.Add(new LiveActionOption
            {
                Id = $"choose_map_node:{i}",
                Description = $"Travel to ({pt.coord.row},{pt.coord.col}) {pt.PointType}",
                Action = "choose_map_node",
                OptionIndex = i
            });
        }

        decision.SealForTest(allowAbandon: false);
        // After canonical sorting by (row*64+col), rebuild option indices in the exact sealed order.
        var reordered = new List<LiveActionOption>(decision.Actions.Count);
        for (var i = 0; i < decision.Actions.Count; i++)
        {
            var mp = decision.Actions[i].Source.MapPoint;
            var uiIndex = travelable.IndexOf(mp);
            if (uiIndex < 0)
            {
                return null;
            }
            reordered.Add(options[uiIndex]);
        }

        var prevNetId = LocalContext.NetId;
        try
        {
            encoder.EncodeDecision(decision, _episodeSeq, ++_stepSeq, autoSteps: 0);
        }
        finally
        {
            LocalContext.NetId = prevNetId;
        }

        return new LiveFrameEnvelope
        {
            FrameBytes = encoder.Payload.ToArray(),
            ActionOptions = reordered,
            Character = localPlayer.Character?.Id.Entry
        };
    }

    private static List<LiveActionOption>? BuildCombatOptions(
        CombatContext info,
        RunState run,
        Player localPlayer,
        IReadOnlyList<LegalAction> actions)
    {
        var cs = info.State;
        if (cs == null)
        {
            return null;
        }

        var enemies = cs.Enemies;
        var list = new List<LiveActionOption>(actions.Count);
        for (var i = 0; i < actions.Count; i++)
        {
            var a = actions[i];
            switch (a.Verb)
            {
                case Verb.EndTurn:
                    list.Add(new LiveActionOption
                    {
                        Id = "end_turn",
                        Description = "End Turn",
                        Action = "end_turn"
                    });
                    break;

                case Verb.PlayCard:
                {
                    var cardIdx = a.Source.Index;
                    var cardName = (a.Source.Object as CardModel)?.Id.Entry ?? $"card_{cardIdx}";
                    int? targetIdx = null;
                    string id;
                    string desc;
                    if (!a.Target.IsNone && a.Target.Object is Creature tgt)
                    {
                        targetIdx = ResolveTargetIndex(cs, run, tgt, out var isEnemy);
                        if (targetIdx == null)
                        {
                            return null;
                        }
                        id = $"play_card:{cardIdx}->{(isEnemy ? "e" : "a")}{targetIdx.Value}";
                        desc = $"Play {cardName} on {(isEnemy ? tgt.Monster?.Id.Entry ?? "enemy" : tgt.Player?.Character?.Id.Entry ?? "ally")}";
                    }
                    else
                    {
                        id = $"play_card:{cardIdx}";
                        desc = $"Play {cardName}";
                    }
                    list.Add(new LiveActionOption
                    {
                        Id = id,
                        Description = desc,
                        Action = "play_card",
                        CardIndex = cardIdx,
                        TargetIndex = targetIdx
                    });
                    break;
                }

                case Verb.UsePotion:
                {
                    var slotIdx = a.Source.Index;
                    var potionName = slotIdx >= 0 && slotIdx < localPlayer.PotionSlots.Count
                        ? localPlayer.PotionSlots[slotIdx]?.Id.Entry ?? $"potion_{slotIdx}"
                        : $"potion_{slotIdx}";
                    int? targetIdx = null;
                    string id;
                    if (!a.Target.IsNone && a.Target.Object is Creature tgt)
                    {
                        targetIdx = ResolveTargetIndex(cs, run, tgt, out var isEnemy);
                        if (targetIdx == null)
                        {
                            return null;
                        }
                        id = $"use_potion:{slotIdx}->{(isEnemy ? "e" : "a")}{targetIdx.Value}";
                    }
                    else
                    {
                        id = $"use_potion:{slotIdx}";
                    }
                    list.Add(new LiveActionOption
                    {
                        Id = id,
                        Description = $"Use {potionName}",
                        Action = "use_potion",
                        OptionIndex = slotIdx,
                        TargetIndex = targetIdx
                    });
                    break;
                }

                case Verb.DiscardPotion:
                {
                    var slotIdx = a.Source.Index;
                    list.Add(new LiveActionOption
                    {
                        Id = $"discard_potion:{slotIdx}",
                        Description = $"Discard potion slot {slotIdx}",
                        Action = "discard_potion",
                        OptionIndex = slotIdx
                    });
                    break;
                }

                default:
                    // Unsupported verb (e.g. UndoEndTurn) -> fail closed to LLM.
                    return null;
            }
        }

        _ = enemies;
        return list;
    }

    private static int? ResolveTargetIndex(CombatState cs, RunState run, Creature target, out bool isEnemy)
    {
        for (var i = 0; i < cs.Enemies.Count; i++)
        {
            if (ReferenceEquals(cs.Enemies[i], target))
            {
                isEnemy = true;
                return i;
            }
        }

        if (target.Player != null)
        {
            var slot = run.GetPlayerSlotIndex(target.Player);
            if (slot >= 0)
            {
                isEnemy = false;
                return slot;
            }
        }

        isEnemy = false;
        return null;
    }

    private static void EnsureResolver()
    {
        if (_resolverInstalled)
        {
            return;
        }
        lock (InitGate)
        {
            if (_resolverInstalled)
            {
                return;
            }
            var dir = Path.GetDirectoryName(typeof(LiveFrameAdapter).Assembly.Location) ?? AppContext.BaseDirectory;
            var alc = AssemblyLoadContext.GetLoadContext(typeof(LiveFrameAdapter).Assembly) ?? AssemblyLoadContext.Default;
            alc.Resolving += (_, name) =>
            {
                var candidate = Path.Combine(dir, name.Name + ".dll");
                return File.Exists(candidate) ? alc.LoadFromAssemblyPath(candidate) : null;
            };
            _resolverInstalled = true;
        }
    }

    private static (VocabSet Vocab, int CatalogHash, string Dir) LoadVocabAndCatalog()
    {
        var adapterDir = Path.GetDirectoryName(typeof(LiveFrameAdapter).Assembly.Location) ?? AppContext.BaseDirectory;
        var vocabDir = Path.Combine(adapterDir, "vocab");
        var vocabPath = Path.Combine(vocabDir, "vocab.json");
        var catalogPath = Path.Combine(vocabDir, "catalog.json");
        if (!File.Exists(vocabPath))
        {
            throw new FileNotFoundException($"Missing vocab.json at {vocabPath}");
        }
        if (!File.Exists(catalogPath))
        {
            throw new FileNotFoundException($"Missing catalog.json at {catalogPath}");
        }

        var vocab = VocabSet.FromJson(CanonicalJson.ParseFile(vocabPath));
        var catalog = CanonicalJson.ParseFile(catalogPath);
        var catalogHash = CanonicalJson.Hash(catalog);
        return (vocab, catalogHash, vocabDir);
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
            var (vocab, catalogHash, _) = LoadVocabAndCatalog();
            var encoder = new ObsEncoder(vocab, new Templates())
            {
                CatalogHash = catalogHash,
                Options = EncoderOptions.FromResetFlags(TrainingResetFlags, viewMode: 0, viewSeat: -1)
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
            Ascension = run.AscensionLevel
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
        // Populate public win-history counters from RunState.MapPointHistory using the exact
        // algorithm from SpireHost.Driver.RunDriver.PopulateCounters (read-only).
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

        // Sync co-op per-seat public status bits (GLOBAL[52..59]) from live MapSelectionSynchronizer.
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

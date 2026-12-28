using System;
using System.Collections.Generic;
using SpireNetMod.Core.Schema;

namespace SpireNetMod.Core.Tokenizer;

public enum Ent
{
    Pad = 0,
    Global = 1,
    Decision = 2,
    Seat = 3,
    Card = 4,
    Creature = 5,
    Relic = 6,
    Potion = 7,
    Orb = 8,
    Arrow = 9,
    MapNode = 10,
    Option = 11,
    Cell = 12,
    Power = 13,
    Intent = 14,
    Ref = 15,
    Var = 16,
    EdgeOut = 17,
    EdgeIn = 18,
    Action = 19,
    Forecast = 20,
    Turn = 21,
    Foe = 22,
    Route = 23,
    Ahead = 24,
    StructRef = 25,
    PubRun = 26,
    PubCardMeta = 27,
    PubFoePassive = 28,
    PubCardRowExtra = 29,
    PubMapNodeOdds = 30,
    PubParentMenu = 31,
}

public sealed class TokenLayout
{
    public const int EntCount = 32;
    public const int HistoryRows = 5;
    public const int HistoryStats = 32;
    public const int CycleBanSlots = 6;
    public const int CardStaticLevels = 4;
    public const int AheadSlots = 30;

    public static readonly string[] AheadTypes =
    {
        "Monster", "Elite", "RestSite", "Shop", "Treasure", "Unknown",
    };

    public static readonly int[] AheadPairs =
    {
        RouteCol.RestDist,
        RouteCol.ShopDist,
        RouteCol.ElitesToRest,
        RouteCol.FightsToRest,
        RouteCol.ElitesToBoss,
        RouteCol.FightsToBoss,
        RouteCol.NRest,
        RouteCol.NShop,
        RouteCol.NElite,
        RouteCol.NUnknown,
    };

    private static readonly Dictionary<string, int> ProtocolRows = new Dictionary<string, int>(StringComparer.Ordinal)
    {
        ["p:kind"] = 16,
        ["p:kind_sub"] = 256,
        ["p:n_seats"] = 5,
        ["p:view_mode"] = 2,
        ["p:ascension"] = 16,
        ["p:act_index"] = 4,
        ["p:seat"] = 5,
        ["p:pos"] = 33,
        ["p:zone"] = 10,
        ["p:group"] = 17,
        ["p:creature_kind"] = 4,
        ["p:option_kind"] = 9,
        ["p:ref_category"] = 10,
        ["p:map_state"] = 4,
        ["p:map_col"] = 9,
        ["p:grid"] = 12,
        ["p:verb"] = 16,
        ["p:table"] = ObsSchemaV1.NTables,
        ["p:item_zone"] = 3,
        ["p:treasure_phase"] = 3,
        ["p:intent_idx"] = 9,
    };

    private static readonly (string Name, int Levels)[] StaticCategories =
    {
        ("card", CardStaticLevels),
        ("relic", 1),
        ("potion", 1),
        ("power", 1),
        ("monster", 1),
    };

    private static readonly string[] BaseIdKeys =
    {
        "p:kind", "p:kind_sub", "p:n_seats", "p:view_mode", "p:ascension", "enum:GameMode",
        "p:act_index", "act", "enum:RoomType", "encounter", "event", "enum:RoomType#lastwon",
        "enum:CombatSide", "enum:PlayerTurnPhase", "prompt_key", "event_page", "confirm_key",
        "enum:CrystalSphereToolType", "p:seat", "p:treasure_phase",
        "character",
        "p:zone", "p:pos", "card", "enum:CardCostColor", "enum:CardCostColor#star",
        "enchantment", "enum:EnchantmentStatus", "affliction", "enum:PileType", "p:group",
        "p:creature_kind", "enum:HpDisplay", "slot_name",
        "p:item_zone", "relic", "enum:RelicStatus",
        "potion",
        "orb",
        "enum:ArrowStatus",
        "p:map_col", "enum:MapPointType", "p:map_state", "enum:RoomType#resolved",
        "p:option_kind",
        "p:grid", "p:grid#y", "enum:CrystalSphereItemType",
        "power", "enum:PowerStackType", "enum:PowerType",
        "enum:IntentType", "p:intent_idx",
        "p:ref_category",
        "var_name", "p:table",
        "p:verb",
    };

    public Dictionary<string, (int Offset, int Rows)> Regions { get; } = new Dictionary<string, (int, int)>(StringComparer.Ordinal);
    public Dictionary<string, (int Offset, int IdRows, int Levels)> Static { get; } = new Dictionary<string, (int, int, int)>(StringComparer.Ordinal);
    public int[] OptKeyOff { get; }
    public int[] OptKeyRows { get; }
    public int[] RefOff { get; }
    public int[] RefRows { get; }
    public int[] CreatureOff { get; }
    public int[] CreatureRows { get; }
    public int[][] SlotCols { get; } = new int[EntCount][];
    public Dictionary<string, int>[] DerivedSlot { get; } = new Dictionary<string, int>[EntCount];
    public int Width { get; }
    public int HistoryWidth => HistoryRows * (1 + Width) + HistoryStats;
    public int NLearned { get; }
    public int NRows { get; }
    public int VocabHash { get; }

    public TokenLayout(VocabCatalog vocab, TokenizerConfig cfg)
    {
        VocabHash = vocab.Hash;

        List<string> regionKeys = new List<string>();
        HashSet<string> seen = new HashSet<string>(StringComparer.Ordinal);
        void AddKey(string k)
        {
            if (seen.Add(k))
            {
                regionKeys.Add(k);
            }
        }

        foreach (string k in BaseIdKeys)
        {
            AddKey(k);
        }
        foreach (string k in ObsSchemaV1.CreatureModelVocab.Values)
        {
            AddKey(k);
        }
        foreach (string k in ObsSchemaV1.OptionKeyVocab.Values)
        {
            AddKey(k);
        }
        foreach (string k in ObsSchemaV1.RefCategoryVocab.Values)
        {
            AddKey(k);
        }
        if (cfg.SecondBossTable)
        {
            AddKey("encounter#second");
        }

        int n = 1;
        foreach (string key in regionKeys)
        {
            int hashIdx = key.IndexOf('#');
            string stem = hashIdx >= 0 ? key.Substring(0, hashIdx) : key;
            int rows = stem.StartsWith("p:", StringComparison.Ordinal)
                ? ProtocolRows[stem]
                : vocab.EmbeddingRows(stem);
            Regions[key] = (n, rows);
            n += rows;
        }
        NLearned = n;

        foreach ((string cat, int levels) in StaticCategories)
        {
            int rows = vocab.EmbeddingRows(cat);
            Static[cat] = (n, rows, levels);
            n += rows * levels;
        }
        NRows = n;

        (OptKeyOff, OptKeyRows) = BuildPoly(ObsSchemaV1.OptionKeyVocab, 9);
        (RefOff, RefRows) = BuildPoly(ObsSchemaV1.RefCategoryVocab, 10);
        (CreatureOff, CreatureRows) = BuildPoly(ObsSchemaV1.CreatureModelVocab, 4);

        for (int i = 0; i < EntCount; i++)
        {
            SlotCols[i] = Array.Empty<int>();
            DerivedSlot[i] = new Dictionary<string, int>(StringComparer.Ordinal);
        }

        SetSpec(Ent.Global,
            new[]
            {
                G.Kind, G.NSeats, G.ViewMode, G.Ascension, G.GameMode, G.ActIndex, G.ActId,
                G.RoomType, G.BossEncounter, G.SecondBossEncounter, G.AncientEvent, G.LastWonRoomType,
                G.ActFloor, G.TotalFloor, G.MapRows, G.CurRow, G.CurCol, G.InCombat, G.CombatRound,
                G.PlayersAlive, G.CombatsWon, G.ElitesWon, G.BossesWon, G.LastWonTotalFloor,
            },
            new[] { "kind_sub" });

        SetSpec(Ent.Decision,
            new[]
            {
                G.Kind, G.CombatSide, G.PlayerPhase, G.PromptKey, G.EventId, G.EventPageKey,
                G.ConfirmKey, G.CrystalTool, G.ActingSeat, G.TreasurePhase,
                G.SelMin, G.SelMax, G.SelCount, G.SelFlags, G.EventFlags, G.RestFlags,
                G.RewardFlags, G.ShopFlags, G.CardRewardFlags, G.BundleFlags, G.CrystalDivinations,
            },
            new[] { "prompt_source" });

        SetSpec(Ent.Seat,
            new[]
            {
                SeatCol.Seat, SeatCol.CharacterId, SeatCol.PrivateVisible, SeatCol.Alive,
                SeatCol.Hp, SeatCol.MaxHp, SeatCol.Block, SeatCol.Gold, SeatCol.PotionSlots,
                SeatCol.Energy, SeatCol.MaxEnergy, SeatCol.Stars, SeatCol.OrbCapacity,
                SeatCol.HandCount, SeatCol.DrawCount, SeatCol.DiscardCount, SeatCol.ExhaustCount,
                SeatCol.DeckCount, SeatCol.ReadyToEndTurn, SeatCol.TurnNumber, SeatCol.ArrowSlots,
                SeatCol.ArrowsAvailable, SeatCol.MelodyBits, SeatCol.CardsPlayedTurn,
                SeatCol.AttacksPlayedTurn, SeatCol.SkillsPlayedTurn, SeatCol.PowersPlayedTurn,
                SeatCol.CardsDrawnTurn, SeatCol.EnergySpentTurn, SeatCol.StarsGainedTurn,
                SeatCol.HpLossEventsCombat,
            },
            new[] { "acts" });

        SetSpec(Ent.Card,
            new[]
            {
                CardCol.Zone, CardCol.Seat, CardCol.Pos, CardCol.CardId, CardCol.EnergyCostColor,
                CardCol.StarCostColor, CardCol.EnchantId, CardCol.EnchantStatus, CardCol.AfflictionId,
                CardCol.Count, CardCol.UpgradeLevel, CardCol.EnergyCost, CardCol.CostFlags,
                CardCol.StarCost, CardCol.KeywordBits, CardCol.EnchantAmount, CardCol.AfflictionAmount,
                CardCol.ReplayCount, CardCol.HandFlags, CardCol.UnplayableReason, CardCol.SelCount,
            },
            new[] { "static", "pile", "group" });

        SetSpec(Ent.Creature,
            new[]
            {
                CreatureCol.Kind, CreatureCol.Seat, CreatureCol.Pos, CreatureCol.HpDisplay,
                CreatureCol.SlotId, CreatureCol.Hp, CreatureCol.MaxHp, CreatureCol.Block,
                CreatureCol.Alive, CreatureCol.Hittable, CreatureCol.PoisonNextTurn,
                CreatureCol.PowerCnt, CreatureCol.IntentCnt,
            },
            new[] { "model", "static", "poison_lethal" });

        SetSpec(Ent.Relic,
            new[]
            {
                RelicCol.Seat, RelicCol.Zone, RelicCol.RelicId, RelicCol.Status,
                RelicCol.Pos, RelicCol.Counter, RelicCol.Flags,
            },
            new[] { "static" });

        SetSpec(Ent.Potion,
            new[] { PotionCol.Seat, PotionCol.Zone, PotionCol.Slot, PotionCol.PotionId, PotionCol.Flags },
            new[] { "static" });

        SetSpec(Ent.Orb,
            new[] { OrbCol.Seat, OrbCol.Pos, OrbCol.OrbId, OrbCol.Passive, OrbCol.Evoke },
            Array.Empty<string>());

        SetSpec(Ent.Arrow,
            new[] { ArrowCol.Seat, ArrowCol.Slot, ArrowCol.Status },
            Array.Empty<string>());

        SetSpec(Ent.MapNode,
            new[] { MapNodeCol.Col, MapNodeCol.PointType, MapNodeCol.State, MapNodeCol.ResolvedRoom, MapNodeCol.Row, MapNodeCol.Flags },
            new[] { "drow" });

        SetSpec(Ent.Option,
            new[] { OptionCol.Kind, OptionCol.Seat, OptionCol.Pos, OptionCol.Group, OptionCol.Flags, OptionCol.Price, OptionCol.Amount, OptionCol.RefTable },
            cfg.CoopFeatures ? new[] { "key", "vote_count" } : new[] { "key" });

        SetSpec(Ent.Cell,
            new[] { CellCol.X, CellCol.Y, CellCol.ItemType, CellCol.ItemIdx, CellCol.Hidden, CellCol.ItemGood },
            Array.Empty<string>());

        SetSpec(Ent.Power,
            new[] { PowerCol.PowerId, PowerCol.StackType, PowerCol.TypeNow, PowerCol.Amount, PowerCol.VisibleMask, PowerCol.Order, PowerCol.ApplierRow },
            new[] { "static", "applier_kind" });

        SetSpec(Ent.Intent,
            new[] { IntentCol.IntentType, IntentCol.Idx, IntentCol.Hits, IntentCol.CardCount, IntentCol.DmgSeat0, IntentCol.DmgSeat1, IntentCol.DmgSeat2, IntentCol.DmgSeat3, IntentCol.Flags },
            Array.Empty<string>());

        SetSpec(Ent.Ref,
            new[] { RefCol.Category, RefCol.EntTable },
            new[] { "vocab" });

        SetSpec(Ent.Var,
            new[] { VarCol.VarId, VarCol.OwnerTable, VarCol.Shown, VarCol.Enchanted, VarCol.Base, VarCol.Flags, VarCol.TargetRow },
            Array.Empty<string>());

        SetSpec(Ent.Action,
            new[] { ActionCol.Verb, ActionCol.Seat, ActionCol.Aux, ActionCol.SrcRow, ActionCol.TgtRow },
            Array.Empty<string>());

        if (cfg.Forecast)
        {
            List<int> fcCols = new List<int>
            {
                ForecastCol.IntentType, ForecastCol.Idx, ForecastCol.Hits, ForecastCol.CardCount,
                ForecastCol.DmgSeat0, ForecastCol.DmgSeat1, ForecastCol.DmgSeat2, ForecastCol.DmgSeat3,
                ForecastCol.Flags, ForecastCol.Ahead, ForecastCol.Class, ForecastCol.Prob, ForecastCol.NCand,
            };
            if (cfg.StructuredObs)
            {
                fcCols.Add(ForecastCol.Cand);
                fcCols.Add(ForecastCol.MoveOrd);
                fcCols.Add(ForecastCol.ShownOrd);
            }
            SetSpec(Ent.Forecast, fcCols.ToArray(), Array.Empty<string>());
        }

        if (cfg.Calc)
        {
            SetSpec(Ent.Turn,
                new[]
                {
                    TurnCol.HpLossNow, TurnCol.HpLossMin, TurnCol.Incoming, TurnCol.Block,
                    TurnCol.BlockReachable, TurnCol.EndBlock, TurnCol.EndDmg, TurnCol.EndLoss,
                    TurnCol.Hp, TurnCol.Flags,
                },
                Array.Empty<string>());

            SetSpec(Ent.Foe,
                new[] { FoeCol.ToKill, FoeCol.DmgReachable, FoeCol.IncomingFrom, FoeCol.Flags },
                Array.Empty<string>());

            SetSpec(Ent.Route,
                new[]
                {
                    RouteCol.RowsToBoss, RouteCol.RestDist, RouteCol.ShopDist, RouteCol.ElitesToRest,
                    RouteCol.FightsToRest, RouteCol.ElitesToBoss, RouteCol.FightsToBoss,
                    RouteCol.NRest, RouteCol.NShop, RouteCol.NElite, RouteCol.NUnknown,
                },
                Array.Empty<string>());
        }

        if (cfg.RouteSummary)
        {
            int[] aheadCols = new int[AheadSlots];
            for (int i = 0; i < AheadSlots; i++)
            {
                aheadCols[i] = i;
            }
            SetSpec(Ent.Ahead, aheadCols, Array.Empty<string>());
        }

        if (cfg.StructuredObs)
        {
            SetSpec(Ent.StructRef,
                new[] { StructRefCol.Role, StructRefCol.VocabId, StructRefCol.UpgradeLevel, StructRefCol.EnchantId, StructRefCol.Count },
                Array.Empty<string>());
        }

        if (cfg.PublicInputsV2)
        {
            int[] prCols = new int[ObsSchemaV1.PubRunNCols];
            for (int i = 0; i < ObsSchemaV1.PubRunNCols; i++)
            {
                prCols[i] = i;
            }
            SetSpec(Ent.PubRun, prCols, Array.Empty<string>());

            SetSpec(Ent.PubCardMeta,
                new[]
                {
                    PubCardMetaCol.Role, PubCardMetaCol.CardId, PubCardMetaCol.UpgradeLevel,
                    PubCardMetaCol.EnchantId, PubCardMetaCol.EnchantAmount, PubCardMetaCol.EnergyCost,
                    PubCardMetaCol.BaseDamage, PubCardMetaCol.BaseBlock, PubCardMetaCol.ReplayCount,
                    PubCardMetaCol.Flags, PubCardMetaCol.Count,
                },
                Array.Empty<string>());

            SetSpec(Ent.PubFoePassive,
                new[] { PubFoePassiveCol.EndTurnPassiveDmg, PubFoePassiveCol.NextTurnStartDmg, PubFoePassiveCol.StuckArrows, PubFoePassiveCol.Flags },
                Array.Empty<string>());

            SetSpec(Ent.PubCardRowExtra,
                new[]
                {
                    PubCardRowExtraCol.ReturnsNextTurnCount, PubCardRowExtraCol.MadScienceCardType,
                    PubCardRowExtraCol.MadScienceRider, PubCardRowExtraCol.VariantCount, PubCardRowExtraCol.Flags,
                },
                Array.Empty<string>());

            SetSpec(Ent.PubMapNodeOdds,
                new[]
                {
                    PubMapNodeOddsCol.ProbMonster, PubMapNodeOddsCol.ProbElite, PubMapNodeOddsCol.ProbTreasure,
                    PubMapNodeOddsCol.ProbShop, PubMapNodeOddsCol.ProbEvent, PubMapNodeOddsCol.Flags,
                },
                Array.Empty<string>());

            int[] ppmCols = new int[ObsSchemaV1.PubParentMenuNCols];
            for (int i = 0; i < ObsSchemaV1.PubParentMenuNCols; i++)
            {
                ppmCols[i] = i;
            }
            SetSpec(Ent.PubParentMenu, ppmCols, Array.Empty<string>());
        }

        int width = 1;
        for (int i = 0; i < EntCount; i++)
        {
            int w = SlotCols[i].Length + DerivedSlot[i].Count;
            if (w > width)
            {
                width = w;
            }
        }
        Width = width;
    }

    private void SetSpec(Ent e, int[] cols, string[] derived)
    {
        SlotCols[(int)e] = cols;
        Dictionary<string, int> d = new Dictionary<string, int>(derived.Length, StringComparer.Ordinal);
        for (int i = 0; i < derived.Length; i++)
        {
            d[derived[i]] = cols.Length + i;
        }
        DerivedSlot[(int)e] = d;
    }

    private (int[] Off, int[] Rows) BuildPoly(IReadOnlyDictionary<int, string> map, int n)
    {
        int[] off = new int[n];
        int[] rows = new int[n];
        foreach (KeyValuePair<int, string> kv in map)
        {
            (int o, int r) = Regions[kv.Value];
            off[kv.Key] = o;
            rows[kv.Key] = r;
        }
        return (off, rows);
    }

    public int Derived(Ent e, string name) => DerivedSlot[(int)e][name];

    public int SlotOf(Ent e, int col)
    {
        int[] cols = SlotCols[(int)e];
        for (int i = 0; i < cols.Length; i++)
        {
            if (cols[i] == col)
            {
                return i;
            }
        }
        throw new InvalidOperationException($"Column {col} not found in {e}");
    }
}

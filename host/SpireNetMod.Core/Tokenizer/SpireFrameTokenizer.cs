using System;
using System.Collections.Generic;
using System.Numerics;
using SpireNetMod.Core.Schema;

namespace SpireNetMod.Core.Tokenizer;

public sealed class SpireFrameTokenizer
{
    public VocabCatalog Vocab { get; }
    public TokenizerConfig Config { get; }
    public TokenLayout Layout { get; }
    public int Width => Layout.Width;
    public int HistoryWidth => Layout.HistoryWidth;

    private readonly int[] _aheadTypeIds;
    private readonly int _mendKey;
    private readonly int _stCard;
    private readonly int _stMonster;
    private readonly int _stRelic;
    private readonly int _stPotion;
    private readonly int _stPower;
    private readonly int _dGlobKindSub;
    private readonly int _dDecPrompt;
    private readonly int _dSeatActs;
    private readonly int _dCardStatic;
    private readonly int _dCardPile;
    private readonly int _dCardGroup;
    private readonly int _dCreModel;
    private readonly int _dCreStatic;
    private readonly int _dCreLethal;
    private readonly int _dRelicStatic;
    private readonly int _dPotionStatic;
    private readonly int _dMapDrow;
    private readonly int _dOptKey;
    private readonly int _dOptVotes;
    private readonly int _dPowStatic;
    private readonly int _dPowAppKind;
    private readonly int _dRefVocab;

    private static readonly int[] TokEnts =
    {
        (int)Ent.Seat, (int)Ent.Card, (int)Ent.Creature, (int)Ent.Relic, (int)Ent.Potion,
        (int)Ent.Orb, (int)Ent.Arrow, (int)Ent.MapNode, (int)Ent.Option, (int)Ent.Cell,
    };

    private static readonly int[] TokTabs =
    {
        (int)TableId.Seats, (int)TableId.Cards, (int)TableId.Creatures, (int)TableId.Relics, (int)TableId.Potions,
        (int)TableId.Orbs, (int)TableId.Arrows, (int)TableId.MapNodes, (int)TableId.Options, (int)TableId.Cells,
    };

    public SpireFrameTokenizer(VocabCatalog vocab, TokenizerConfig config)
    {
        Vocab = vocab;
        Config = config;
        Layout = new TokenLayout(vocab, config);

        _aheadTypeIds = new int[TokenLayout.AheadTypes.Length];
        if (config.RouteSummary)
        {
            for (int i = 0; i < TokenLayout.AheadTypes.Length; i++)
            {
                _aheadTypeIds[i] = vocab.Id("enum:MapPointType", TokenLayout.AheadTypes[i]);
            }
        }
        _mendKey = config.MendTarget ? vocab.Id("rest_option", "MEND") : -1;
        _stCard = Layout.Static["card"].Offset;
        _stMonster = Layout.Static["monster"].Offset;
        _stRelic = Layout.Static["relic"].Offset;
        _stPotion = Layout.Static["potion"].Offset;
        _stPower = Layout.Static["power"].Offset;
        _dGlobKindSub = Layout.Derived(Ent.Global, "kind_sub");
        _dDecPrompt = Layout.Derived(Ent.Decision, "prompt_source");
        _dSeatActs = Layout.Derived(Ent.Seat, "acts");
        _dCardStatic = Layout.Derived(Ent.Card, "static");
        _dCardPile = Layout.Derived(Ent.Card, "pile");
        _dCardGroup = Layout.Derived(Ent.Card, "group");
        _dCreModel = Layout.Derived(Ent.Creature, "model");
        _dCreStatic = Layout.Derived(Ent.Creature, "static");
        _dCreLethal = Layout.Derived(Ent.Creature, "poison_lethal");
        _dRelicStatic = Layout.Derived(Ent.Relic, "static");
        _dPotionStatic = Layout.Derived(Ent.Potion, "static");
        _dMapDrow = Layout.Derived(Ent.MapNode, "drow");
        _dOptKey = Layout.Derived(Ent.Option, "key");
        _dOptVotes = config.CoopFeatures ? Layout.Derived(Ent.Option, "vote_count") : -1;
        _dPowStatic = Layout.Derived(Ent.Power, "static");
        _dPowAppKind = Layout.Derived(Ent.Power, "applier_kind");
        _dRefVocab = Layout.Derived(Ent.Ref, "vocab");
    }

    public SpireSample Encode(ObsFrame frame, short[]? history = null)
    {
        if (!frame.IsObs && !frame.IsTerminal)
        {
            throw new InvalidOperationException("Only OBS / TERMINAL frames can be tokenized.");
        }

        int[] g = frame.Glob;
        ObsTable[] tabs = new ObsTable[ObsSchemaV1.NTables];
        for (int t = 0; t < ObsSchemaV1.NTables; t++)
        {
            tabs[t] = frame.Table(t);
        }

        ObsTable? fc = Config.Forecast ? frame.Forecast : null;
        ObsTable? turn = Config.Calc ? frame.Turn : null;
        ObsTable? foe = Config.Calc ? frame.Foe : null;
        ObsTable? route = Config.Calc ? frame.Route : null;
        ObsTable? sr = Config.StructuredObs ? frame.StructRef : null;
        ObsTable? pr = Config.PublicInputsV2 ? frame.PubRun : null;
        ObsTable? pcm = Config.PublicInputsV2 ? frame.PubCardMeta : null;
        ObsTable? pfoe = Config.PublicInputsV2 ? frame.PubFoePassive : null;
        ObsTable? pcrex = Config.PublicInputsV2 ? frame.PubCardRowExtra : null;
        ObsTable? pmno = Config.PublicInputsV2 ? frame.PubMapNodeOdds : null;
        ObsTable? ppm = Config.PublicInputsV2 ? frame.PubParentMenu : null;

        int[]? ahead = null;
        if (Config.RouteSummary)
        {
            if (g[G.InCombat] == 1 && tabs[(int)TableId.MapNodes].Rows == 0)
            {
                throw new InvalidOperationException("route_summary requires MAP_NODES when IN_COMBAT == 1.");
            }
            ahead = ComputeAhead(route ?? ObsTable.Empty(ObsSchemaV1.RouteNCols), tabs[(int)TableId.MapNodes]);
        }

        if (string.Equals(Config.MapTokens, "no_combat", StringComparison.Ordinal)
            && g[G.InCombat] == 1
            && g[G.Kind] != (int)Kind.Map)
        {
            CheckA1(tabs[(int)TableId.Actions], ActionCol.SrcTable, "ACTIONS");
            CheckA1(tabs[(int)TableId.Options], OptionCol.RefTable, "OPTIONS");
            CheckA1(tabs[(int)TableId.Refs], RefCol.EntTable, "REFS");
            tabs[(int)TableId.MapNodes] = ObsTable.Empty(ObsSchemaV1.NCols[(int)TableId.MapNodes]);
            tabs[(int)TableId.MapEdges] = ObsTable.Empty(ObsSchemaV1.NCols[(int)TableId.MapEdges]);
            if (route != null)
            {
                route = ObsTable.Empty(ObsSchemaV1.RouteNCols);
            }
            if (pmno != null)
            {
                pmno = ObsTable.Empty(ObsSchemaV1.PubMapNodeOddsNCols);
            }
        }

        ObsTable seats = tabs[(int)TableId.Seats];
        ObsTable cards = tabs[(int)TableId.Cards];
        ObsTable vars = tabs[(int)TableId.Vars];
        ObsTable cre = tabs[(int)TableId.Creatures];
        ObsTable pw = tabs[(int)TableId.Powers];
        ObsTable it = tabs[(int)TableId.Intents];
        ObsTable relics = tabs[(int)TableId.Relics];
        ObsTable potions = tabs[(int)TableId.Potions];
        ObsTable edges = tabs[(int)TableId.MapEdges];
        ObsTable opts = tabs[(int)TableId.Options];
        ObsTable refs = tabs[(int)TableId.Refs];
        ObsTable acts = tabs[(int)TableId.Actions];
        ObsTable nodes = tabs[(int)TableId.MapNodes];

        int[] baseRow = new int[ObsSchemaV1.NTables];
        Array.Fill(baseRow, -1);

        Span<int> cnt = stackalloc int[ObsSchemaV1.NTables];
        for (int t = 0; t < ObsSchemaV1.NTables; t++)
        {
            cnt[t] = tabs[t].Rows;
        }

        int[] varAct = vars.Rows > 0 ? MatchVars(vars, acts) : Array.Empty<int>();
        bool pooled = Config.PoolChildren;

        List<(int EntId, int Start, int Count)> segs = new List<(int, int, int)>(32);
        int cursor = 0;
        segs.Add(((int)Ent.Global, cursor, 1));
        cursor += 1;
        segs.Add(((int)Ent.Decision, cursor, 1));
        cursor += 1;

        for (int i = 0; i < TokEnts.Length; i++)
        {
            int e = TokEnts[i];
            int t = TokTabs[i];
            baseRow[t] = cursor;
            segs.Add((e, cursor, cnt[t]));
            cursor += cnt[t];
        }

        int nTokVar = 0;
        bool[]? isTokVar = null;
        if (!pooled)
        {
            AddChildSeg(baseRow, cnt, segs, ref cursor, Ent.Power, TableId.Powers);
            AddChildSeg(baseRow, cnt, segs, ref cursor, Ent.Intent, TableId.Intents);
            AddChildSeg(baseRow, cnt, segs, ref cursor, Ent.Ref, TableId.Refs);
            isTokVar = new bool[vars.Rows];
            for (int i = 0; i < vars.Rows; i++)
            {
                if (varAct[i] < 0)
                {
                    isTokVar[i] = true;
                    nTokVar++;
                }
            }
            baseRow[(int)TableId.Vars] = cursor;
            segs.Add(((int)Ent.Var, cursor, nTokVar));
            cursor += nTokVar;
        }

        int nTok = cursor;

        if (pooled)
        {
            AddChildSeg(baseRow, cnt, segs, ref cursor, Ent.Power, TableId.Powers);
            AddChildSeg(baseRow, cnt, segs, ref cursor, Ent.Intent, TableId.Intents);
            AddChildSeg(baseRow, cnt, segs, ref cursor, Ent.Ref, TableId.Refs);
        }

        int fcBase = cursor;
        int fcRows = fc?.Rows ?? 0;
        if (fcRows > 0)
        {
            segs.Add(((int)Ent.Forecast, cursor, fcRows));
            cursor += fcRows;
        }

        int turnBase = cursor;
        int turnRows = turn?.Rows ?? 0;
        if (turnRows > 0)
        {
            segs.Add(((int)Ent.Turn, cursor, turnRows));
            cursor += turnRows;
        }

        int foeBase = cursor;
        int foeRows = foe?.Rows ?? 0;
        if (foeRows > 0)
        {
            segs.Add(((int)Ent.Foe, cursor, foeRows));
            cursor += foeRows;
        }

        int routeBase = cursor;
        int routeRows = route?.Rows ?? 0;
        if (routeRows > 0)
        {
            segs.Add(((int)Ent.Route, cursor, routeRows));
            cursor += routeRows;
        }

        int aheadRow = cursor;
        if (ahead != null)
        {
            segs.Add(((int)Ent.Ahead, cursor, 1));
            cursor += 1;
        }

        int srBase = cursor;
        int srRows = sr?.Rows ?? 0;
        if (srRows > 0)
        {
            segs.Add(((int)Ent.StructRef, cursor, srRows));
            cursor += srRows;
        }

        int prBase = cursor;
        int prRows = pr?.Rows ?? 0;
        if (prRows > 0)
        {
            segs.Add(((int)Ent.PubRun, cursor, prRows));
            cursor += prRows;
        }

        int pcmBase = cursor;
        int pcmRows = pcm?.Rows ?? 0;
        if (pcmRows > 0)
        {
            segs.Add(((int)Ent.PubCardMeta, cursor, pcmRows));
            cursor += pcmRows;
        }

        int pfoeBase = cursor;
        int pfoeRows = pfoe?.Rows ?? 0;
        if (pfoeRows > 0)
        {
            segs.Add(((int)Ent.PubFoePassive, cursor, pfoeRows));
            cursor += pfoeRows;
        }

        int pcrexBase = cursor;
        int pcrexRows = pcrex?.Rows ?? 0;
        if (pcrexRows > 0)
        {
            segs.Add(((int)Ent.PubCardRowExtra, cursor, pcrexRows));
            cursor += pcrexRows;
        }

        int pmnoBase = cursor;
        int pmnoRows = pmno?.Rows ?? 0;
        if (pmnoRows > 0)
        {
            segs.Add(((int)Ent.PubMapNodeOdds, cursor, pmnoRows));
            cursor += pmnoRows;
        }

        int ppmBase = cursor;
        int ppmRows = ppm?.Rows ?? 0;
        if (ppmRows > 0)
        {
            segs.Add(((int)Ent.PubParentMenu, cursor, ppmRows));
            cursor += ppmRows;
        }

        int nKid = cursor - nTok;
        int varBase = cursor;
        int nGrpVar = pooled ? vars.Rows : (vars.Rows - nTokVar);
        segs.Add(((int)Ent.Var, cursor, nGrpVar));
        cursor += nGrpVar;

        int actBase = cursor;
        int nAct = acts.Rows;
        segs.Add(((int)Ent.Action, cursor, nAct));
        cursor += nAct;

        int total = cursor;
        int w = Layout.Width;
        sbyte[] types = new sbyte[total];
        short[] raw = new short[total * w];
        short[] rel = new short[total * 3];
        Array.Fill(rel, (short)-1);

        foreach ((int entId, int start, int count) in segs)
        {
            for (int i = 0; i < count; i++)
            {
                types[start + i] = (sbyte)entId;
            }
        }

        CopyGlobRow(raw, 0, w, g, Layout.SlotCols[(int)Ent.Global]);
        CopyGlobRow(raw, 1, w, g, Layout.SlotCols[(int)Ent.Decision]);

        for (int i = 0; i < TokEnts.Length; i++)
        {
            CopyTableRows(raw, baseRow[TokTabs[i]], w, tabs[TokTabs[i]], Layout.SlotCols[TokEnts[i]]);
        }
        CopyTableRows(raw, baseRow[(int)TableId.Powers], w, pw, Layout.SlotCols[(int)Ent.Power]);
        CopyTableRows(raw, baseRow[(int)TableId.Intents], w, it, Layout.SlotCols[(int)Ent.Intent]);
        CopyTableRows(raw, baseRow[(int)TableId.Refs], w, refs, Layout.SlotCols[(int)Ent.Ref]);
        if (fcRows > 0)
        {
            CopyTableRows(raw, fcBase, w, fc!, Layout.SlotCols[(int)Ent.Forecast]);
        }
        if (turnRows > 0)
        {
            CopyTableRows(raw, turnBase, w, turn!, Layout.SlotCols[(int)Ent.Turn]);
        }
        if (foeRows > 0)
        {
            CopyTableRows(raw, foeBase, w, foe!, Layout.SlotCols[(int)Ent.Foe]);
        }
        if (routeRows > 0)
        {
            CopyTableRows(raw, routeBase, w, route!, Layout.SlotCols[(int)Ent.Route]);
        }
        if (ahead != null)
        {
            int[] cols = Layout.SlotCols[(int)Ent.Ahead];
            for (int j = 0; j < cols.Length; j++)
            {
                raw[aheadRow * w + j] = ClampShort(ahead[cols[j]]);
            }
        }
        if (srRows > 0)
        {
            CopyTableRows(raw, srBase, w, sr!, Layout.SlotCols[(int)Ent.StructRef]);
        }
        if (prRows > 0)
        {
            CopyTableRows(raw, prBase, w, pr!, Layout.SlotCols[(int)Ent.PubRun]);
        }
        if (pcmRows > 0)
        {
            CopyTableRows(raw, pcmBase, w, pcm!, Layout.SlotCols[(int)Ent.PubCardMeta]);
        }
        if (pfoeRows > 0)
        {
            CopyTableRows(raw, pfoeBase, w, pfoe!, Layout.SlotCols[(int)Ent.PubFoePassive]);
        }
        if (pcrexRows > 0)
        {
            CopyTableRows(raw, pcrexBase, w, pcrex!, Layout.SlotCols[(int)Ent.PubCardRowExtra]);
        }
        if (pmnoRows > 0)
        {
            CopyTableRows(raw, pmnoBase, w, pmno!, Layout.SlotCols[(int)Ent.PubMapNodeOdds]);
        }
        if (ppmRows > 0)
        {
            CopyTableRows(raw, ppmBase, w, ppm!, Layout.SlotCols[(int)Ent.PubParentMenu]);
        }

        int[] varCols = Layout.SlotCols[(int)Ent.Var];
        if (pooled)
        {
            CopyTableRows(raw, varBase, w, vars, varCols);
        }
        else
        {
            int tokPos = baseRow[(int)TableId.Vars];
            int grpPos = varBase;
            for (int i = 0; i < vars.Rows; i++)
            {
                int dst = isTokVar![i] ? tokPos++ : grpPos++;
                for (int j = 0; j < varCols.Length; j++)
                {
                    raw[dst * w + j] = ClampShort(vars[i, varCols[j]]);
                }
            }
        }
        CopyTableRows(raw, actBase, w, acts, Layout.SlotCols[(int)Ent.Action]);

        raw[0 * w + _dGlobKindSub] = ClampShort(g[G.Kind] * 16 + Math.Clamp(g[G.KindSub], 0, 15));

        int pCat = g[G.PromptSourceCat];
        int pSid = g[G.PromptSourceId];
        if (pCat > 0 && pCat < Layout.RefOff.Length && Layout.RefRows[pCat] > 0 && pSid > 0)
        {
            raw[1 * w + _dDecPrompt] = ClampShort(Layout.RefOff[pCat] + pSid);
        }

        int bs = baseRow[(int)TableId.Seats];
        int bcr = baseRow[(int)TableId.Creatures];
        if (seats.Rows > 0)
        {
            Span<bool> seatActs = stackalloc bool[4];
            for (int a = 0; a < acts.Rows; a++)
            {
                int sIdx = acts[a, ActionCol.Seat];
                if ((uint)sIdx < 4u)
                {
                    seatActs[sIdx] = true;
                }
            }
            for (int i = 0; i < seats.Rows; i++)
            {
                int row = bs + i;
                int v = seatActs[i] ? 1 : 0;
                if (Config.CoopFeatures)
                {
                    int seatId = seats[i, SeatCol.Seat];
                    v |= (g[G.SeatScreen0 + seatId] << 1) | (g[G.SeatStatus0 + seatId] << 5);
                }
                raw[row * w + _dSeatActs] = ClampShort(v);
                int cr = seats[i, SeatCol.CreatureRow];
                if (cr >= 0)
                {
                    rel[row * 3 + 1] = (short)(bcr + cr);
                }
            }
        }

        if (cards.Rows > 0)
        {
            int bc = baseRow[(int)TableId.Cards];
            for (int i = 0; i < cards.Rows; i++)
            {
                int row = bc + i;
                int cardId = cards[i, CardCol.CardId];
                int up = Math.Min(cards[i, CardCol.UpgradeLevel], TokenLayout.CardStaticLevels - 1);
                int zone = cards[i, CardCol.Zone];
                int aux = cards[i, CardCol.Aux];
                raw[row * w + _dCardStatic] = ClampShort(_stCard + cardId * TokenLayout.CardStaticLevels + up);
                raw[row * w + _dCardPile] = ClampShort(zone == (int)Zone.Choice ? aux : 0);
                raw[row * w + _dCardGroup] = ClampShort(zone == (int)Zone.Offer ? aux : -1);
                int lr = cards[i, CardCol.LinkRow];
                if (lr >= 0)
                {
                    rel[row * 3 + 1] = (short)(bc + lr);
                }
            }
        }

        if (cre.Rows > 0)
        {
            for (int i = 0; i < cre.Rows; i++)
            {
                int row = bcr + i;
                int kind = cre[i, CreatureCol.Kind];
                int mid = cre[i, CreatureCol.ModelId];
                int hp = cre[i, CreatureCol.Hp];
                int poison = cre[i, CreatureCol.PoisonNextTurn];
                raw[row * w + _dCreModel] = ClampShort(ResolvePoly(Layout.CreatureOff, Layout.CreatureRows, kind, mid));
                raw[row * w + _dCreStatic] = ClampShort(kind == (int)CreatureKind.Player ? 0 : _stMonster + mid);
                raw[row * w + _dCreLethal] = (poison > 0 && poison >= hp && hp > 0) ? (short)1 : (short)0;
            }
        }

        if (relics.Rows > 0)
        {
            int b = baseRow[(int)TableId.Relics];
            for (int i = 0; i < relics.Rows; i++)
            {
                raw[(b + i) * w + _dRelicStatic] = ClampShort(_stRelic + relics[i, RelicCol.RelicId]);
            }
        }

        if (potions.Rows > 0)
        {
            int b = baseRow[(int)TableId.Potions];
            for (int i = 0; i < potions.Rows; i++)
            {
                raw[(b + i) * w + _dPotionStatic] = ClampShort(_stPotion + potions[i, PotionCol.PotionId]);
            }
        }

        if (nodes.Rows > 0)
        {
            int b = baseRow[(int)TableId.MapNodes];
            int curRow = g[G.CurRow];
            for (int i = 0; i < nodes.Rows; i++)
            {
                raw[(b + i) * w + _dMapDrow] = ClampShort(nodes[i, MapNodeCol.Row] - curRow);
            }
        }

        if (opts.Rows > 0)
        {
            int b = baseRow[(int)TableId.Options];
            for (int i = 0; i < opts.Rows; i++)
            {
                int row = b + i;
                raw[row * w + _dOptKey] = ClampShort(ResolvePoly(Layout.OptKeyOff, Layout.OptKeyRows, opts[i, OptionCol.Kind], opts[i, OptionCol.KeyId]));
                rel[row * 3 + 1] = (short)RefTarget(baseRow, opts[i, OptionCol.RefTable], opts[i, OptionCol.RefRow]);
                if (_dOptVotes >= 0)
                {
                    int flags = opts[i, OptionCol.Flags];
                    raw[row * w + _dOptVotes] = (short)BitOperations.PopCount((uint)((flags >> 7) & 15));
                }
            }
        }

        if (pw.Rows > 0)
        {
            int b = baseRow[(int)TableId.Powers];
            for (int i = 0; i < pw.Rows; i++)
            {
                int row = b + i;
                raw[row * w + _dPowStatic] = ClampShort(_stPower + pw[i, PowerCol.PowerId]);
                int app = pw[i, PowerCol.ApplierRow];
                if (app >= 0)
                {
                    int clipped = Math.Clamp(app, 0, Math.Max(0, cre.Rows - 1));
                    raw[row * w + _dPowAppKind] = ClampShort(cre.Rows > 0 ? cre[clipped, CreatureCol.Kind] : 0);
                    rel[row * 3 + 1] = (short)(bcr + app);
                }
                else
                {
                    raw[row * w + _dPowAppKind] = 0;
                }
                rel[row * 3 + 0] = (short)(bcr + pw[i, PowerCol.OwnerRow]);
            }
        }

        if (it.Rows > 0)
        {
            int b = baseRow[(int)TableId.Intents];
            for (int i = 0; i < it.Rows; i++)
            {
                rel[(b + i) * 3 + 0] = (short)(bcr + it[i, IntentCol.OwnerRow]);
            }
        }

        for (int i = 0; i < fcRows; i++)
        {
            rel[(fcBase + i) * 3 + 0] = (short)(bcr + fc![i, ForecastCol.OwnerRow]);
        }
        for (int i = 0; i < turnRows; i++)
        {
            rel[(turnBase + i) * 3 + 0] = (short)(bcr + turn![i, TurnCol.OwnerRow]);
        }
        for (int i = 0; i < foeRows; i++)
        {
            rel[(foeBase + i) * 3 + 0] = (short)(bcr + foe![i, FoeCol.OwnerRow]);
        }
        int bn = baseRow[(int)TableId.MapNodes];
        for (int i = 0; i < routeRows; i++)
        {
            rel[(routeBase + i) * 3 + 0] = (short)(bn + route![i, RouteCol.OwnerRow]);
        }
        if (ahead != null)
        {
            rel[aheadRow * 3 + 0] = 0;
        }
        for (int i = 0; i < srRows; i++)
        {
            int ot = sr![i, StructRefCol.OwnerTable];
            int orow = sr[i, StructRefCol.OwnerRow];
            if (ot >= 0 && ot < ObsSchemaV1.NTables && baseRow[ot] >= 0 && orow >= 0 && orow < cnt[ot])
            {
                rel[(srBase + i) * 3 + 0] = (short)(baseRow[ot] + orow);
            }
        }
        for (int i = 0; i < prRows; i++)
        {
            rel[(prBase + i) * 3 + 0] = 0;
        }
        for (int i = 0; i < pcmRows; i++)
        {
            int ot = pcm![i, PubCardMetaCol.OwnerTable];
            int orow = pcm[i, PubCardMetaCol.OwnerRow];
            if (ot >= 0 && ot < ObsSchemaV1.NTables && baseRow[ot] >= 0 && orow >= 0 && orow < cnt[ot])
            {
                rel[(pcmBase + i) * 3 + 0] = (short)(baseRow[ot] + orow);
            }
        }
        for (int i = 0; i < pfoeRows; i++)
        {
            int orow = pfoe![i, PubFoePassiveCol.OwnerRow];
            if (orow >= 0 && orow < cre.Rows)
            {
                rel[(pfoeBase + i) * 3 + 0] = (short)(bcr + orow);
            }
        }
        int bcard = baseRow[(int)TableId.Cards];
        for (int i = 0; i < pcrexRows; i++)
        {
            int orow = pcrex![i, PubCardRowExtraCol.OwnerCardRow];
            if (orow >= 0 && orow < cards.Rows)
            {
                rel[(pcrexBase + i) * 3 + 0] = (short)(bcard + orow);
            }
        }
        for (int i = 0; i < pmnoRows; i++)
        {
            int orow = pmno![i, PubMapNodeOddsCol.OwnerMapNodeRow];
            if (orow >= 0 && orow < nodes.Rows)
            {
                rel[(pmnoBase + i) * 3 + 0] = (short)(bn + orow);
            }
        }
        for (int i = 0; i < ppmRows; i++)
        {
            rel[(ppmBase + i) * 3 + 0] = 0;
        }

        if (refs.Rows > 0)
        {
            int b = baseRow[(int)TableId.Refs];
            for (int i = 0; i < refs.Rows; i++)
            {
                int row = b + i;
                raw[row * w + _dRefVocab] = ClampShort(ResolvePoly(Layout.RefOff, Layout.RefRows, refs[i, RefCol.Category], refs[i, RefCol.VocabId]));
                rel[row * 3 + 0] = (short)RefTarget(baseRow, refs[i, RefCol.OwnerTable], refs[i, RefCol.OwnerRow]);
                rel[row * 3 + 1] = (short)RefTarget(baseRow, refs[i, RefCol.EntTable], refs[i, RefCol.EntRow]);
            }
        }

        if (vars.Rows > 0)
        {
            int tokPos = baseRow[(int)TableId.Vars];
            int grpPos = varBase;
            for (int i = 0; i < vars.Rows; i++)
            {
                int own = RefTarget(baseRow, vars[i, VarCol.OwnerTable], vars[i, VarCol.OwnerRow]);
                int dst = varAct[i] >= 0 ? actBase + varAct[i] : own;
                if (pooled)
                {
                    int row = varBase + i;
                    rel[row * 3 + 0] = (short)dst;
                    if (Config.StructuredObs)
                    {
                        int vt = vars[i, VarCol.TargetRow];
                        if (varAct[i] < 0 && vars[i, VarCol.OwnerTable] == (int)TableId.Cards && vt >= 0 && vt < cre.Rows)
                        {
                            rel[row * 3 + 1] = (short)(bcr + vt);
                        }
                    }
                }
                else
                {
                    if (isTokVar![i])
                    {
                        rel[tokPos * 3 + 0] = (short)own;
                        tokPos++;
                    }
                    else
                    {
                        rel[grpPos * 3 + 0] = (short)dst;
                        grpPos++;
                    }
                }
            }
        }

        if (nAct > 0)
        {
            for (int i = 0; i < nAct; i++)
            {
                int row = actBase + i;
                int srcT = acts[i, ActionCol.SrcTable];
                int srcR = acts[i, ActionCol.SrcRow];
                int tgt = acts[i, ActionCol.TgtRow];
                int seat = acts[i, ActionCol.Seat];
                rel[row * 3 + 0] = (short)RefTarget(baseRow, srcT, srcR);
                rel[row * 3 + 1] = (short)(tgt >= 0 ? bcr + tgt : -1);
                rel[row * 3 + 2] = (short)(seat >= 0 && seat < seats.Rows ? bs + seat : -1);
                if (Config.MendTarget && srcT == (int)TableId.Options && srcR >= 0 && srcR < opts.Rows)
                {
                    if (opts[srcR, OptionCol.Kind] == (int)OptionKind.RestOption
                        && opts[srcR, OptionCol.KeyId] == _mendKey)
                    {
                        int targetSeat = acts[i, ActionCol.Aux];
                        rel[row * 3 + 1] = (short)(bs + targetSeat);
                    }
                }
            }
        }

        int ne = edges.Rows;
        short[] edgeArr = ne > 0 ? new short[ne * 2 * 3] : Array.Empty<short>();
        if (ne > 0)
        {
            for (int i = 0; i < ne; i++)
            {
                short u = (short)(edges[i, MapEdgeCol.FromNodeRow] + bn);
                short v = (short)(edges[i, MapEdgeCol.ToNodeRow] + bn);
                edgeArr[i * 3 + 0] = u;
                edgeArr[i * 3 + 1] = v;
                edgeArr[i * 3 + 2] = 0;
                int j = ne + i;
                edgeArr[j * 3 + 0] = v;
                edgeArr[j * 3 + 1] = u;
                edgeArr[j * 3 + 2] = 1;
            }
        }

        short[] cond = new short[6];
        cond[0] = (short)Math.Clamp(g[G.Ascension], short.MinValue, short.MaxValue);
        cond[1] = (short)Math.Clamp(g[G.NSeats], short.MinValue, short.MaxValue);
        int kSeats = Math.Min(seats.Rows, 4);
        for (int i = 0; i < kSeats; i++)
        {
            cond[2 + i] = (short)Math.Clamp(seats[i, SeatCol.CharacterId], short.MinValue, short.MaxValue);
        }

        short[] hist = history != null ? (short[])history.Clone() : new short[HistoryWidth];
        int[] counts = { nTok, nKid, nGrpVar, nAct };
        return new SpireSample(types, raw, rel, edgeArr, cond, counts, hist, w);
    }

    private static void AddChildSeg(
        int[] baseRow,
        ReadOnlySpan<int> cnt,
        List<(int EntId, int Start, int Count)> segs,
        ref int cursor,
        Ent e,
        TableId t)
    {
        baseRow[(int)t] = cursor;
        segs.Add(((int)e, cursor, cnt[(int)t]));
        cursor += cnt[(int)t];
    }

    public CollatedBatch Collate(SpireSample sample)
    {
        int nt = sample.NTok;
        int nk = sample.NKid;
        int nv = sample.NVar;
        int na = sample.NActions;
        int ne = sample.NEdges;
        int m = sample.M;
        int w = sample.Width;

        int tPad = Config.Bucket(nt);
        int aPad = TokenizerConfig.Align(na, Config.ActionAlign);
        int nkPad = TokenizerConfig.Align(nk, Config.ChildAlign);
        int nvPad = TokenizerConfig.Align(nv, Config.ChildAlign);
        int nePad = TokenizerConfig.Align(ne, Config.ChildAlign);
        int nTotal = tPad + nkPad + nvPad + aPad;

        long[] dest = new long[m];
        int idx = 0;
        for (int i = 0; i < nt; i++)
        {
            dest[idx++] = i;
        }
        int kidBase = tPad;
        for (int i = 0; i < nk; i++)
        {
            dest[idx++] = kidBase + i;
        }
        int varBase = tPad + nkPad;
        for (int i = 0; i < nv; i++)
        {
            dest[idx++] = varBase + i;
        }
        int actBase = tPad + nkPad + nvPad;
        for (int i = 0; i < na; i++)
        {
            dest[idx++] = actBase + i;
        }

        long[] types = new long[m];
        for (int i = 0; i < m; i++)
        {
            types[i] = sample.Types[i];
        }

        short[] raw = sample.Raw;

        long[] rel = new long[m * 3];
        for (int i = 0; i < rel.Length; i++)
        {
            int r = sample.Rel[i];
            rel[i] = r >= 0 ? dest[r] : nTotal;
        }

        long[] edges = new long[nePad * 3];
        for (int i = 0; i < nePad; i++)
        {
            if (i < ne)
            {
                edges[i * 3 + 0] = dest[sample.Edges[i * 3 + 0]];
                edges[i * 3 + 1] = dest[sample.Edges[i * 3 + 1]];
                edges[i * 3 + 2] = sample.Edges[i * 3 + 2];
            }
            else
            {
                edges[i * 3 + 0] = nTotal;
                edges[i * 3 + 1] = nTotal;
                edges[i * 3 + 2] = 0;
            }
        }

        long[] cond = new long[6];
        for (int i = 0; i < 6; i++)
        {
            cond[i] = sample.Cond[i];
        }

        short[] history = new short[HistoryWidth];
        Array.Copy(sample.History, history, Math.Min(sample.History.Length, HistoryWidth));

        bool[] tokMask = new bool[tPad];
        for (int i = 0; i < nt; i++)
        {
            tokMask[i] = true;
        }
        bool[] actMask = new bool[aPad];
        for (int i = 0; i < na; i++)
        {
            actMask[i] = true;
        }
        bool[] kidMask = new bool[nkPad];
        for (int i = 0; i < nk; i++)
        {
            kidMask[i] = true;
        }
        bool[] varMask = new bool[nvPad];
        for (int i = 0; i < nv; i++)
        {
            varMask[i] = true;
        }

        return new CollatedBatch(types, raw, rel, dest, edges, tokMask, actMask, kidMask, varMask, cond, history, m, w, nePad, tPad, aPad, nkPad, nvPad, HistoryWidth);
    }

    private int[] ComputeAhead(ObsTable route, ObsTable nodes)
    {
        int[] outSlots = new int[TokenLayout.AheadSlots];
        int n = route.Rows;
        outSlots[0] = n;

        int bossMin = int.MaxValue;
        int questCount = 0;
        int bossCount = 0;

        for (int i = 0; i < n; i++)
        {
            int owner = route[i, RouteCol.OwnerRow];
            int pt = nodes[owner, MapNodeCol.PointType];
            int fl = nodes[owner, MapNodeCol.Flags];
            for (int t = 0; t < _aheadTypeIds.Length; t++)
            {
                if (pt == _aheadTypeIds[t])
                {
                    outSlots[1 + t]++;
                }
            }
            if ((fl & ((int)MapNodeFlag.Boss | (int)MapNodeFlag.SecondBoss)) != 0)
            {
                bossCount++;
            }
            if ((fl & (int)MapNodeFlag.Quest) != 0)
            {
                questCount++;
            }
            int rtb = route[i, RouteCol.RowsToBoss];
            if (rtb >= 0 && rtb < bossMin)
            {
                bossMin = rtb;
            }
        }
        outSlots[7] = bossCount;
        outSlots[8] = bossMin == int.MaxValue ? -1 : bossMin;

        for (int p = 0; p < TokenLayout.AheadPairs.Length; p++)
        {
            int col = TokenLayout.AheadPairs[p];
            int minV = int.MaxValue;
            int maxV = int.MinValue;
            bool hasNeg = false;
            for (int i = 0; i < n; i++)
            {
                int v = route[i, col];
                if (v >= 0)
                {
                    if (v < minV)
                    {
                        minV = v;
                    }
                    if (v > maxV)
                    {
                        maxV = v;
                    }
                }
                else
                {
                    hasNeg = true;
                }
            }
            outSlots[9 + p * 2] = minV == int.MaxValue ? -1 : minV;
            outSlots[10 + p * 2] = (n == 0 || hasNeg) ? -1 : maxV;
        }
        outSlots[29] = questCount;
        return outSlots;
    }

    private static void CheckA1(ObsTable table, int col, string name)
    {
        for (int i = 0; i < table.Rows; i++)
        {
            if (table[i, col] == (int)TableId.MapNodes)
            {
                throw new InvalidOperationException($"A1 violation: {name} row {i} references MAP_NODES under no_combat drop.");
            }
        }
    }

    private static int[] MatchVars(ObsTable vars, ObsTable acts)
    {
        int[] outArr = new int[vars.Rows];
        Array.Fill(outArr, -1);
        if (acts.Rows == 0 || vars.Rows == 0)
        {
            return outArr;
        }

        Dictionary<long, int> firstActionByKey = new Dictionary<long, int>(acts.Rows);
        for (int a = 0; a < acts.Rows; a++)
        {
            int srcT = acts[a, ActionCol.SrcTable];
            int tgt = acts[a, ActionCol.TgtRow];
            if (srcT >= 0 && tgt >= 0)
            {
                long key = (((long)srcT * 4096L) + acts[a, ActionCol.SrcRow]) * 64L + tgt;
                firstActionByKey.TryAdd(key, a);
            }
        }
        if (firstActionByKey.Count == 0)
        {
            return outArr;
        }
        for (int v = 0; v < vars.Rows; v++)
        {
            int tgt = vars[v, VarCol.TargetRow];
            if (tgt < 0)
            {
                continue;
            }
            long key = (((long)vars[v, VarCol.OwnerTable] * 4096L) + vars[v, VarCol.OwnerRow]) * 64L + tgt;
            if (firstActionByKey.TryGetValue(key, out int actIdx))
            {
                outArr[v] = actIdx;
            }
        }
        return outArr;
    }

    private static int ResolvePoly(int[] off, int[] rows, int disc, int id)
    {
        int d = Math.Clamp(disc, 0, off.Length - 1);
        if (rows[d] > 0 && id > 0)
        {
            return off[d] + id;
        }
        return 0;
    }

    private static int RefTarget(int[] baseRow, int table, int row)
    {
        if (table < 0 || row < 0)
        {
            return -1;
        }
        int t = Math.Clamp(table, 0, baseRow.Length - 1);
        int b = baseRow[t];
        return b >= 0 ? b + row : -1;
    }

    private static short ClampShort(int v)
    {
        return v > short.MaxValue ? short.MaxValue : v < short.MinValue ? short.MinValue : (short)v;
    }

    private static void CopyGlobRow(short[] raw, int dstRow, int width, int[] glob, int[] cols)
    {
        int off = dstRow * width;
        for (int j = 0; j < cols.Length; j++)
        {
            raw[off + j] = ClampShort(glob[cols[j]]);
        }
    }

    private static void CopyTableRows(short[] raw, int dstStart, int width, ObsTable table, int[] cols)
    {
        if (table.Rows == 0 || cols.Length == 0)
        {
            return;
        }
        for (int i = 0; i < table.Rows; i++)
        {
            int off = (dstStart + i) * width;
            for (int j = 0; j < cols.Length; j++)
            {
                raw[off + j] = ClampShort(table[i, cols[j]]);
            }
        }
    }
}

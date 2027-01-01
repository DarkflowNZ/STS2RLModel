using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using SpireNetMod.Core.Schema;

namespace SpireNetMod.Core.Tokenizer;

public readonly record struct CycleStatus(
    bool Banned,
    bool AllBanned,
    int CapacityHits,
    bool RemovalRule,
    bool RewardRelicMask);

public static class ActionMaskHelper
{
    public static int[] MaskLegal(short[] slots, int nActions)
    {
        if (slots.Length > 0 && slots[0] < 0)
        {
            int only = -slots[0] - 1;
            return only >= 0 && only < nActions ? new[] { only } : Array.Empty<int>();
        }
        return FilterPositive(slots, nActions);
    }

    public static int[] FreeLegal(short[] slots, int nActions)
    {
        return FilterPositive(slots, nActions);
    }

    private static int[] FilterPositive(short[] slots, int nActions)
    {
        bool[] banned = new bool[nActions];
        int kept = nActions;
        for (int i = 0; i < slots.Length; i++)
        {
            if (slots[i] > 0)
            {
                int idx = slots[i] - 1;
                if (idx >= 0 && idx < nActions && !banned[idx])
                {
                    banned[idx] = true;
                    kept--;
                }
            }
        }
        int[] outArr = new int[Math.Max(0, kept)];
        int pos = 0;
        for (int i = 0; i < nActions; i++)
        {
            if (!banned[i])
            {
                outArr[pos++] = i;
            }
        }
        return outArr;
    }
}

public sealed class CycleBanState
{
    private static readonly HashSet<int> MenuKinds = new HashSet<int>
    {
        (int)Kind.Map,
        (int)Kind.CardSelect,
        (int)Kind.Reward,
        (int)Kind.CardReward,
        (int)Kind.Event,
        (int)Kind.Shop,
        (int)Kind.Rest,
        (int)Kind.Treasure,
        (int)Kind.Confirm,
        (int)Kind.Bundle,
    };

    private static readonly HashSet<int> CommitSubs = new HashSet<int>
    {
        (int)CardSelectSub.DeckUpgrade,
        (int)CardSelectSub.DeckEnchant,
    };

    private static readonly string[] RewardRelicBeforeCardNames =
    {
        "BOOK_OF_FIVE_RINGS", "LUCKY_FYSH", "MOLTEN_EGG", "TOXIC_EGG", "FROZEN_EGG", "FRESNEL_LENS",
    };

    private static readonly string[] RewardRelicBeforeGoldNames =
    {
        "BOWLER_HAT", "DRAGON_FRUIT",
    };

    private static readonly string[] BeneficialDeckEnchantNames =
    {
        "SHARP", "ADROIT",
    };

    private readonly VocabCatalog _vocab;
    private readonly bool _commitSelect;
    private readonly RemovalRuleTable? _removal;
    private readonly string _mode;
    private readonly bool _maskRewardRelicBeforeCard;
    private readonly bool _maskDominatedPotionDiscard;
    private readonly HashSet<int> _rewTargetRelics = new HashSet<int>();
    private readonly HashSet<int> _rewGoldRelics = new HashSet<int>();
    private readonly HashSet<int> _rewCardKeys = new HashSet<int>();
    private readonly HashSet<int> _beneficialEnchants = new HashSet<int>();
    private readonly int _rewRelicKey;
    private readonly int _rewGoldKey;
    private readonly int _ectoplasmId;
    private readonly int _architectEventId;
    private readonly int _architectDialoguePageId;

    private (int Ep, int Act, int Floor, int Row, int Col, int Room)? _room;
    private (int Ep, int Step)? _observed;
    private readonly List<(string Key, int Action)> _path = new List<(string, int)>();
    private readonly Dictionary<string, int> _positions = new Dictionary<string, int>(StringComparer.Ordinal);
    private readonly Dictionary<string, List<int>> _bans = new Dictionary<string, List<int>>(StringComparer.Ordinal);
    private readonly HashSet<string> _seenCardRewards = new HashSet<string>(StringComparer.Ordinal);
    private readonly HashSet<(string Key, int Action)> _cardRewardOpeners = new HashSet<(string, int)>();
    private string? _key;

    public int[] ActiveBans { get; private set; } = Array.Empty<int>();
    public CycleStatus Status { get; private set; }
    public int? RuleRow { get; private set; }
    public string? RuleClass { get; private set; }
    public string? LastStateKeyHex => _key;

    public CycleBanState(
        VocabCatalog vocab,
        bool commitSelect = true,
        RemovalRuleTable? removal = null,
        string mode = "free",
        bool maskRewardRelicBeforeCard = true,
        bool maskDominatedPotionDiscard = false)
    {
        _vocab = vocab;
        _commitSelect = commitSelect;
        _removal = removal;
        _mode = mode;
        _maskRewardRelicBeforeCard = maskRewardRelicBeforeCard;
        _maskDominatedPotionDiscard = maskDominatedPotionDiscard;

        foreach (string name in RewardRelicBeforeCardNames)
        {
            if (vocab.TryId("relic", name, out int id))
            {
                _rewTargetRelics.Add(id);
            }
        }
        foreach (string name in RewardRelicBeforeGoldNames)
        {
            if (vocab.TryId("relic", name, out int id))
            {
                _rewGoldRelics.Add(id);
            }
        }
        foreach (string name in BeneficialDeckEnchantNames)
        {
            if (vocab.TryId("enchantment", name, out int id))
            {
                _beneficialEnchants.Add(id);
            }
        }
        if (vocab.TryId("enum:RewardType", "Card", out int cardKey))
        {
            _rewCardKeys.Add(cardKey);
        }
        if (vocab.TryId("enum:RewardType", "SpecialCard", out int spCardKey))
        {
            _rewCardKeys.Add(spCardKey);
        }
        _rewRelicKey = vocab.TryId("enum:RewardType", "Relic", out int relicKey) ? relicKey : -1;
        _rewGoldKey = vocab.TryId("enum:RewardType", "Gold", out int goldKey) ? goldKey : -1;
        _ectoplasmId = vocab.TryId("relic", "ECTOPLASM", out int ectoId) ? ectoId : -1;
        _architectEventId = vocab.TryId("event", "THE_ARCHITECT", out int archId) ? archId : -1;
        _architectDialoguePageId = vocab.TryId("event_option_key", "THE_ARCHITECT.dialogue", out int archOpt) ? archOpt : -1;
    }

    public static byte[] ComputeStateKey(SpireSample sample)
    {
        byte[] hash = new byte[32];
        ComputeStateKeyInto(sample, hash);
        return hash;
    }

    public static string ComputeStateKeyHex(SpireSample sample)
    {
        Span<byte> hash = stackalloc byte[32];
        ComputeStateKeyInto(sample, hash);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    private static void ComputeStateKeyInto(SpireSample sample, Span<byte> destination)
    {
        using IncrementalHash sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> countsBytes = stackalloc byte[4 * 4];
        for (int i = 0; i < 4; i++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(countsBytes.Slice(i * 4, 4), (uint)sample.Counts[i]);
        }
        sha.AppendData(countsBytes);
        sha.AppendData(MemoryMarshal.AsBytes(sample.Types.AsSpan()));
        sha.AppendData(MemoryMarshal.AsBytes(sample.Raw.AsSpan()));
        sha.AppendData(MemoryMarshal.AsBytes(sample.Rel.AsSpan()));
        sha.AppendData(MemoryMarshal.AsBytes(sample.Edges.AsSpan()));
        sha.AppendData(MemoryMarshal.AsBytes(sample.Cond.AsSpan()));
        sha.GetHashAndReset(destination);
    }

    public void Clear()
    {
        _room = null;
        _observed = null;
        _path.Clear();
        _positions.Clear();
        _bans.Clear();
        _seenCardRewards.Clear();
        _cardRewardOpeners.Clear();
        _key = null;
        ActiveBans = Array.Empty<int>();
        Status = default;
        RuleRow = null;
        RuleClass = null;
    }

    public CycleStatus Observe(ObsFrame frame, SpireSample sample)
    {
        int[] g = frame.Glob;
        var room = (frame.EpisodeId, g[G.ActIndex], g[G.TotalFloor], g[G.CurRow], g[G.CurCol], g[G.RoomType]);
        if (_room != room)
        {
            Clear();
            _room = room;
        }
        _observed = (frame.EpisodeId, frame.StepId);
        ActiveBans = Array.Empty<int>();
        Status = default;
        RuleRow = null;
        RuleClass = null;

        int slotStart = sample.History.Length - TokenLayout.CycleBanSlots;
        for (int i = 0; i < TokenLayout.CycleBanSlots; i++)
        {
            sample.History[slotStart + i] = 0;
        }

        if (!MenuKinds.Contains(g[G.Kind]) || g[G.InCombat] != 0)
        {
            _path.Clear();
            _positions.Clear();
            _key = null;
            return Status;
        }

        string key = ComputeStateKeyHex(sample);
        _key = key;

        if (g[G.Kind] == (int)Kind.CardReward)
        {
            if (_path.Count > 0)
            {
                _cardRewardOpeners.Add(_path[^1]);
            }
            if (_seenCardRewards.Add(key) && _seenCardRewards.Count >= 2)
            {
                foreach ((string pk, int pact) in _cardRewardOpeners)
                {
                    if (_bans.TryGetValue(pk, out List<int>? pb))
                    {
                        pb.Remove(pact);
                    }
                }
            }
        }

        int capHits = 0;
        if (_positions.TryGetValue(key, out int prevIdx))
        {
            int loopAction = _path[prevIdx].Action;
            if (!_bans.TryGetValue(key, out List<int>? list))
            {
                list = new List<int>();
                _bans[key] = list;
            }
            if (!list.Contains(loopAction))
            {
                if (list.Count < TokenLayout.CycleBanSlots)
                {
                    list.Add(loopAction);
                }
                else
                {
                    capHits = 1;
                }
            }
            for (int i = prevIdx; i < _path.Count; i++)
            {
                _positions.Remove(_path[i].Key);
            }
            _path.RemoveRange(prevIdx, _path.Count - prevIdx);
        }

        List<int> banned = _bans.TryGetValue(key, out List<int>? bList) ? bList : new List<int>();
        if (_removal != null && RemovalRuleTable.IsRemovalPrompt(frame))
        {
            (int row, string? cls) = _removal.Choose(frame);
            if (_mode == "free")
            {
                if (!banned.Contains(row))
                {
                    List<int> merged = new List<int>();
                    foreach (int a in banned)
                    {
                        if (a != row && !merged.Contains(a) && merged.Count < TokenLayout.CycleBanSlots - 1)
                        {
                            merged.Add(a);
                        }
                    }
                    RuleRow = row;
                    RuleClass = cls;
                    ActiveBans = merged.ToArray();
                    sample.History[slotStart] = (short)(-(row + 1));
                    for (int i = 0; i < merged.Count; i++)
                    {
                        sample.History[slotStart + 1 + i] = (short)(merged[i] + 1);
                    }
                    Status = new CycleStatus(merged.Count > 0, false, capHits, true, false);
                    return Status;
                }
            }
            else
            {
                List<int> other = new List<int>();
                for (int a = 0; a < sample.NActions; a++)
                {
                    if (a != row)
                    {
                        other.Add(a);
                    }
                }
                RuleRow = row;
                RuleClass = cls;
                ActiveBans = other.ToArray();
                sample.History[slotStart] = (short)(-(row + 1));
                Status = new CycleStatus(false, false, capHits, true, false);
                return Status;
            }
        }

        List<int> core = new List<int>();
        if (_commitSelect)
        {
            AddCancelRows(frame, core);
        }
        foreach (int a in banned)
        {
            if (!core.Contains(a))
            {
                core.Add(a);
            }
        }
        if (core.Count > TokenLayout.CycleBanSlots)
        {
            core.RemoveRange(TokenLayout.CycleBanSlots, core.Count - TokenLayout.CycleBanSlots);
        }

        bool allBanned = core.Count > 0 && core.Count == sample.NActions;
        bool rewRelicMask = false;
        if (_maskRewardRelicBeforeCard && !allBanned && g[G.Kind] == (int)Kind.Reward)
        {
            List<int> rewBans = RewardRelicBeforeCardRows(frame);
            if (rewBans.Count > 0)
            {
                int avail = TokenLayout.CycleBanSlots - core.Count;
                int applied = 0;
                foreach (int a in rewBans)
                {
                    if (applied >= avail || core.Count + 1 >= sample.NActions)
                    {
                        break;
                    }
                    if (!core.Contains(a))
                    {
                        core.Add(a);
                        applied++;
                    }
                }
                rewRelicMask = applied > 0;
            }
        }

        if (_maskDominatedPotionDiscard && !allBanned)
        {
            List<int> potBans = DominatedPotionDiscardRows(frame, core);
            int potCap = Math.Min(TokenLayout.CycleBanSlots, Math.Max(0, sample.NActions - 1));
            foreach (int a in potBans)
            {
                if (core.Count >= potCap)
                {
                    break;
                }
                if (!core.Contains(a))
                {
                    core.Add(a);
                }
            }
        }

        if (core.Count > 0 && !allBanned)
        {
            ActiveBans = core.ToArray();
            for (int i = 0; i < core.Count; i++)
            {
                sample.History[slotStart + i] = (short)(core[i] + 1);
            }
        }
        else
        {
            ActiveBans = Array.Empty<int>();
        }
        Status = new CycleStatus(core.Count > 0 && !allBanned, allBanned, capHits, false, rewRelicMask && !allBanned);
        return Status;
    }

    public void Record(ObsFrame frame, int action)
    {
        if (_observed != (frame.EpisodeId, frame.StepId))
        {
            throw new InvalidOperationException("Record must follow Observe for the same frame.");
        }
        _observed = null;
        if (AdvancesArchitectDialogue(frame, action))
        {
            _path.Clear();
            _positions.Clear();
            _key = null;
        }
        if (_key == null)
        {
            return;
        }
        _positions[_key] = _path.Count;
        _path.Add((_key, action));
    }

    private bool AdvancesArchitectDialogue(ObsFrame frame, int action)
    {
        int[] g = frame.Glob;
        if (_architectEventId < 0 || _architectDialoguePageId < 0)
        {
            return false;
        }
        if (g[G.Kind] != (int)Kind.Event || g[G.EventId] != _architectEventId)
        {
            return false;
        }
        ObsTable acts = frame.Table((int)TableId.Actions);
        if (action < 0 || action >= acts.Rows)
        {
            return false;
        }
        if (acts[action, ActionCol.Verb] != (int)Verb.ChooseOption
            || acts[action, ActionCol.SrcTable] != (int)TableId.Options)
        {
            return false;
        }
        ObsTable opts = frame.Table((int)TableId.Options);
        int srcRow = acts[action, ActionCol.SrcRow];
        return srcRow >= 0 && srcRow < opts.Rows
            && opts[srcRow, OptionCol.Kind] == (int)OptionKind.EventOption
            && opts[srcRow, OptionCol.KeyId] == _architectDialoguePageId;
    }

    private List<int> DominatedPotionDiscardRows(ObsFrame frame, List<int> excluded)
    {
        ObsTable acts = frame.Table((int)TableId.Actions);
        ObsTable seats = frame.Table((int)TableId.Seats);
        ObsTable pots = frame.Table((int)TableId.Potions);
        if (acts.Rows <= 1 || seats.Rows == 0)
        {
            return new List<int>();
        }
        int actingSeat = frame.Glob[G.ActingSeat];
        if (actingSeat < 0 || actingSeat >= seats.Rows)
        {
            return new List<int>();
        }
        int slots = seats[actingSeat, SeatCol.PotionSlots];
        int owned = 0;
        for (int i = 0; i < pots.Rows; i++)
        {
            if (pots[i, PotionCol.Zone] == 1 && pots[i, PotionCol.Seat] == actingSeat)
            {
                owned++;
            }
        }
        if (owned >= slots)
        {
            return new List<int>();
        }
        List<int> rows = new List<int>();
        for (int a = 0; a < acts.Rows; a++)
        {
            if (acts[a, ActionCol.Verb] == (int)Verb.DiscardPotion && !excluded.Contains(a))
            {
                rows.Add(a);
            }
        }
        return rows.Count + excluded.Count < acts.Rows ? rows : new List<int>();
    }

    private void AddCancelRows(ObsFrame frame, List<int> dst)
    {
        int[] g = frame.Glob;
        if (g[G.Kind] != (int)Kind.CardSelect || !CommitSubs.Contains(g[G.KindSub]))
        {
            return;
        }
        ObsTable acts = frame.Table((int)TableId.Actions);
        List<int> rows = new List<int>();
        for (int a = 0; a < acts.Rows; a++)
        {
            if (acts[a, ActionCol.Verb] == (int)Verb.Cancel)
            {
                rows.Add(a);
            }
        }
        if (g[G.KindSub] == (int)CardSelectSub.DeckEnchant
            && _beneficialEnchants.Count > 0
            && g[G.SelMax] > 1
            && g[G.SelCount] < g[G.SelMax])
        {
            bool isBeneficial = false;
            if (g.Length > G.SelEnchantId && _beneficialEnchants.Contains(g[G.SelEnchantId]))
            {
                isBeneficial = true;
            }
            else
            {
                ObsTable cards = frame.Table((int)TableId.Cards);
                for (int i = 0; i < cards.Rows; i++)
                {
                    if (cards[i, CardCol.Zone] == (int)Zone.Preview && _beneficialEnchants.Contains(cards[i, CardCol.EnchantId]))
                    {
                        isBeneficial = true;
                        break;
                    }
                }
            }
            if (isBeneficial)
            {
                List<int> confirms = new List<int>();
                for (int a = 0; a < acts.Rows; a++)
                {
                    if (acts[a, ActionCol.Verb] == (int)Verb.ConfirmSelection)
                    {
                        confirms.Add(a);
                    }
                }
                if (confirms.Count > 0 && rows.Count + confirms.Count < acts.Rows)
                {
                    rows.AddRange(confirms);
                }
            }
        }
        if (rows.Count < acts.Rows)
        {
            foreach (int r in rows)
            {
                if (!dst.Contains(r))
                {
                    dst.Add(r);
                }
            }
        }
    }

    private List<int> RewardRelicBeforeCardRows(ObsFrame frame)
    {
        ObsTable opts = frame.Table((int)TableId.Options);
        ObsTable relics = frame.Table((int)TableId.Relics);
        ObsTable acts = frame.Table((int)TableId.Actions);
        int actingSeat = frame.Glob[G.ActingSeat];
        bool canCard = _rewTargetRelics.Count > 0 && _rewCardKeys.Count > 0;
        bool canGold = _rewGoldRelics.Count > 0 && _rewGoldKey >= 0;
        if ((!canCard && !canGold) || acts.Rows <= 1 || opts.Rows == 0 || relics.Rows == 0)
        {
            return new List<int>();
        }
        bool hasEctoplasm = false;
        if (canGold && _ectoplasmId > 0)
        {
            for (int r = 0; r < relics.Rows; r++)
            {
                if (relics[r, RelicCol.Zone] == 1
                    && relics[r, RelicCol.Seat] == actingSeat
                    && relics[r, RelicCol.RelicId] == _ectoplasmId)
                {
                    hasEctoplasm = true;
                    break;
                }
            }
        }
        const int blockedFlags = (1 << 0) | (1 << 6);
        bool hasTargetCardRelic = false;
        bool hasTargetGoldRelic = false;
        List<int> cardRows = new List<int>();
        List<int> goldRows = new List<int>();
        for (int a = 0; a < acts.Rows; a++)
        {
            if (acts[a, ActionCol.Verb] != (int)Verb.ChooseOption
                || acts[a, ActionCol.SrcTable] != (int)TableId.Options)
            {
                continue;
            }
            int optRow = acts[a, ActionCol.SrcRow];
            if (optRow < 0 || optRow >= opts.Rows)
            {
                continue;
            }
            if (opts[optRow, OptionCol.Kind] != (int)OptionKind.RewardItem)
            {
                continue;
            }
            if ((opts[optRow, OptionCol.Flags] & blockedFlags) != 0)
            {
                continue;
            }
            int key = opts[optRow, OptionCol.KeyId];
            if (canCard && _rewCardKeys.Contains(key))
            {
                cardRows.Add(a);
            }
            else if (canGold && !hasEctoplasm && key == _rewGoldKey)
            {
                goldRows.Add(a);
            }
            else if ((_rewRelicKey < 0 || key == _rewRelicKey) && opts[optRow, OptionCol.RefTable] == (int)TableId.Relics)
            {
                int refR = opts[optRow, OptionCol.RefRow];
                if (refR >= 0 && refR < relics.Rows && relics[refR, RelicCol.Zone] == 2)
                {
                    int rid = relics[refR, RelicCol.RelicId];
                    if (canCard && _rewTargetRelics.Contains(rid))
                    {
                        hasTargetCardRelic = true;
                    }
                    if (canGold && !hasEctoplasm && _rewGoldRelics.Contains(rid))
                    {
                        hasTargetGoldRelic = true;
                    }
                }
            }
        }
        List<int> rows = new List<int>();
        if (hasTargetCardRelic && cardRows.Count > 0)
        {
            rows.AddRange(cardRows);
        }
        if (hasTargetGoldRelic && goldRows.Count > 0)
        {
            rows.AddRange(goldRows);
        }
        return rows.Count > 0 && rows.Count < acts.Rows ? rows : new List<int>();
    }
}

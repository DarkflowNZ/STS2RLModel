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
        "MOLTEN_EGG", "TOXIC_EGG", "FROZEN_EGG", "LIZARD_TAIL", "OMAMORI", "DARKSTONE_PERIAPT",
        "CERAMIC_FISH", "MINION_BLASTER", "PAELS_HORN", "LEAD_PAPERWEIGHT", "TINY_MAILBOX",
    };

    private readonly VocabCatalog _vocab;
    private readonly bool _commitSelect;
    private readonly RemovalRuleTable? _removal;
    private readonly string _mode;
    private readonly bool _maskRewardRelicBeforeCard;
    private readonly HashSet<int> _rewTargetRelics = new HashSet<int>();
    private readonly HashSet<int> _rewCardKeys = new HashSet<int>();
    private readonly int _rewRelicKey;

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

    public CycleBanState(
        VocabCatalog vocab,
        bool commitSelect = true,
        RemovalRuleTable? removal = null,
        string mode = "free",
        bool maskRewardRelicBeforeCard = true)
    {
        _vocab = vocab;
        _commitSelect = commitSelect;
        _removal = removal;
        _mode = mode;
        _maskRewardRelicBeforeCard = maskRewardRelicBeforeCard;

        foreach (string name in RewardRelicBeforeCardNames)
        {
            if (vocab.TryId("relic", name, out int id))
            {
                _rewTargetRelics.Add(id);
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
    }

    public static byte[] ComputeStateKey(SpireSample sample)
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
        return sha.GetHashAndReset();
    }

    public static string ComputeStateKeyHex(SpireSample sample)
    {
        return Convert.ToHexString(ComputeStateKey(sample)).ToLowerInvariant();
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

        ActiveBans = core.ToArray();
        for (int i = 0; i < core.Count; i++)
        {
            sample.History[slotStart + i] = (short)(core[i] + 1);
        }
        Status = new CycleStatus(core.Count > 0, allBanned, capHits, false, rewRelicMask);
        return Status;
    }

    public void Record(ObsFrame frame, int action)
    {
        if (_observed != (frame.EpisodeId, frame.StepId))
        {
            throw new InvalidOperationException("Record must follow Observe for the same frame.");
        }
        _observed = null;
        if (_key == null)
        {
            return;
        }
        _positions[_key] = _path.Count;
        _path.Add((_key, action));
    }

    private static void AddCancelRows(ObsFrame frame, List<int> dst)
    {
        int[] g = frame.Glob;
        if (g[G.Kind] != (int)Kind.CardSelect || !CommitSubs.Contains(g[G.KindSub]))
        {
            return;
        }
        ObsTable acts = frame.Table((int)TableId.Actions);
        for (int a = 0; a < acts.Rows; a++)
        {
            if (acts[a, ActionCol.Verb] == (int)Verb.Cancel && !dst.Contains(a))
            {
                dst.Add(a);
            }
        }
    }

    private List<int> RewardRelicBeforeCardRows(ObsFrame frame)
    {
        ObsTable opts = frame.Table((int)TableId.Options);
        ObsTable relics = frame.Table((int)TableId.Relics);
        ObsTable acts = frame.Table((int)TableId.Actions);
        int actingSeat = frame.Glob[G.ActingSeat];

        bool hasUnclaimedTargetRelic = false;
        for (int i = 0; i < opts.Rows; i++)
        {
            if (opts[i, OptionCol.Kind] == (int)OptionKind.RewardItem
                && opts[i, OptionCol.Seat] == actingSeat
                && opts[i, OptionCol.KeyId] == _rewRelicKey)
            {
                int refT = opts[i, OptionCol.RefTable];
                int refR = opts[i, OptionCol.RefRow];
                if (refT == (int)TableId.Relics && refR >= 0 && refR < relics.Rows)
                {
                    if (_rewTargetRelics.Contains(relics[refR, RelicCol.RelicId]))
                    {
                        hasUnclaimedTargetRelic = true;
                        break;
                    }
                }
            }
        }
        if (!hasUnclaimedTargetRelic)
        {
            return new List<int>();
        }

        List<int> rows = new List<int>();
        for (int a = 0; a < acts.Rows; a++)
        {
            if (acts[a, ActionCol.Verb] == (int)Verb.ChooseOption
                && acts[a, ActionCol.Seat] == actingSeat
                && acts[a, ActionCol.SrcTable] == (int)TableId.Options)
            {
                int optRow = acts[a, ActionCol.SrcRow];
                if (optRow >= 0 && optRow < opts.Rows
                    && opts[optRow, OptionCol.Kind] == (int)OptionKind.RewardItem
                    && _rewCardKeys.Contains(opts[optRow, OptionCol.KeyId]))
                {
                    rows.Add(a);
                }
            }
        }
        return rows;
    }
}

using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using SpireNetMod.Core.Schema;

namespace SpireNetMod.Core.Tokenizer;

public sealed class RemovalRuleTable
{
    public const int TableVersion = 1;
    private const int ClassCurse = 0;
    private const int ClassStrike = 1;
    private const int ClassDefend = 2;
    private const int ClassOther = 3;

    private static readonly string[] ClassNames = { "curse", "strike", "defend", "other" };

    private readonly int[] _ratings;
    private readonly Dictionary<int, int[]> _classes;

    private RemovalRuleTable(int[] ratings, Dictionary<int, int[]> classes)
    {
        _ratings = ratings;
        _classes = classes;
    }

    public static bool IsRemovalPrompt(ObsFrame frame)
    {
        int[] g = frame.Glob;
        return g[G.Kind] == (int)Kind.CardSelect
            && g[G.KindSub] == (int)CardSelectSub.DeckRemoval
            && g[G.InCombat] == 0
            && g[G.SelMax] < 5;
    }

    public static RemovalRuleTable Load(string path, VocabCatalog vocab)
    {
        string json = File.ReadAllText(path);
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;
        int version = root.GetProperty("version").GetInt32();
        if (version != TableVersion)
        {
            throw new InvalidDataException($"Unsupported removal table version {version}");
        }
        int vocabHash = root.GetProperty("vocab_hash").GetInt32();
        if (vocabHash != vocab.Hash)
        {
            throw new InvalidDataException($"Removal table vocab_hash {vocabHash} != {vocab.Hash}");
        }

        int nCards = vocab.Size("card");
        int[] ratings = new int[nCards];
        Array.Fill(ratings, -1);
        foreach (JsonProperty prop in root.GetProperty("ratings").EnumerateObject())
        {
            ratings[vocab.Id("card", prop.Name)] = prop.Value.GetInt32();
        }

        int[] baseClass = new int[nCards];
        Array.Fill(baseClass, ClassOther);
        foreach (JsonElement curse in root.GetProperty("curses").EnumerateArray())
        {
            baseClass[vocab.Id("card", curse.GetString()!)] = ClassCurse;
        }

        Dictionary<string, List<int>> strikes = ReadCharCards(root.GetProperty("strike"), vocab);
        Dictionary<string, List<int>> defends = ReadCharCards(root.GetProperty("defend"), vocab);
        Dictionary<int, int[]> classes = new Dictionary<int, int[]>();
        foreach (KeyValuePair<string, List<int>> kv in strikes)
        {
            int[] cls = (int[])baseClass.Clone();
            foreach (int id in kv.Value)
            {
                cls[id] = ClassStrike;
            }
            if (defends.TryGetValue(kv.Key, out List<int>? defList))
            {
                foreach (int id in defList)
                {
                    cls[id] = ClassDefend;
                }
            }
            classes[vocab.Id("character", kv.Key)] = cls;
        }

        return new RemovalRuleTable(ratings, classes);
    }

    private static Dictionary<string, List<int>> ReadCharCards(JsonElement el, VocabCatalog vocab)
    {
        Dictionary<string, List<int>> res = new Dictionary<string, List<int>>(StringComparer.Ordinal);
        foreach (JsonProperty prop in el.EnumerateObject())
        {
            List<int> ids = new List<int>();
            foreach (JsonElement item in prop.Value.EnumerateArray())
            {
                ids.Add(vocab.Id("card", item.GetString()!));
            }
            res[prop.Name] = ids;
        }
        return res;
    }

    public (int ActionIndex, string? ClassName) Choose(ObsFrame frame)
    {
        if (!IsRemovalPrompt(frame))
        {
            throw new InvalidOperationException("Frame is not an out-of-combat removal prompt.");
        }
        int[] g = frame.Glob;
        ObsTable acts = frame.Table((int)TableId.Actions);
        ObsTable cards = frame.Table((int)TableId.Cards);
        ObsTable seats = frame.Table((int)TableId.Seats);

        int actingSeat = g[G.ActingSeat];
        int charId = seats[actingSeat, SeatCol.CharacterId];
        int[] cls = _classes[charId];

        if (g[G.SelCount] < g[G.SelMax])
        {
            int bestRow = -1;
            int bestCls = int.MaxValue;
            int bestRating = int.MaxValue;
            int bestUp = int.MaxValue;
            int bestCid = int.MaxValue;

            for (int a = 0; a < acts.Rows; a++)
            {
                if (acts[a, ActionCol.Verb] != (int)Verb.SelectCard)
                {
                    continue;
                }
                int srcR = acts[a, ActionCol.SrcRow];
                int cid = cards[srcR, CardCol.CardId];
                int up = cards[srcR, CardCol.UpgradeLevel];
                int cRank = cls[cid];
                int rating = cRank == ClassOther ? _ratings[cid] : 0;
                int upRank = up > 0 ? 1 : 0;

                bool better = bestRow < 0
                    || cRank < bestCls
                    || (cRank == bestCls && rating < bestRating)
                    || (cRank == bestCls && rating == bestRating && upRank < bestUp)
                    || (cRank == bestCls && rating == bestRating && upRank == bestUp && cid < bestCid);

                if (better)
                {
                    bestRow = a;
                    bestCls = cRank;
                    bestRating = rating;
                    bestUp = upRank;
                    bestCid = cid;
                }
            }
            if (bestRow >= 0)
            {
                return (bestRow, ClassNames[bestCls]);
            }
        }

        for (int a = 0; a < acts.Rows; a++)
        {
            if (acts[a, ActionCol.Verb] == (int)Verb.ConfirmSelection)
            {
                return (a, null);
            }
        }
        throw new InvalidOperationException("Removal prompt has neither SELECT_CARD nor CONFIRM_SELECTION.");
    }
}

using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using SpireNetMod.Core.Schema;
using SpireNetMod.Core.Tokenizer;
using Xunit;

namespace SpireNetMod.Tests;

public sealed class CycleBanTests
{
    [Fact]
    public void DetectsLoopAndWritesHistorySlots()
    {
        VocabCatalog vocab = VocabCatalog.Load(TestPaths.VocabPath);
        using JsonDocument indexDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(TestPaths.GoldenDir, "index.json")));
        TokenizerConfig cfg = TokenizerConfig.FromJson(indexDoc.RootElement.GetProperty("tokenizer"));
        SpireFrameTokenizer tokenizer = new SpireFrameTokenizer(vocab, cfg);

        string menuCase = indexDoc.RootElement.GetProperty("cases")
            .EnumerateArray()
            .First(c => c.GetProperty("kind").GetString() == "REWARD")
            .GetProperty("name").GetString()!;

        byte[] payload = File.ReadAllBytes(Path.Combine(TestPaths.GoldenDir, $"{menuCase}.frame.bin"));
        ObsFrame frame = ObsFrame.Parse(payload);
        SpireSample s1 = tokenizer.Encode(frame);

        CycleBanState cb = new CycleBanState(vocab, commitSelect: true, maskRewardRelicBeforeCard: false);
        CycleStatus st1 = cb.Observe(frame, s1);
        Assert.False(st1.Banned);
        cb.Record(frame, 0);

        SpireSample s2 = tokenizer.Encode(frame);
        CycleStatus st2 = cb.Observe(frame, s2);
        Assert.True(st2.Banned);
        Assert.Contains(0, cb.ActiveBans);
        Assert.Equal((short)1, s2.History[^TokenLayout.CycleBanSlots]);

        int[] legal = ActionMaskHelper.MaskLegal(s2.History.AsSpan(s2.History.Length - TokenLayout.CycleBanSlots).ToArray(), s2.NActions);
        Assert.DoesNotContain(0, legal);
    }

    [Fact]
    public void ActionMaskHelperHandlesRemovalSlotAndFreeMode()
    {
        short[] slots = { -3, 1, 0, 0, 0, 0 };
        Assert.Equal(new[] { 2 }, ActionMaskHelper.MaskLegal(slots, 5));
        Assert.Equal(new[] { 1, 2, 3, 4 }, ActionMaskHelper.FreeLegal(slots, 5));
    }
}

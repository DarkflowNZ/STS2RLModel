using System;
using System.IO;
using SpireNetMod.Core.Config;
using SpireNetMod.Core.Inference;
using SpireNetMod.Core.Policy;
using Xunit;

namespace SpireNetMod.Tests;

public sealed class AdvisorPolicyTests
{
    private static InferenceResult MakeResult(params ActionCandidate[] topK)
    {
        return new InferenceResult(
            Array.Empty<float>(),
            Array.Empty<float>(),
            topK.Length > 0 ? topK[0].ActionIndex : -1,
            topK,
            0f,
            0f,
            0.5f,
            0f,
            0.5f,
            1.0);
    }

    [Fact]
    public void SelectHighlights_AlwaysIncludesRankOneAndFiltersSecondaries()
    {
        var result = MakeResult(
            new ActionCandidate(2, 0.08f, 0.1f),
            new ActionCandidate(0, 0.12f, 0.05f),
            new ActionCandidate(1, 0.09f, 0.0f));

        var selected = AdvisorPolicy.SelectHighlights(result, secondaryMinProb: 0.10f, maxCount: 3);

        Assert.Equal(2, selected.Count);
        Assert.Equal(1, selected[0].Rank);
        Assert.Equal(2, selected[0].ActionIndex);
        Assert.True(selected[0].IsTopChoice);
        Assert.Equal(2, selected[1].Rank);
        Assert.Equal(0, selected[1].ActionIndex);
        Assert.False(selected[1].IsTopChoice);
    }

    [Fact]
    public void SelectHighlights_RespectsMaxCountAndHandlesEmpty()
    {
        Assert.Empty(AdvisorPolicy.SelectHighlights(MakeResult(), 0.10f, 3));

        var result = MakeResult(
            new ActionCandidate(0, 0.50f, 1.0f),
            new ActionCandidate(1, 0.30f, 0.5f),
            new ActionCandidate(2, 0.20f, 0.1f));

        var selected = AdvisorPolicy.SelectHighlights(result, secondaryMinProb: 0.10f, maxCount: 2);
        Assert.Equal(2, selected.Count);
        Assert.Equal(0, selected[0].ActionIndex);
        Assert.Equal(1, selected[1].ActionIndex);
    }

    [Fact]
    public void DebounceGate_LatestWinsAndClearInvalidatesInFlight()
    {
        var gate = new AdvisorDebounceGate();

        Assert.True(gate.ShouldDispatch("fp-1"));
        long g1 = gate.BeginDispatch("fp-1");
        Assert.False(gate.ShouldDispatch("fp-1"));

        Assert.True(gate.ShouldDispatch("fp-2"));
        long g2 = gate.BeginDispatch("fp-2");
        Assert.False(gate.TryAccept(g1));
        Assert.True(gate.TryAccept(g2));
        Assert.False(gate.TryAccept(g2));

        long g3 = gate.BeginDispatch("fp-3");
        gate.Clear();
        Assert.False(gate.TryAccept(g3));
        Assert.True(gate.ShouldDispatch("fp-3"));
    }

    [Fact]
    public void ModSettings_PersistsAndNormalizesAdvisorFields()
    {
        string tempPath = Path.Combine(Path.GetTempPath(), $"spirenet-adv-test-{Guid.NewGuid():N}.json");
        try
        {
            var settings = new ModSettings
            {
                ShowHighlights = false,
                AdvisorDebounceMs = 250,
                AdvisorSecondaryMinProb = 0.22f,
            };
            SettingsStore.Save(tempPath, settings);

            var loaded = SettingsStore.Load(tempPath);
            Assert.False(loaded.ShowHighlights);
            Assert.Equal(250, loaded.AdvisorDebounceMs);
            Assert.Equal(0.22f, loaded.AdvisorSecondaryMinProb, 3);

            loaded.AdvisorDebounceMs = 5;
            loaded.AdvisorSecondaryMinProb = float.NaN;
            loaded.Normalize();
            Assert.Equal(50, loaded.AdvisorDebounceMs);
            Assert.Equal(0.10f, loaded.AdvisorSecondaryMinProb, 3);

            loaded.AdvisorDebounceMs = 9999;
            loaded.AdvisorSecondaryMinProb = 5.0f;
            loaded.Normalize();
            Assert.Equal(2000, loaded.AdvisorDebounceMs);
            Assert.Equal(0.99f, loaded.AdvisorSecondaryMinProb, 3);
        }
        finally
        {
            if (File.Exists(tempPath))
            {
                File.Delete(tempPath);
            }
        }
    }
}

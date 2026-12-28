using System;
using System.Collections.Generic;
using SpireNetMod.Capture;
using SpireNetMod.Core.Inference;
using SpireNetMod.Core.Policy;

namespace SpireNetMod.Advisor;

internal sealed class AdvisorRecommendation
{
    public int Rank { get; init; }
    public required LiveActionBinding Binding { get; init; }
    public float Probability { get; init; }
    public bool IsTopChoice { get; init; }
}

internal sealed class AdvisorSnapshot
{
    public string StateFingerprint { get; init; } = "";
    public required LiveFrameSnapshot Frame { get; init; }
    public required InferenceResult Result { get; init; }
    public IReadOnlyList<AdvisorRecommendation> Recommendations { get; init; } = Array.Empty<AdvisorRecommendation>();
    public DateTimeOffset CapturedAt { get; init; }

    public static AdvisorSnapshot FromResult(
        string fingerprint,
        LiveFrameSnapshot frame,
        InferenceResult result,
        float secondaryMinProb,
        int topK)
    {
        var choices = AdvisorPolicy.SelectHighlights(result, secondaryMinProb, topK);
        var recs = new List<AdvisorRecommendation>(choices.Count);
        for (int i = 0; i < choices.Count; i++)
        {
            var c = choices[i];
            if (c.ActionIndex < 0 || c.ActionIndex >= frame.Bindings.Count)
            {
                continue;
            }
            recs.Add(new AdvisorRecommendation
            {
                Rank = c.Rank,
                Binding = frame.Bindings[c.ActionIndex],
                Probability = c.Probability,
                IsTopChoice = c.IsTopChoice,
            });
        }

        return new AdvisorSnapshot
        {
            StateFingerprint = fingerprint,
            Frame = frame,
            Result = result,
            Recommendations = recs,
            CapturedAt = DateTimeOffset.UtcNow,
        };
    }
}

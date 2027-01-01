using System;
using System.Collections.Generic;
using SpireNetMod.Core.Inference;

namespace SpireNetMod.Core.Policy;

public sealed class AdvisorChoice
{
    public int Rank { get; init; }
    public int ActionIndex { get; init; }
    public float Probability { get; init; }
    public bool IsTopChoice { get; init; }
}

public static class AdvisorPolicy
{
    public static IReadOnlyList<AdvisorChoice> SelectHighlights(
        InferenceResult result,
        float secondaryMinProb = 0.10f,
        int maxCount = 3)
    {
        if (result == null || result.TopK == null || result.TopK.Length == 0 || maxCount <= 0)
        {
            return Array.Empty<AdvisorChoice>();
        }

        int limit = Math.Min(result.TopK.Length, maxCount);
        var list = new List<AdvisorChoice>(limit);
        var top = result.TopK[0];
        list.Add(new AdvisorChoice
        {
            Rank = 1,
            ActionIndex = top.ActionIndex,
            Probability = top.Probability,
            IsTopChoice = true,
        });

        for (int i = 1; i < limit; i++)
        {
            var c = result.TopK[i];
            if (c.Probability >= secondaryMinProb)
            {
                list.Add(new AdvisorChoice
                {
                    Rank = i + 1,
                    ActionIndex = c.ActionIndex,
                    Probability = c.Probability,
                    IsTopChoice = false,
                });
            }
        }

        return list;
    }
}

public sealed class AdvisorDebounceGate
{
    private readonly object _gate = new();
    private string? _lastFingerprint;
    private long _nextGeneration;
    private long _inFlightGeneration;
    private long _appliedGeneration;

    public bool ShouldDispatch(string fingerprint)
    {
        lock (_gate)
        {
            return !string.Equals(_lastFingerprint, fingerprint, StringComparison.Ordinal);
        }
    }

    public long BeginDispatch(string fingerprint)
    {
        lock (_gate)
        {
            long gen = ++_nextGeneration;
            _inFlightGeneration = gen;
            _lastFingerprint = fingerprint;
            return gen;
        }
    }

    public bool TryAccept(long generation)
    {
        lock (_gate)
        {
            if (generation == _inFlightGeneration && generation > _appliedGeneration)
            {
                _appliedGeneration = generation;
                return true;
            }
            return false;
        }
    }

    public void RevertIfInFlight(long generation)
    {
        lock (_gate)
        {
            if (generation == _inFlightGeneration && generation > _appliedGeneration)
            {
                _lastFingerprint = null;
            }
        }
    }

    public void Clear()
    {
        lock (_gate)
        {
            long gen = ++_nextGeneration;
            _inFlightGeneration = gen;
            _appliedGeneration = gen;
            _lastFingerprint = null;
        }
    }
}

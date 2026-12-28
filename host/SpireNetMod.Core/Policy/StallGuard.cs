using System;

namespace SpireNetMod.Core.Policy;

public sealed class StallGuard
{
    public int MaxRepeats { get; }
    public int MaxFailures { get; }
    public int RepeatCount { get; private set; }
    public int FailureCount { get; private set; }
    private string? _lastStateKey;

    public StallGuard(int maxRepeats = 8, int maxFailures = 3)
    {
        MaxRepeats = Math.Max(2, maxRepeats);
        MaxFailures = Math.Max(1, maxFailures);
    }

    public bool RecordState(string stateKey)
    {
        if (string.Equals(_lastStateKey, stateKey, StringComparison.Ordinal))
        {
            RepeatCount++;
        }
        else
        {
            _lastStateKey = stateKey;
            RepeatCount = 1;
            FailureCount = 0;
        }
        return RepeatCount >= MaxRepeats;
    }

    public bool RecordFailure()
    {
        FailureCount++;
        return FailureCount >= MaxFailures;
    }

    public void RecordSuccess()
    {
        FailureCount = 0;
    }

    public void Reset()
    {
        _lastStateKey = null;
        RepeatCount = 0;
        FailureCount = 0;
    }
}

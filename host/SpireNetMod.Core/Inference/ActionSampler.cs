using System;
using System.Collections.Generic;

namespace SpireNetMod.Core.Inference;

public static class ActionSampler
{
    public static float Sigmoid(float x)
    {
        if (x >= 0f)
        {
            float z = MathF.Exp(-x);
            return 1f / (1f + z);
        }
        float zp = MathF.Exp(x);
        return zp / (1f + zp);
    }

    public static (int Chosen, float[] Probabilities, ActionCandidate[] TopK) Select(
        ReadOnlySpan<float> rawLogits,
        int nActions,
        IReadOnlyCollection<int>? bannedActions = null,
        float temperature = 0f,
        int topK = 3,
        Random? rng = null)
    {
        if (nActions <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(nActions), "nActions must be positive.");
        }
        if (rawLogits.Length < nActions)
        {
            throw new ArgumentException($"Logits length {rawLogits.Length} < nActions {nActions}.");
        }

        Span<float> masked = nActions <= 128 ? stackalloc float[nActions] : new float[nActions];
        for (int i = 0; i < nActions; i++)
        {
            masked[i] = rawLogits[i];
        }

        if (bannedActions != null && bannedActions.Count > 0)
        {
            int allowed = nActions;
            Span<bool> toBan = nActions <= 128 ? stackalloc bool[nActions] : new bool[nActions];
            foreach (int b in bannedActions)
            {
                if (b >= 0 && b < nActions && !toBan[b])
                {
                    toBan[b] = true;
                    allowed--;
                }
            }
            if (allowed > 0)
            {
                for (int i = 0; i < nActions; i++)
                {
                    if (toBan[i])
                    {
                        masked[i] = float.NegativeInfinity;
                    }
                }
            }
        }

        float maxLogit = float.NegativeInfinity;
        int argmax = -1;
        int firstAllowed = -1;
        int allowedCount = 0;
        for (int i = 0; i < nActions; i++)
        {
            if (!float.IsNegativeInfinity(masked[i]) && firstAllowed < 0)
            {
                firstAllowed = i;
            }
            if (!float.IsNegativeInfinity(masked[i]))
            {
                allowedCount++;
            }
            if (float.IsFinite(masked[i]) && masked[i] > maxLogit)
            {
                maxLogit = masked[i];
                argmax = i;
            }
        }
        if (firstAllowed < 0)
        {
            firstAllowed = 0;
        }

        float invTemp = temperature > 1e-6f ? 1f / temperature : 1f;
        float[] probs = new float[nActions];
        double sum = 0.0;
        if (argmax >= 0)
        {
            for (int i = 0; i < nActions; i++)
            {
                if (!float.IsFinite(masked[i]))
                {
                    probs[i] = 0f;
                }
                else
                {
                    float e = MathF.Exp((masked[i] - maxLogit) * invTemp);
                    if (float.IsFinite(e))
                    {
                        probs[i] = e;
                        sum += e;
                    }
                    else
                    {
                        probs[i] = 0f;
                    }
                }
            }
        }
        if (sum > 0.0 && double.IsFinite(sum))
        {
            float invSum = (float)(1.0 / sum);
            for (int i = 0; i < nActions; i++)
            {
                probs[i] *= invSum;
            }
        }
        else
        {
            int fallbackCount = 0;
            Span<bool> unbanned = nActions <= 128 ? stackalloc bool[nActions] : new bool[nActions];
            unbanned.Fill(true);
            if (bannedActions != null && bannedActions.Count > 0)
            {
                foreach (int b in bannedActions)
                {
                    if (b >= 0 && b < nActions)
                    {
                        unbanned[b] = false;
                    }
                }
            }
            for (int i = 0; i < nActions; i++)
            {
                if (unbanned[i]) fallbackCount++;
            }
            if (fallbackCount == 0)
            {
                unbanned.Fill(true);
                fallbackCount = nActions;
            }
            float uni = 1f / fallbackCount;
            argmax = -1;
            for (int i = 0; i < nActions; i++)
            {
                if (unbanned[i])
                {
                    probs[i] = uni;
                    if (argmax < 0) argmax = i;
                }
                else
                {
                    probs[i] = 0f;
                }
            }
        }
        if (argmax < 0)
        {
            argmax = firstAllowed;
        }

        int chosen = argmax;
        if (temperature > 1e-6f && rng != null)
        {
            double draw = rng.NextDouble();
            double acc = 0.0;
            int lastAllowed = argmax;
            for (int i = 0; i < nActions; i++)
            {
                if (probs[i] > 0f)
                {
                    lastAllowed = i;
                    acc += probs[i];
                    if (draw <= acc)
                    {
                        chosen = i;
                        break;
                    }
                }
            }
            if (probs[chosen] <= 0f)
            {
                chosen = lastAllowed;
            }
        }

        int k = Math.Clamp(topK, 1, nActions);
        ActionCandidate[] top = new ActionCandidate[k];
        int count = 0;
        for (int i = 0; i < nActions; i++)
        {
            float p = probs[i];
            if (count == k && p.CompareTo(top[k - 1].Probability) <= 0)
            {
                continue;
            }

            int pos = count < k ? count : k - 1;
            while (pos > 0 && p.CompareTo(top[pos - 1].Probability) > 0)
            {
                top[pos] = top[pos - 1];
                pos--;
            }
            top[pos] = new ActionCandidate(i, p, masked[i]);
            if (count < k)
            {
                count++;
            }
        }

        return (chosen, probs, top);
    }
}

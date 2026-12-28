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

        float[] masked = new float[nActions];
        for (int i = 0; i < nActions; i++)
        {
            masked[i] = rawLogits[i];
        }

        if (bannedActions != null && bannedActions.Count > 0)
        {
            int allowed = nActions;
            bool[] toBan = new bool[nActions];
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
        int argmax = 0;
        for (int i = 0; i < nActions; i++)
        {
            if (masked[i] > maxLogit)
            {
                maxLogit = masked[i];
                argmax = i;
            }
        }

        float invTemp = temperature > 1e-6f ? 1f / temperature : 1f;
        float[] probs = new float[nActions];
        double sum = 0.0;
        for (int i = 0; i < nActions; i++)
        {
            if (float.IsNegativeInfinity(masked[i]))
            {
                probs[i] = 0f;
            }
            else
            {
                float e = MathF.Exp((masked[i] - maxLogit) * invTemp);
                probs[i] = e;
                sum += e;
            }
        }
        if (sum > 0.0)
        {
            float invSum = (float)(1.0 / sum);
            for (int i = 0; i < nActions; i++)
            {
                probs[i] *= invSum;
            }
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
        List<ActionCandidate> all = new List<ActionCandidate>(nActions);
        for (int i = 0; i < nActions; i++)
        {
            all.Add(new ActionCandidate(i, probs[i], masked[i]));
        }
        all.Sort((a, b) =>
        {
            int cmp = b.Probability.CompareTo(a.Probability);
            return cmp != 0 ? cmp : a.ActionIndex.CompareTo(b.ActionIndex);
        });
        ActionCandidate[] top = new ActionCandidate[k];
        for (int i = 0; i < k; i++)
        {
            top[i] = all[i];
        }

        return (chosen, probs, top);
    }
}

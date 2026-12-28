namespace SpireNetMod.Core.Inference;

public readonly record struct ActionCandidate(int ActionIndex, float Probability, float Logit);

public sealed class InferenceResult
{
    public float[] Logits { get; }
    public float[] Probabilities { get; }
    public int ChosenAction { get; }
    public ActionCandidate[] TopK { get; }
    public float Value { get; }
    public float PWinLogit { get; }
    public float PWin { get; }
    public float FightWinLogit { get; }
    public float FightWinProb { get; }
    public double LatencyMs { get; }

    public InferenceResult(
        float[] logits,
        float[] probabilities,
        int chosenAction,
        ActionCandidate[] topK,
        float value,
        float pWinLogit,
        float pWin,
        float fightWinLogit,
        float fightWinProb,
        double latencyMs)
    {
        Logits = logits;
        Probabilities = probabilities;
        ChosenAction = chosenAction;
        TopK = topK;
        Value = value;
        PWinLogit = pWinLogit;
        PWin = pWin;
        FightWinLogit = fightWinLogit;
        FightWinProb = fightWinProb;
        LatencyMs = latencyMs;
    }
}

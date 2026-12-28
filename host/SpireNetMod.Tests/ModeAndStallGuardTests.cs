using System;
using System.Collections.Generic;
using System.Threading;
using SpireNetMod.Core.Inference;
using SpireNetMod.Core.Policy;
using SpireNetMod.Core.Tokenizer;
using Xunit;

namespace SpireNetMod.Tests;

public sealed class ModeAndStallGuardTests
{
    private sealed class SlowFakeBackend : ISpireInferenceBackend
    {
        public ModelManifest Manifest { get; } = new ModelManifest();

        public InferenceResult Infer(
            CollatedBatch batch,
            int nActions,
            IReadOnlyCollection<int>? bannedActions = null,
            float temperature = 0f,
            int topK = 3,
            Random? rng = null)
        {
            Thread.Sleep(40);
            float[] logits = new float[nActions];
            logits[0] = 1f;
            return new InferenceResult(logits, new float[nActions], 0, Array.Empty<ActionCandidate>(), 0f, 0f, 0.5f, 0f, 0.5f, 40.0);
        }

        public void Dispose()
        {
        }
    }

    [Fact]
    public void ModeControllerTracksPauseAndPermissions()
    {
        ModeController mc = new ModeController();
        Assert.False(mc.CanAdvise);
        Assert.False(mc.CanAutoAct);

        mc.SetMode(SpireNetMode.Advisor);
        Assert.True(mc.CanAdvise);
        Assert.False(mc.CanAutoAct);

        mc.SetMode(SpireNetMode.AutoPlay);
        Assert.True(mc.CanAdvise);
        Assert.True(mc.CanAutoAct);

        mc.TogglePause();
        Assert.True(mc.IsPaused);
        Assert.False(mc.CanAutoAct);

        mc.SetMode(SpireNetMode.Advisor);
        Assert.False(mc.IsPaused);
    }

    [Fact]
    public void StallGuardTriggersOnRepeatedStateAndFailures()
    {
        StallGuard sg = new StallGuard(maxRepeats: 3, maxFailures: 2);
        Assert.False(sg.RecordState("a"));
        Assert.False(sg.RecordState("a"));
        Assert.True(sg.RecordState("a"));

        Assert.False(sg.RecordState("b"));
        Assert.False(sg.RecordFailure());
        Assert.True(sg.RecordFailure());
    }

    [Fact]
    public void ActionSamplerMasksBannedAndOrdersTopK()
    {
        float[] logits = { 5f, 2f, 4f, 1f };
        (int chosen, float[] probs, ActionCandidate[] top) = ActionSampler.Select(logits, 4, bannedActions: new[] { 0 }, temperature: 0f, topK: 3);

        Assert.Equal(2, chosen);
        Assert.Equal(0f, probs[0]);
        float sum = 0f;
        foreach (float p in probs)
        {
            sum += p;
        }
        Assert.InRange(sum, 0.9999f, 1.0001f);
        Assert.Equal(2, top[0].ActionIndex);
        Assert.Equal(1, top[1].ActionIndex);
        Assert.Equal(3, top[2].ActionIndex);
    }

    [Fact]
    public void InferenceWorkerDropsSupersededRequests()
    {
        using SlowFakeBackend backend = new SlowFakeBackend();
        using InferenceWorker worker = new InferenceWorker(backend);
        CollatedBatch dummy = new CollatedBatch(
            Array.Empty<long>(), Array.Empty<short>(), Array.Empty<long>(), Array.Empty<long>(), Array.Empty<long>(),
            Array.Empty<bool>(), Array.Empty<bool>(), Array.Empty<bool>(), Array.Empty<bool>(),
            Array.Empty<long>(), Array.Empty<short>(), 0, 1, 0, 0, 0, 0, 0, 1);

        List<long> completed = new List<long>();
        using ManualResetEvent done = new ManualResetEvent(false);

        for (long gen = 1; gen <= 5; gen++)
        {
            worker.Submit(gen, dummy, 1, null, (g, _, _) =>
            {
                lock (completed)
                {
                    completed.Add(g);
                }
                if (g == 5)
                {
                    done.Set();
                }
            });
        }

        Assert.True(done.WaitOne(2000));
        Assert.Contains(5L, completed);
        Assert.True(worker.DroppedCount >= 2);
    }
}

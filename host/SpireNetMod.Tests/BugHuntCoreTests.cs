using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using SpireNetMod.Core.Config;
using SpireNetMod.Core.Diagnostics;
using SpireNetMod.Core.Inference;
using SpireNetMod.Core.Schema;
using SpireNetMod.Core.Tokenizer;
using Xunit;

namespace SpireNetMod.Tests;

public sealed class BugHuntCoreTests
{
    private sealed class BlockingBackend : ISpireInferenceBackend
    {
        private readonly ManualResetEventSlim _entered;
        private readonly ManualResetEventSlim _release;
        public ModelManifest Manifest { get; } = new ModelManifest();

        public BlockingBackend(ManualResetEventSlim entered, ManualResetEventSlim release)
        {
            _entered = entered;
            _release = release;
        }

        public InferenceResult Infer(
            CollatedBatch batch,
            int nActions,
            IReadOnlyCollection<int>? bannedActions = null,
            float temperature = 0f,
            int topK = 3,
            Random? rng = null)
        {
            _entered.Set();
            _release.Wait(TimeSpan.FromSeconds(10));
            return new InferenceResult(
                new float[nActions],
                new float[nActions],
                0,
                Array.Empty<ActionCandidate>(),
                0f,
                0f,
                0.5f,
                0f,
                0.5f,
                1.0);
        }

        public void Dispose() { }
    }

    private static CollatedBatch DummyBatch() =>
        new CollatedBatch(
            Array.Empty<long>(),
            Array.Empty<short>(),
            Array.Empty<long>(),
            Array.Empty<long>(),
            Array.Empty<long>(),
            Array.Empty<bool>(),
            Array.Empty<bool>(),
            Array.Empty<bool>(),
            Array.Empty<bool>(),
            new long[6],
            Array.Empty<short>(),
            0, 0, 0, 0, 0, 0, 0, 0);

    [Fact]
    public void C2_InferenceWorker_InvokesDroppedCallbacksOnOverwriteAndDispose()
    {
        var entered = new ManualResetEventSlim(false);
        var release = new ManualResetEventSlim(false);
        var worker = new InferenceWorker(new BlockingBackend(entered, release));

        var cb1 = new TaskCompletionSource<(long, InferenceResult?, Exception?)>(TaskCreationOptions.RunContinuationsAsynchronously);
        var cb2 = new TaskCompletionSource<(long, InferenceResult?, Exception?)>(TaskCreationOptions.RunContinuationsAsynchronously);
        var cb3 = new TaskCompletionSource<(long, InferenceResult?, Exception?)>(TaskCreationOptions.RunContinuationsAsynchronously);

        worker.Submit(1, DummyBatch(), 1, null, (g, r, e) => cb1.TrySetResult((g, r, e)));
        Assert.True(entered.Wait(TimeSpan.FromSeconds(5)));

        worker.Submit(2, DummyBatch(), 1, null, (g, r, e) => cb2.TrySetResult((g, r, e)));
        worker.Submit(3, DummyBatch(), 1, null, (g, r, e) => cb3.TrySetResult((g, r, e)));

        Assert.True(cb2.Task.Wait(TimeSpan.FromSeconds(2)));
        Assert.Null(cb2.Task.Result.Item2);

        release.Set();
        worker.Dispose();

        Assert.True(cb3.Task.Wait(TimeSpan.FromSeconds(2)));
    }

    [Fact]
    public void H7_CycleBan_RewardRelicListMatchesPython()
    {
        FieldInfo? field = typeof(CycleBanState).GetField("RewardRelicBeforeCardNames", BindingFlags.NonPublic | BindingFlags.Static);
        Assert.NotNull(field);
        string[] names = (string[])field!.GetValue(null)!;
        Assert.Contains("BOOK_OF_FIVE_RINGS", names);
        Assert.Contains("LUCKY_FYSH", names);
        Assert.Contains("FRESNEL_LENS", names);
        Assert.DoesNotContain("LIZARD_TAIL", names);
        Assert.DoesNotContain("TINY_MAILBOX", names);
    }

    [Fact]
    public void H8_CycleBan_IncludesMapKindAndRespectsAllBanned()
    {
        FieldInfo? field = typeof(CycleBanState).GetField("MenuKinds", BindingFlags.NonPublic | BindingFlags.Static);
        Assert.NotNull(field);
        var menuKinds = (HashSet<int>)field!.GetValue(null)!;
        Assert.Contains((int)Kind.Map, menuKinds);

        string src = File.ReadAllText(Path.Combine(TestPaths.RepoRoot, "host", "SpireNetMod.Core", "Tokenizer", "CycleBanState.cs"));
        Assert.Contains("THE_ARCHITECT.dialogue", src);
        Assert.Contains("!allBanned", src);
    }

    [Fact]
    public void H9_ActionSampler_HandlesAllNegInfAndNonFiniteLogits()
    {
        float[] allNegInf = { float.NegativeInfinity, float.NegativeInfinity, float.NegativeInfinity };
        var (chosen1, probs1, top1) = ActionSampler.Select(allNegInf, 3, bannedActions: new[] { 0 });
        Assert.InRange(chosen1, 1, 2);
        Assert.All(probs1, p => Assert.True(float.IsFinite(p) && p >= 0f));
        Assert.InRange(probs1.Sum(), 0.99f, 1.01f);
        Assert.All(top1, c => Assert.True(float.IsFinite(c.Probability)));

        float[] withNanAndInf = { float.NaN, float.PositiveInfinity, 1.0f, 2.0f };
        var (chosen2, probs2, top2) = ActionSampler.Select(withNanAndInf, 4);
        Assert.Equal(3, chosen2);
        Assert.All(probs2, p => Assert.True(float.IsFinite(p) && p >= 0f));
        Assert.InRange(probs2.Sum(), 0.99f, 1.01f);
        Assert.All(top2, c => Assert.True(float.IsFinite(c.Probability)));
    }

    [Fact]
    public void M11_OnnxInferenceBackend_ChecksManifestInputNames()
    {
        string src = File.ReadAllText(Path.Combine(TestPaths.RepoRoot, "host", "SpireNetMod.Core", "Inference", "OnnxInferenceBackend.cs"));
        Assert.Contains("ban_card_ids", src);
    }

    [Fact]
    public void M12_InferenceWorker_DisposeDoesNotDisposeSignalWhileThreadAlive()
    {
        string src = File.ReadAllText(Path.Combine(TestPaths.RepoRoot, "host", "SpireNetMod.Core", "Inference", "InferenceWorker.cs"));
        Assert.Contains("ObjectDisposedException", src);
    }

    [Fact]
    public void M14_SettingsStore_ConcurrentSavesDoNotCollideOnFixedTempFile()
    {
        string dir = Path.Combine(Path.GetTempPath(), "spire_bughunt_m14_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, "settings.json");
        try
        {
            var errors = new List<Exception>();
            var tasks = Enumerable.Range(0, 8).Select(i => Task.Run(() =>
            {
                try
                {
                    for (int j = 0; j < 20; j++)
                    {
                        var s = new ModSettings { AdvisorTopK = (i + j) % 5 + 1 };
                        SettingsStore.Save(path, s);
                    }
                }
                catch (Exception ex)
                {
                    lock (errors) errors.Add(ex);
                }
            })).ToArray();
            Task.WaitAll(tasks);
            Assert.Empty(errors);
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public void L12_SpireFrameTokenizer_RefTargetAndSeatGuards()
    {
        MethodInfo? m = typeof(SpireFrameTokenizer).GetMethod("RefTarget", BindingFlags.NonPublic | BindingFlags.Static);
        Assert.NotNull(m);
        int res = (int)m!.Invoke(null, new object[] { new[] { 10, 20 }, 1, -1 })!;
        Assert.Equal(-1, res);

        string src = File.ReadAllText(Path.Combine(TestPaths.RepoRoot, "host", "SpireNetMod.Core", "Tokenizer", "SpireFrameTokenizer.cs"));
        Assert.Contains("seat >= 0 && seat < seats.Rows", src);
    }

    [Fact]
    public void L16_CycleBan_SupportsMaskDominatedPotionDiscardOption()
    {
        ConstructorInfo? ctor = typeof(CycleBanState).GetConstructors().FirstOrDefault();
        Assert.NotNull(ctor);
        Assert.Contains(ctor!.GetParameters(), p => p.Name == "maskDominatedPotionDiscard");
    }

    [Fact]
    public void L17_FrameRecorder_RejectsHugeCorruptLengthHeader()
    {
        string tmp = Path.Combine(Path.GetTempPath(), "spire_bughunt_l17_" + Guid.NewGuid().ToString("N") + ".bin");
        try
        {
            byte[] bad = BitConverter.GetBytes(0x70000000u);
            File.WriteAllBytes(tmp, bad);
            Assert.Throws<InvalidDataException>(() => FrameRecorder.ReadBinaryFrames(tmp));
        }
        finally
        {
            try { File.Delete(tmp); } catch { }
        }
    }
}

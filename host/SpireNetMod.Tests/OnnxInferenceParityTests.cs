using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text.Json;
using SpireNetMod.Core.Inference;
using SpireNetMod.Core.Schema;
using SpireNetMod.Core.Tokenizer;
using Xunit;
using Xunit.Abstractions;

namespace SpireNetMod.Tests;

public sealed class OnnxInferenceParityTests
{
    private readonly ITestOutputHelper _output;

    public OnnxInferenceParityTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void EndToEndCSharpOnnxMatchesPyTorch()
    {
        VocabCatalog vocab = VocabCatalog.Load(TestPaths.VocabPath);
        ModelManifest manifest = ModelManifest.Load(TestPaths.OnnxManifestPath);
        SpireFrameTokenizer tokenizer = new SpireFrameTokenizer(vocab, manifest.Tokenizer);

        using OnnxInferenceBackend backend = new OnnxInferenceBackend(
            TestPaths.OnnxManifestPath,
            vocab,
            tokenizer.Layout,
            expectedCatalogHash: manifest.CatalogHash,
            intraOpThreads: 1);

        using JsonDocument indexDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(TestPaths.GoldenDir, "index.json")));
        List<double> latencies = new List<double>();
        float maxLogitDiff = 0f;
        float maxValueDiff = 0f;
        float maxPWinDiff = 0f;
        float maxFightWinDiff = 0f;
        int argmaxMatches = 0;
        int total = 0;

        foreach (JsonElement item in indexDoc.RootElement.GetProperty("cases").EnumerateArray())
        {
            string name = item.GetProperty("name").GetString()!;
            byte[] payload = File.ReadAllBytes(Path.Combine(TestPaths.GoldenDir, $"{name}.frame.bin"));
            using JsonDocument expDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(TestPaths.GoldenDir, $"{name}.expected.json")));
            JsonElement exp = expDoc.RootElement;

            ObsFrame frame = ObsFrame.Parse(payload);
            SpireSample sample = tokenizer.Encode(frame);
            CollatedBatch batch = tokenizer.Collate(sample);

            InferenceResult result = backend.Infer(batch, sample.NActions, temperature: 0f, topK: 3);
            latencies.Add(result.LatencyMs);

            byte[] logitsBytes = Convert.FromBase64String(exp.GetProperty("logits_f32_b64").GetString()!);
            float[] expLogits = MemoryMarshal.Cast<byte, float>(logitsBytes).ToArray();
            for (int i = 0; i < sample.NActions; i++)
            {
                float d = MathF.Abs(expLogits[i] - result.Logits[i]);
                if (d > maxLogitDiff)
                {
                    maxLogitDiff = d;
                }
            }

            float vd = MathF.Abs(exp.GetProperty("value").GetSingle() - result.Value);
            float pd = MathF.Abs(exp.GetProperty("pwin_logit").GetSingle() - result.PWinLogit);
            float fd = MathF.Abs(exp.GetProperty("fight_win_logit").GetSingle() - result.FightWinLogit);
            if (vd > maxValueDiff)
            {
                maxValueDiff = vd;
            }
            if (pd > maxPWinDiff)
            {
                maxPWinDiff = pd;
            }
            if (fd > maxFightWinDiff)
            {
                maxFightWinDiff = fd;
            }

            if (result.ChosenAction == exp.GetProperty("argmax").GetInt32())
            {
                argmaxMatches++;
            }
            total++;
        }

        latencies.Sort();
        double p50 = latencies[latencies.Count / 2];
        double p95 = latencies[(int)Math.Floor((latencies.Count - 1) * 0.95)];

        _output.WriteLine($"Frames: {total}, Argmax: {argmaxMatches}/{total}");
        _output.WriteLine($"Max abs diff -> logits={maxLogitDiff:E3}, value={maxValueDiff:E3}, pwin={maxPWinDiff:E3}, fight_win={maxFightWinDiff:E3}");
        _output.WriteLine($"C# CPU latency (1 thread) -> p50={p50:F2} ms, p95={p95:F2} ms");

        Assert.Equal(total, argmaxMatches);
        Assert.True(maxLogitDiff < 1e-4f, $"maxLogitDiff={maxLogitDiff}");
        Assert.True(maxValueDiff < 1e-4f, $"maxValueDiff={maxValueDiff}");
        Assert.True(maxPWinDiff < 1e-4f, $"maxPWinDiff={maxPWinDiff}");
        Assert.True(maxFightWinDiff < 1e-4f, $"maxFightWinDiff={maxFightWinDiff}");
    }

    [Fact]
    public void BackendFailsClosedOnCatalogHashMismatch()
    {
        VocabCatalog vocab = VocabCatalog.Load(TestPaths.VocabPath);
        ModelManifest manifest = ModelManifest.Load(TestPaths.OnnxManifestPath);
        TokenLayout layout = new TokenLayout(vocab, manifest.Tokenizer);

        Assert.Throws<InvalidOperationException>(() =>
            new OnnxInferenceBackend(
                TestPaths.OnnxManifestPath,
                vocab,
                layout,
                expectedCatalogHash: manifest.CatalogHash ^ 0x1234));
    }
}

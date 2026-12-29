using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using SpireNetMod.Core.Schema;
using SpireNetMod.Core.Tokenizer;
using Xunit;
using Xunit.Abstractions;

namespace SpireNetMod.Tests;

internal static class TestPaths
{
    public static string RepoRoot { get; } = FindRepoRoot();
    public static string VocabPath => Path.Combine(RepoRoot, "host", "vocab", "vocab.json");
    public static string GoldenDir => Path.Combine(RepoRoot, "host", "SpireNetMod.Tests", "TestData", "golden");
    public static string OnnxManifestPath => Path.Combine(RepoRoot, "runs", "coop-multichar-v3-moe8", "onnx", "coop_v3_moe8_u2543.manifest.json");

    private static string FindRepoRoot()
    {
        DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "host", "vocab", "vocab.json")))
            {
                return dir.FullName;
            }
            dir = dir.Parent;
        }
        throw new DirectoryNotFoundException($"Could not locate repo root from {AppContext.BaseDirectory}");
    }
}

public sealed class TokenizerParityTests
{
    private readonly ITestOutputHelper _output;

    public TokenizerParityTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void VocabHashMatchesV01111Pin()
    {
        VocabCatalog vocab = VocabCatalog.Load(TestPaths.VocabPath);
        Assert.Equal(1000058488, vocab.Hash);
    }

    [Fact]
    public void GoldenCorpusMatchesPythonTokenizerBitForBit()
    {
        VocabCatalog vocab = VocabCatalog.Load(TestPaths.VocabPath);
        string indexPath = Path.Combine(TestPaths.GoldenDir, "index.json");
        using JsonDocument indexDoc = JsonDocument.Parse(File.ReadAllText(indexPath));
        JsonElement indexRoot = indexDoc.RootElement;
        TokenizerConfig cfg = TokenizerConfig.FromJson(indexRoot.GetProperty("tokenizer"));
        SpireFrameTokenizer tokenizer = new SpireFrameTokenizer(vocab, cfg);

        Assert.Equal(indexRoot.GetProperty("width").GetInt32(), tokenizer.Width);
        Assert.Equal(indexRoot.GetProperty("history_width").GetInt32(), tokenizer.HistoryWidth);

        int count = 0;
        foreach (JsonElement item in indexRoot.GetProperty("cases").EnumerateArray())
        {
            string name = item.GetProperty("name").GetString()!;
            byte[] payload = File.ReadAllBytes(Path.Combine(TestPaths.GoldenDir, $"{name}.frame.bin"));
            using JsonDocument expDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(TestPaths.GoldenDir, $"{name}.expected.json")));
            JsonElement exp = expDoc.RootElement;

            ObsFrame frame = ObsFrame.Parse(payload);
            SpireSample sample = tokenizer.Encode(frame);
            CollatedBatch batch = tokenizer.Collate(sample);

            int[] expCounts = ReadIntArray(exp.GetProperty("counts"));
            Assert.Equal(expCounts, sample.Counts);
            Assert.Equal(exp.GetProperty("state_key_hex").GetString(), CycleBanState.ComputeStateKeyHex(sample));

            Assert.Equal(exp.GetProperty("m").GetInt32(), batch.M);
            Assert.Equal(exp.GetProperty("ne").GetInt32(), batch.Ne);
            Assert.Equal(exp.GetProperty("t").GetInt32(), batch.T);
            Assert.Equal(exp.GetProperty("a").GetInt32(), batch.A);
            Assert.Equal(exp.GetProperty("nk").GetInt32(), batch.Nk);
            Assert.Equal(exp.GetProperty("nv").GetInt32(), batch.Nv);

            Assert.Equal(Decode<long>(exp, "types_i64_b64"), batch.Types);
            Assert.Equal(Decode<short>(exp, "raw_i16_b64"), batch.Raw);
            Assert.Equal(Decode<long>(exp, "rel_i64_b64"), batch.Rel);
            Assert.Equal(Decode<long>(exp, "dest_i64_b64"), batch.Dest);
            Assert.Equal(Decode<long>(exp, "edges_i64_b64"), batch.Edges);
            Assert.Equal(DecodeBool(exp, "tok_mask_u8_b64"), batch.TokMask);
            Assert.Equal(DecodeBool(exp, "act_mask_u8_b64"), batch.ActMask);
            Assert.Equal(DecodeBool(exp, "kid_mask_u8_b64"), batch.KidMask);
            Assert.Equal(DecodeBool(exp, "var_mask_u8_b64"), batch.VarMask);
            Assert.Equal(Decode<long>(exp, "cond_i64_b64"), batch.Cond);
            Assert.Equal(Decode<short>(exp, "history_i16_b64"), batch.History);
            count++;
        }

        Assert.True(count >= 20);
        _output.WriteLine($"Bit-for-bit tokenizer parity passed on {count} real frames.");
    }

    private static int[] ReadIntArray(JsonElement el)
    {
        int[] arr = new int[el.GetArrayLength()];
        int i = 0;
        foreach (JsonElement x in el.EnumerateArray())
        {
            arr[i++] = x.GetInt32();
        }
        return arr;
    }

    private static T[] Decode<T>(JsonElement obj, string key) where T : unmanaged
    {
        byte[] bytes = Convert.FromBase64String(obj.GetProperty(key).GetString()!);
        return MemoryMarshal.Cast<byte, T>(bytes).ToArray();
    }

    private static bool[] DecodeBool(JsonElement obj, string key)
    {
        byte[] bytes = Convert.FromBase64String(obj.GetProperty(key).GetString()!);
        bool[] outArr = new bool[bytes.Length];
        for (int i = 0; i < bytes.Length; i++)
        {
            outArr[i] = bytes[i] != 0;
        }
        return outArr;
    }
}

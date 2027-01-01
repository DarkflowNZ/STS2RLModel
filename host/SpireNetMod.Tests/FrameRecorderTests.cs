using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using SpireNetMod.Core.Diagnostics;
using SpireNetMod.Core.Schema;
using Xunit;

namespace SpireNetMod.Tests;

public sealed class FrameRecorderTests
{
    private static string CreateTempDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"spirenet-rec-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static byte[] LoadGoldenFrameBytes()
    {
        string dir = AppContext.BaseDirectory;
        for (int i = 0; i < 8; i++)
        {
            string[] candidates =
            {
                Path.Combine(dir, "TestData", "golden"),
                Path.Combine(dir, "SpireNetMod.Tests", "TestData", "golden"),
            };
            foreach (string candidate in candidates)
            {
                if (Directory.Exists(candidate))
                {
                    string? bin = Directory.GetFiles(candidate, "*.bin", SearchOption.AllDirectories)
                        .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase)
                        .FirstOrDefault();
                    if (bin != null)
                    {
                        return File.ReadAllBytes(bin);
                    }
                }
            }
            var parent = Directory.GetParent(dir);
            if (parent == null)
            {
                break;
            }
            dir = parent.FullName;
        }
        throw new FileNotFoundException("No golden .bin frame found under TestData/golden.");
    }

    [Fact]
    public void DisabledRecorder_DoesNotCreateFilesOrCount()
    {
        string root = CreateTempDir();
        try
        {
            using (var recorder = new FrameRecorder(root) { Enabled = false })
            {
                bool accepted = recorder.TryEnqueue(new RecordedFrameEntry
                {
                    Source = "advisor",
                    Seat = 0,
                    DecisionKind = "Combat",
                    FrameBytes = new byte[] { 1, 2, 3, 4 },
                    ChosenAction = 0,
                    ChosenLabel = "Strike",
                    PWin = 0.5f,
                    FightWinProb = 0.8f,
                    LatencyMs = 4.2,
                    ModelName = "test-model",
                });

                Assert.False(accepted);
                Assert.Equal(0, recorder.RecordedCount);
                Assert.Null(recorder.CurrentSessionDir);
            }

            Assert.Empty(Directory.GetFileSystemEntries(root));
        }
        finally
        {
            if (Directory.Exists(root))
            {
                Directory.Delete(root, true);
            }
        }
    }

    [Fact]
    public void EnabledRecorder_WritesBinaryAndJsonl_RoundTripsGoldenFrame()
    {
        string root = CreateTempDir();
        byte[] golden = LoadGoldenFrameBytes();
        ObsFrame parsedOriginal = ObsFrame.Parse(golden);
        string? sessionDir;

        try
        {
            using (var recorder = new FrameRecorder(root) { Enabled = true })
            {
                bool accepted = recorder.TryEnqueue(new RecordedFrameEntry
                {
                    Utc = DateTime.UtcNow,
                    Source = "autoplay",
                    Seat = 0,
                    DecisionKind = "Combat",
                    FrameBytes = golden,
                    ChosenAction = 1,
                    ChosenLabel = "Defend",
                    PWin = 0.62f,
                    FightWinProb = 0.91f,
                    LatencyMs = 5.5,
                    ModelName = "coop_v3_moe8_u1750",
                    TopK = new[]
                    {
                        new RecordedTopAction(1, 0.7f),
                        new RecordedTopAction(0, 0.3f),
                    },
                });
                Assert.True(accepted);
                recorder.Dispose();
                Assert.Equal(1, recorder.RecordedCount);
                sessionDir = recorder.CurrentSessionDir;
            }

            Assert.NotNull(sessionDir);
            string binPath = Path.Combine(sessionDir!, "frames_000.bin");
            string jsonPath = Path.Combine(sessionDir!, "frames_000.jsonl");
            Assert.True(File.Exists(binPath));
            Assert.True(File.Exists(jsonPath));

            var frames = FrameRecorder.ReadBinaryFrames(binPath);
            Assert.Single(frames);
            Assert.Equal(golden, frames[0]);

            ObsFrame parsedRoundTrip = ObsFrame.Parse(frames[0]);
            Assert.Equal(parsedOriginal.VocabHash, parsedRoundTrip.VocabHash);
            Assert.Equal(parsedOriginal.CatalogHash, parsedRoundTrip.CatalogHash);
            Assert.Equal(parsedOriginal.NTables, parsedRoundTrip.NTables);
            Assert.Equal(parsedOriginal.Words.Length, parsedRoundTrip.Words.Length);

            string[] lines = File.ReadAllLines(jsonPath);
            Assert.Single(lines);
            using var doc = JsonDocument.Parse(lines[0]);
            var obj = doc.RootElement;
            Assert.Equal("autoplay", obj.GetProperty("source").GetString());
            Assert.Equal(0, obj.GetProperty("seat").GetInt32());
            Assert.Equal(1, obj.GetProperty("chosen_action").GetInt32());
            Assert.Equal("Defend", obj.GetProperty("chosen_label").GetString());
            Assert.Equal("coop_v3_moe8_u1750", obj.GetProperty("model").GetString());
            Assert.Equal(2, obj.GetProperty("top_k").GetArrayLength());
            Assert.True(obj.GetProperty("pwin").GetSingle() > 0.6f);
        }
        finally
        {
            if (Directory.Exists(root))
            {
                Directory.Delete(root, true);
            }
        }
    }

    [Fact]
    public void EnabledRecorder_RotatesFilesAtMaxFramesPerFile()
    {
        string root = CreateTempDir();
        string? sessionDir;

        try
        {
            using (var recorder = new FrameRecorder(root, maxFramesPerFile: 2) { Enabled = true })
            {
                for (int i = 0; i < 5; i++)
                {
                    bool accepted = recorder.TryEnqueue(new RecordedFrameEntry
                    {
                        Source = "coop_bot",
                        Seat = i % 3,
                        DecisionKind = "Map",
                        FrameBytes = new byte[] { (byte)i, 10, 20 },
                        ChosenAction = i,
                        ChosenLabel = $"node_{i}",
                        PWin = 0.5f,
                        FightWinProb = 0.5f,
                        LatencyMs = 1.0,
                        ModelName = "test",
                    });
                    Assert.True(accepted);
                }
                recorder.Dispose();
                Assert.Equal(5, recorder.RecordedCount);
                sessionDir = recorder.CurrentSessionDir;
            }

            Assert.NotNull(sessionDir);
            Assert.Equal(2, FrameRecorder.ReadBinaryFrames(Path.Combine(sessionDir!, "frames_000.bin")).Count);
            Assert.Equal(2, FrameRecorder.ReadBinaryFrames(Path.Combine(sessionDir!, "frames_001.bin")).Count);
            Assert.Single(FrameRecorder.ReadBinaryFrames(Path.Combine(sessionDir!, "frames_002.bin")));
            Assert.Equal(2, File.ReadAllLines(Path.Combine(sessionDir!, "frames_000.jsonl")).Length);
            Assert.Equal(2, File.ReadAllLines(Path.Combine(sessionDir!, "frames_001.jsonl")).Length);
            Assert.Single(File.ReadAllLines(Path.Combine(sessionDir!, "frames_002.jsonl")));
        }
        finally
        {
            if (Directory.Exists(root))
            {
                Directory.Delete(root, true);
            }
        }
    }

    [Fact]
    public void EnabledRecorder_TracksDropsOnOverflowAndSupportsNoCloneEnqueue()
    {
        string root = CreateTempDir();
        string? sessionDir;

        try
        {
            const int total = 400;
            int recorded;
            int dropped;
            using (var recorder = new FrameRecorder(root, maxFramesPerFile: 1000, queueCapacity: 1) { Enabled = true })
            {
                for (int i = 0; i < total; i++)
                {
                    bool accepted = recorder.TryEnqueue(new RecordedFrameEntry
                    {
                        Source = "autoplay",
                        Seat = 0,
                        DecisionKind = "Combat",
                        FrameBytes = new byte[] { (byte)(i & 0xFF), 1, 2, 3 },
                        ChosenAction = i,
                        ChosenLabel = "Strike",
                        ModelName = "test",
                    }, cloneBuffer: false);
                    Assert.True(accepted);
                }
                recorder.Dispose();
                recorded = recorder.RecordedCount;
                dropped = recorder.DroppedCount;
                sessionDir = recorder.CurrentSessionDir;
            }

            Assert.Equal(total, recorded + dropped);
            Assert.True(recorded > 0);
            Assert.NotNull(sessionDir);
            Assert.Equal(recorded, FrameRecorder.ReadBinaryFrames(Path.Combine(sessionDir!, "frames_000.bin")).Count);
        }
        finally
        {
            if (Directory.Exists(root))
            {
                Directory.Delete(root, true);
            }
        }
    }
}

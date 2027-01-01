using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;

namespace SpireNetMod.Core.Diagnostics;

public readonly record struct RecordedTopAction(
    [property: JsonPropertyName("action")] int Action,
    [property: JsonPropertyName("prob")] float Probability);

public sealed class RecordedFrameEntry
{
    public DateTime Utc { get; init; } = DateTime.UtcNow;
    public string Source { get; init; } = "";
    public int Seat { get; init; }
    public string DecisionKind { get; init; } = "";
    public byte[] FrameBytes { get; init; } = Array.Empty<byte>();
    public int ChosenAction { get; init; }
    public string ChosenLabel { get; init; } = "";
    public float PWin { get; init; }
    public float FightWinProb { get; init; }
    public double LatencyMs { get; init; }
    public string ModelName { get; init; } = "";
    public RecordedTopAction[] TopK { get; init; } = Array.Empty<RecordedTopAction>();
}

internal sealed class RecordedMetadataLine
{
    [JsonPropertyName("index")]
    public int Index { get; init; }

    [JsonPropertyName("utc")]
    public DateTime Utc { get; init; }

    [JsonPropertyName("source")]
    public string Source { get; init; } = "";

    [JsonPropertyName("seat")]
    public int Seat { get; init; }

    [JsonPropertyName("decision_kind")]
    public string DecisionKind { get; init; } = "";

    [JsonPropertyName("chosen_action")]
    public int ChosenAction { get; init; }

    [JsonPropertyName("chosen_label")]
    public string ChosenLabel { get; init; } = "";

    [JsonPropertyName("pwin")]
    public float PWin { get; init; }

    [JsonPropertyName("fight_win_prob")]
    public float FightWinProb { get; init; }

    [JsonPropertyName("latency_ms")]
    public double LatencyMs { get; init; }

    [JsonPropertyName("model")]
    public string ModelName { get; init; } = "";

    [JsonPropertyName("top_k")]
    public RecordedTopAction[] TopK { get; init; } = Array.Empty<RecordedTopAction>();
}

public sealed class FrameRecorder : IDisposable
{
    private static readonly UTF8Encoding Utf8NoBom = new(false);

    private readonly string _recordingsRoot;
    private readonly int _maxFramesPerFile;
    private readonly Channel<RecordedFrameEntry> _channel;
    private readonly Task _writerTask;

    private volatile bool _enabled;
    private int _disposed;
    private int _recordedCount;
    private int _droppedCount;
    private int _writeErrorCount;

    public FrameRecorder(string recordingsRoot, int maxFramesPerFile = 10000, int queueCapacity = 256)
    {
        _recordingsRoot = recordingsRoot;
        _maxFramesPerFile = Math.Max(1, maxFramesPerFile);
        var options = new BoundedChannelOptions(Math.Max(1, queueCapacity))
        {
            SingleReader = true,
            SingleWriter = false,
            FullMode = BoundedChannelFullMode.DropOldest,
        };
        _channel = Channel.CreateBounded<RecordedFrameEntry>(options, _ => Interlocked.Increment(ref _droppedCount));
        _writerTask = Task.Run(WriterLoopAsync);
    }

    public bool Enabled
    {
        get => _enabled;
        set => _enabled = value;
    }

    public int RecordedCount => Volatile.Read(ref _recordedCount);
    public int DroppedCount => Volatile.Read(ref _droppedCount);
    public int WriteErrorCount => Volatile.Read(ref _writeErrorCount);
    public string? CurrentSessionDir { get; private set; }

    public bool TryEnqueue(RecordedFrameEntry entry, bool cloneBuffer = true)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_enabled || entry.FrameBytes == null || entry.FrameBytes.Length == 0)
        {
            return false;
        }

        var queued = cloneBuffer
            ? new RecordedFrameEntry
            {
                Utc = entry.Utc,
                Source = entry.Source,
                Seat = entry.Seat,
                DecisionKind = entry.DecisionKind,
                FrameBytes = entry.FrameBytes.AsSpan().ToArray(),
                ChosenAction = entry.ChosenAction,
                ChosenLabel = entry.ChosenLabel,
                PWin = entry.PWin,
                FightWinProb = entry.FightWinProb,
                LatencyMs = entry.LatencyMs,
                ModelName = entry.ModelName,
                TopK = entry.TopK,
            }
            : entry;

        if (_channel.Writer.TryWrite(queued))
        {
            return true;
        }

        Interlocked.Increment(ref _droppedCount);
        return false;
    }

    private async Task WriterLoopAsync()
    {
        const int FlushBatchSize = 16;
        FileStream? binStream = null;
        StreamWriter? jsonWriter = null;
        int fileIndex = 0;
        int framesInCurrentFile = 0;
        int unflushed = 0;
        var lenBuf = new byte[4];

        try
        {
            await foreach (var entry in _channel.Reader.ReadAllAsync().ConfigureAwait(false))
            {
                try
                {
                    if (CurrentSessionDir == null)
                    {
                        var dirName = $"session-{DateTime.UtcNow:yyyyMMdd-HHmmss}-{Guid.NewGuid().ToString("N")[..6]}";
                        CurrentSessionDir = Path.Combine(_recordingsRoot, dirName);
                        Directory.CreateDirectory(CurrentSessionDir);
                    }

                    if (binStream == null || jsonWriter == null || framesInCurrentFile >= _maxFramesPerFile)
                    {
                        DisposeStreams(ref binStream, ref jsonWriter);
                        string binPath = Path.Combine(CurrentSessionDir, $"frames_{fileIndex:000}.bin");
                        string jsonPath = Path.Combine(CurrentSessionDir, $"frames_{fileIndex:000}.jsonl");
                        binStream = new FileStream(binPath, FileMode.Create, FileAccess.Write, FileShare.Read);
                        jsonWriter = new StreamWriter(new FileStream(jsonPath, FileMode.Create, FileAccess.Write, FileShare.Read), Utf8NoBom);
                        fileIndex++;
                        framesInCurrentFile = 0;
                        unflushed = 0;
                    }

                    BinaryPrimitives.WriteUInt32LittleEndian(lenBuf, (uint)entry.FrameBytes.Length);
                    binStream.Write(lenBuf, 0, lenBuf.Length);
                    binStream.Write(entry.FrameBytes, 0, entry.FrameBytes.Length);

                    int currentIndex = Interlocked.Increment(ref _recordedCount) - 1;
                    var meta = new RecordedMetadataLine
                    {
                        Index = currentIndex,
                        Utc = entry.Utc,
                        Source = entry.Source,
                        Seat = entry.Seat,
                        DecisionKind = entry.DecisionKind,
                        ChosenAction = entry.ChosenAction,
                        ChosenLabel = entry.ChosenLabel,
                        PWin = entry.PWin,
                        FightWinProb = entry.FightWinProb,
                        LatencyMs = entry.LatencyMs,
                        ModelName = entry.ModelName,
                        TopK = entry.TopK,
                    };
                    string jsonLine = JsonSerializer.Serialize(meta);
                    jsonWriter.WriteLine(jsonLine);
                    framesInCurrentFile++;
                    unflushed++;

                    if (unflushed >= FlushBatchSize || _channel.Reader.Count == 0)
                    {
                        binStream.Flush();
                        jsonWriter.Flush();
                        unflushed = 0;
                    }
                }
                catch
                {
                    Interlocked.Increment(ref _writeErrorCount);
                    DisposeStreams(ref binStream, ref jsonWriter);
                    unflushed = 0;
                }
            }
        }
        finally
        {
            DisposeStreams(ref binStream, ref jsonWriter);
        }
    }

    private static void DisposeStreams(ref FileStream? binStream, ref StreamWriter? jsonWriter)
    {
        if (jsonWriter != null)
        {
            try
            {
                jsonWriter.Flush();
                jsonWriter.Dispose();
            }
            catch
            {
            }
            jsonWriter = null;
        }
        if (binStream != null)
        {
            try
            {
                binStream.Flush();
                binStream.Dispose();
            }
            catch
            {
            }
            binStream = null;
        }
    }

    public static List<byte[]> ReadBinaryFrames(string binPath)
    {
        var frames = new List<byte[]>();
        using var fs = new FileStream(binPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        var lenBuf = new byte[4];
        while (true)
        {
            int headerRead = ReadExactOrEof(fs, lenBuf, 0, 4);
            if (headerRead == 0)
            {
                break;
            }
            if (headerRead < 4)
            {
                throw new EndOfStreamException($"Truncated frame header in {binPath}.");
            }
            uint len = BinaryPrimitives.ReadUInt32LittleEndian(lenBuf);
            const uint MaxFrameBytes = 64u * 1024u * 1024u;
            if (len > MaxFrameBytes)
            {
                throw new InvalidDataException($"Corrupt frame length {len} exceeds maximum {MaxFrameBytes} in {binPath}.");
            }
            var payload = new byte[len];
            int bodyRead = ReadExactOrEof(fs, payload, 0, (int)len);
            if (bodyRead < len)
            {
                throw new EndOfStreamException($"Truncated frame payload in {binPath}: expected {len}, got {bodyRead}.");
            }
            frames.Add(payload);
        }
        return frames;
    }

    private static int ReadExactOrEof(Stream stream, byte[] buffer, int offset, int count)
    {
        int total = 0;
        while (total < count)
        {
            int read = stream.Read(buffer, offset + total, count - total);
            if (read == 0)
            {
                break;
            }
            total += read;
        }
        return total;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        _enabled = false;
        _channel.Writer.TryComplete();
        try
        {
            _writerTask.Wait(3000);
        }
        catch
        {
        }
    }
}

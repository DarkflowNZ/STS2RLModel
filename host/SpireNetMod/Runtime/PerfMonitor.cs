using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Text;
using System.Threading;
using MegaCrit.Sts2.Core.Logging;

namespace SpireNetMod.Runtime;

internal static class PerfMonitor
{
    private const string LogPrefix = "[SpireNetMod.Perf]";
    private const long FlushIntervalTicks = 5 * TimeSpan.TicksPerSecond;

    private sealed class Bucket
    {
        public int Count;
        public double SumMs;
        public double MaxMs;
    }

    private static readonly object Gate = new();
    private static readonly Dictionary<string, Bucket> Buckets = new(StringComparer.Ordinal);
    private static long _lastFlushUtcTicks = DateTime.UtcNow.Ticks;
    private static int _lastGc0 = GC.CollectionCount(0);
    private static int _lastGc1 = GC.CollectionCount(1);
    private static int _lastGc2 = GC.CollectionCount(2);

    public static volatile bool Enabled = true;

    public static long Start() => Stopwatch.GetTimestamp();

    public static double ElapsedMs(long startTimestamp) =>
        (Stopwatch.GetTimestamp() - startTimestamp) * 1000.0 / Stopwatch.Frequency;

    public static void Record(string name, double ms, double warnThresholdMs = double.PositiveInfinity)
    {
        if (ms >= warnThresholdMs)
        {
            Log.Warn($"{LogPrefix} Slow {name}: {ms:0.0}ms");
        }

        if (!Enabled)
        {
            return;
        }

        string? summary = null;
        long nowTicks = DateTime.UtcNow.Ticks;
        lock (Gate)
        {
            if (!Buckets.TryGetValue(name, out var bucket))
            {
                bucket = new Bucket();
                Buckets[name] = bucket;
            }
            bucket.Count++;
            bucket.SumMs += ms;
            if (ms > bucket.MaxMs)
            {
                bucket.MaxMs = ms;
            }

            if (nowTicks - _lastFlushUtcTicks >= FlushIntervalTicks)
            {
                summary = BuildSummaryLocked(nowTicks);
            }
        }

        if (summary != null)
        {
            Log.Info(summary);
        }
    }

    private static string BuildSummaryLocked(long nowTicks)
    {
        double windowSec = Math.Max(0.001, (nowTicks - _lastFlushUtcTicks) / (double)TimeSpan.TicksPerSecond);
        _lastFlushUtcTicks = nowTicks;

        int gc0 = GC.CollectionCount(0);
        int gc1 = GC.CollectionCount(1);
        int gc2 = GC.CollectionCount(2);
        int d0 = gc0 - _lastGc0;
        int d1 = gc1 - _lastGc1;
        int d2 = gc2 - _lastGc2;
        _lastGc0 = gc0;
        _lastGc1 = gc1;
        _lastGc2 = gc2;

        var sb = new StringBuilder(256);
        sb.Append(LogPrefix)
          .Append(' ')
          .Append(windowSec.ToString("0.0"))
          .Append("s | GC=")
          .Append(d0).Append('/').Append(d1).Append('/').Append(d2)
          .Append(" Mem=")
          .Append(GC.GetTotalMemory(false) / (1024 * 1024))
          .Append("MB");

        foreach (var kv in Buckets)
        {
            var b = kv.Value;
            if (b.Count == 0)
            {
                continue;
            }
            double avg = b.SumMs / b.Count;
            sb.Append(" | ")
              .Append(kv.Key)
              .Append(": n=").Append(b.Count)
              .Append(" avg=").Append(avg.ToString("0.0"))
              .Append("ms max=").Append(b.MaxMs.ToString("0.0"))
              .Append("ms");
            b.Count = 0;
            b.SumMs = 0;
            b.MaxMs = 0;
        }

        return sb.ToString();
    }
}

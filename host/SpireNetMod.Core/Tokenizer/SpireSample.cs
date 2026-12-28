using System;

namespace SpireNetMod.Core.Tokenizer;

public sealed class SpireSample
{
    public sbyte[] Types { get; }
    public short[] Raw { get; }
    public short[] Rel { get; }
    public short[] Edges { get; }
    public short[] Cond { get; }
    public int[] Counts { get; }
    public short[] History { get; }
    public int Width { get; }

    public int NTok => Counts[0];
    public int NKid => Counts[1];
    public int NVar => Counts[2];
    public int NActions => Counts[3];
    public int M => Types.Length;
    public int NEdges => Edges.Length / 3;

    public SpireSample(
        sbyte[] types,
        short[] raw,
        short[] rel,
        short[] edges,
        short[] cond,
        int[] counts,
        short[] history,
        int width)
    {
        Types = types;
        Raw = raw;
        Rel = rel;
        Edges = edges;
        Cond = cond;
        Counts = counts;
        History = history;
        Width = width;
    }
}

public sealed class CollatedBatch
{
    public long[] Types { get; }
    public short[] Raw { get; }
    public long[] Rel { get; }
    public long[] Dest { get; }
    public long[] Edges { get; }
    public bool[] TokMask { get; }
    public bool[] ActMask { get; }
    public bool[] KidMask { get; }
    public bool[] VarMask { get; }
    public long[] Cond { get; }
    public short[] History { get; }

    public int M { get; }
    public int Width { get; }
    public int Ne { get; }
    public int T { get; }
    public int A { get; }
    public int Nk { get; }
    public int Nv { get; }
    public int HistoryWidth { get; }

    public CollatedBatch(
        long[] types,
        short[] raw,
        long[] rel,
        long[] dest,
        long[] edges,
        bool[] tokMask,
        bool[] actMask,
        bool[] kidMask,
        bool[] varMask,
        long[] cond,
        short[] history,
        int m,
        int width,
        int ne,
        int t,
        int a,
        int nk,
        int nv,
        int historyWidth)
    {
        Types = types;
        Raw = raw;
        Rel = rel;
        Dest = dest;
        Edges = edges;
        TokMask = tokMask;
        ActMask = actMask;
        KidMask = kidMask;
        VarMask = varMask;
        Cond = cond;
        History = history;
        M = m;
        Width = width;
        Ne = ne;
        T = t;
        A = a;
        Nk = nk;
        Nv = nv;
        HistoryWidth = historyWidth;
    }
}

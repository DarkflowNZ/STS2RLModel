using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.InteropServices;

namespace SpireNetMod.Core.Schema;

public sealed class ObsTable
{
    public readonly int[] Data;
    public readonly int Rows;
    public readonly int Cols;

    public ObsTable(int[] data, int rows, int cols)
    {
        Data = data;
        Rows = rows;
        Cols = cols;
    }

    public int this[int row, int col] => Data[row * Cols + col];

    public static ObsTable Empty(int cols) => new ObsTable(Array.Empty<int>(), 0, cols);
}

public sealed class ObsFrame
{
    public int[] Words { get; }
    public int VocabHash => Words[H.VocabHash];
    public int CatalogHash => Words[H.CatalogHash];
    public int EpisodeId => Words[H.EpisodeId];
    public int StepId => Words[H.StepId];
    public int NTables => Words[H.NTables];
    public int Flags => Words[H.Flags];
    public int AutoSteps => Words[H.AutoSteps];
    public MsgType MsgType => (MsgType)Words[H.MsgType];
    public bool IsObs => MsgType == MsgType.Obs;
    public bool IsTerminal => MsgType == MsgType.Terminal;
    public int[] Glob { get; }
    public ObsTable?[] Tables { get; }
    public ObsTable? Forecast { get; }
    public ObsTable? Turn { get; }
    public ObsTable? Foe { get; }
    public ObsTable? Route { get; }
    public ObsTable? StructRef { get; }
    public ObsTable? PubRun { get; }
    public ObsTable? PubCardMeta { get; }
    public ObsTable? PubFoePassive { get; }
    public ObsTable? PubCardRowExtra { get; }
    public ObsTable? PubMapNodeOdds { get; }
    public ObsTable? PubParentMenu { get; }
    public bool HasHiddenDraw { get; }

    private ObsFrame(
        int[] words,
        int[] glob,
        ObsTable?[] tables,
        ObsTable? forecast,
        ObsTable? turn,
        ObsTable? foe,
        ObsTable? route,
        ObsTable? structRef,
        ObsTable? pubRun,
        ObsTable? pubCardMeta,
        ObsTable? pubFoePassive,
        ObsTable? pubCardRowExtra,
        ObsTable? pubMapNodeOdds,
        ObsTable? pubParentMenu,
        bool hasHiddenDraw)
    {
        Words = words;
        Glob = glob;
        Tables = tables;
        Forecast = forecast;
        Turn = turn;
        Foe = foe;
        Route = route;
        StructRef = structRef;
        PubRun = pubRun;
        PubCardMeta = pubCardMeta;
        PubFoePassive = pubFoePassive;
        PubCardRowExtra = pubCardRowExtra;
        PubMapNodeOdds = pubMapNodeOdds;
        PubParentMenu = pubParentMenu;
        HasHiddenDraw = hasHiddenDraw;
    }

    public ObsTable Table(int tableId)
    {
        ObsTable? t = Tables[tableId];
        if (t == null)
        {
            throw new InvalidOperationException($"Table {tableId} is elided; call ResolveElided first.");
        }
        return t;
    }

    public void ResolveElided(ObsFrame? prev)
    {
        for (int t = 0; t < ObsSchemaV1.NTables; t++)
        {
            if (Tables[t] != null)
            {
                continue;
            }
            if (prev == null || prev.Tables[t] == null)
            {
                throw new InvalidOperationException($"Cannot resolve elided table {t} without previous frame.");
            }
            Tables[t] = prev.Tables[t];
        }
    }

    public static ObsFrame Parse(ReadOnlySpan<byte> payload)
    {
        if (payload.Length < ObsSchemaV1.DataOffset || (payload.Length & 3) != 0)
        {
            throw new InvalidDataException($"Invalid frame byte length: {payload.Length}");
        }

        int wordCount = payload.Length / 4;
        int[] words = new int[wordCount];
        if (BitConverter.IsLittleEndian)
        {
            MemoryMarshal.Cast<byte, int>(payload).CopyTo(words);
        }
        else
        {
            for (int i = 0; i < wordCount; i++)
            {
                words[i] = BinaryPrimitives.ReadInt32LittleEndian(payload.Slice(i * 4, 4));
            }
        }

        if (words[H.Magic] != ObsSchemaV1.FrameMagic)
        {
            throw new InvalidDataException($"Bad frame magic: 0x{words[H.Magic]:X8}");
        }
        if (words[H.SchemaVersion] != ObsSchemaV1.SchemaVersion)
        {
            throw new InvalidDataException($"Unsupported schema version: {words[H.SchemaVersion]}");
        }
        if (words[H.FrameBytes] != payload.Length)
        {
            throw new InvalidDataException($"Header frame_bytes {words[H.FrameBytes]} != {payload.Length}");
        }
        if (words[H.GlobalLen] != ObsSchemaV1.GlobalLen)
        {
            throw new InvalidDataException($"Unexpected global_len: {words[H.GlobalLen]}");
        }

        MsgType msgType = (MsgType)words[H.MsgType];
        if (msgType != MsgType.Obs && msgType != MsgType.Terminal)
        {
            throw new InvalidDataException($"Unsupported msg_type: {(int)msgType}");
        }

        int[] glob = new int[ObsSchemaV1.GlobalLen];
        Array.Copy(words, ObsSchemaV1.HeaderLen, glob, 0, ObsSchemaV1.GlobalLen);

        int dirStartWord = ObsSchemaV1.DirOffset / 4;
        int expectByte = ObsSchemaV1.DataOffset;
        bool elidedOk = (words[H.Flags] & (int)FrameFlag.Elided) != 0;
        ObsTable?[] tables = new ObsTable?[ObsSchemaV1.NTables];

        for (int t = 0; t < ObsSchemaV1.NTables; t++)
        {
            int d = dirStartWord + t * ObsSchemaV1.DirStride;
            int tid = words[d];
            int nRows = words[d + 1];
            int nCols = words[d + 2];
            int byteOff = words[d + 3];
            if (tid != t)
            {
                throw new InvalidDataException($"Directory entry {t} has table_id {tid}");
            }
            if (nCols != ObsSchemaV1.NCols[t])
            {
                throw new InvalidDataException($"Table {t} n_cols {nCols} != {ObsSchemaV1.NCols[t]}");
            }
            if (nRows == -1)
            {
                if (!elidedOk || byteOff != 0)
                {
                    throw new InvalidDataException($"Invalid elided entry for table {t}");
                }
                tables[t] = null;
                continue;
            }
            if (nRows < 0 || nRows > ObsSchemaV1.MaxRows[t])
            {
                throw new InvalidDataException($"Table {t} n_rows {nRows} out of range");
            }
            if (byteOff != expectByte)
            {
                throw new InvalidDataException($"Table {t} byte_offset {byteOff} != {expectByte}");
            }
            int dataLen = nRows * nCols;
            int[] data = dataLen == 0 ? Array.Empty<int>() : new int[dataLen];
            if (dataLen > 0)
            {
                Array.Copy(words, byteOff / 4, data, 0, dataLen);
            }
            tables[t] = new ObsTable(data, nRows, nCols);
            expectByte += dataLen * 4;
        }

        ObsTable? forecast = null;
        ObsTable? turn = null;
        ObsTable? foe = null;
        ObsTable? route = null;
        ObsTable? structRef = null;
        ObsTable? pubRun = null;
        ObsTable? pubCardMeta = null;
        ObsTable? pubFoePassive = null;
        ObsTable? pubCardRowExtra = null;
        ObsTable? pubMapNodeOdds = null;
        ObsTable? pubParentMenu = null;
        bool hasHidden = false;

        int nTables = words[H.NTables];
        int rem = nTables - ObsSchemaV1.NTables;
        int curByte = expectByte;

        for (int i = 0; i < rem; i++)
        {
            if (curByte + ObsSchemaV1.DirStride * 4 > payload.Length)
            {
                throw new InvalidDataException($"Truncated trailer directory at byte {curByte}");
            }
            int d = curByte / 4;
            int tid = words[d];
            int nRows = words[d + 1];
            int nCols = words[d + 2];
            int byteOff = words[d + 3];
            int expectDataByte = curByte + ObsSchemaV1.DirStride * 4;
            if (byteOff != expectDataByte)
            {
                throw new InvalidDataException($"Trailer table {tid} byte_offset {byteOff} != {expectDataByte}");
            }
            if (nRows < 0)
            {
                throw new InvalidDataException($"Trailer table {tid} has negative n_rows {nRows}");
            }
            int dataLen = nRows * nCols;
            if (expectDataByte + dataLen * 4 > payload.Length)
            {
                throw new InvalidDataException($"Trailer table {tid} extends past frame end");
            }

            ObsTable ReadTrailer()
            {
                int[] data = dataLen == 0 ? Array.Empty<int>() : new int[dataLen];
                if (dataLen > 0)
                {
                    Array.Copy(words, expectDataByte / 4, data, 0, dataLen);
                }
                return new ObsTable(data, nRows, nCols);
            }

            if (tid == ObsSchemaV1.ForecastTable && nCols == ObsSchemaV1.ForecastNCols)
            {
                forecast = ReadTrailer();
            }
            else if (tid == ObsSchemaV1.TurnTable && nCols == ObsSchemaV1.TurnNCols)
            {
                turn = ReadTrailer();
            }
            else if (tid == ObsSchemaV1.FoeTable && nCols == ObsSchemaV1.FoeNCols)
            {
                foe = ReadTrailer();
            }
            else if (tid == ObsSchemaV1.RouteTable && nCols == ObsSchemaV1.RouteNCols)
            {
                route = ReadTrailer();
            }
            else if (tid == ObsSchemaV1.StructRefTable && nCols == ObsSchemaV1.StructRefNCols)
            {
                structRef = ReadTrailer();
            }
            else if (tid == ObsSchemaV1.HDrawTable && nCols == ObsSchemaV1.HDrawNCols)
            {
                hasHidden = true;
            }
            else if (tid == ObsSchemaV1.PubRunTable && nCols == ObsSchemaV1.PubRunNCols)
            {
                pubRun = ReadTrailer();
            }
            else if (tid == ObsSchemaV1.PubCardMetaTable && nCols == ObsSchemaV1.PubCardMetaNCols)
            {
                pubCardMeta = ReadTrailer();
            }
            else if (tid == ObsSchemaV1.PubFoePassiveTable && nCols == ObsSchemaV1.PubFoePassiveNCols)
            {
                pubFoePassive = ReadTrailer();
            }
            else if (tid == ObsSchemaV1.PubCardRowExtraTable && nCols == ObsSchemaV1.PubCardRowExtraNCols)
            {
                pubCardRowExtra = ReadTrailer();
            }
            else if (tid == ObsSchemaV1.PubMapNodeOddsTable && nCols == ObsSchemaV1.PubMapNodeOddsNCols)
            {
                pubMapNodeOdds = ReadTrailer();
            }
            else if (tid == ObsSchemaV1.PubParentMenuTable && nCols == ObsSchemaV1.PubParentMenuNCols)
            {
                pubParentMenu = ReadTrailer();
            }
            else
            {
                throw new InvalidDataException($"Unknown trailer table {tid} (n_cols={nCols})");
            }

            curByte = expectDataByte + dataLen * 4;
        }

        if (curByte != payload.Length)
        {
            throw new InvalidDataException($"Frame data ends at {curByte}, expected {payload.Length}");
        }

        return new ObsFrame(
            words,
            glob,
            tables,
            forecast,
            turn,
            foe,
            route,
            structRef,
            pubRun,
            pubCardMeta,
            pubFoePassive,
            pubCardRowExtra,
            pubMapNodeOdds,
            pubParentMenu,
            hasHidden);
    }
}

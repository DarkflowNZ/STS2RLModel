using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using SpireNetMod.Core.Schema;
using SpireNetMod.Core.Tokenizer;

namespace SpireNetMod.Core.Inference;

public sealed class OnnxInferenceBackend : ISpireInferenceBackend
{
    private static readonly string[] InputNames =
    {
        "types", "raw", "rel", "dest", "edges",
        "tok_mask", "act_mask", "kid_mask", "var_mask", "cond", "history",
    };

    private static readonly string[] OutputNamesWithFightWin =
    {
        "logits", "value", "pwin_logit", "fight_win_logit",
    };

    private static readonly string[] OutputNamesBase =
    {
        "logits", "value", "pwin_logit",
    };

    private readonly InferenceSession _session;
    private readonly RunOptions _runOptions;
    private readonly string[] _outputNames;
    private readonly bool _hasFightWinLogit;
    private readonly object _lock = new object();
    private bool _disposed;

    public ModelManifest Manifest { get; }

    public OnnxInferenceBackend(
        string manifestPath,
        VocabCatalog vocab,
        TokenLayout layout,
        int? expectedCatalogHash = null,
        int intraOpThreads = 1,
        ModelManifest? preloadedManifest = null)
    {
        Manifest = preloadedManifest ?? ModelManifest.Load(manifestPath);

        if (Manifest.VocabHash != vocab.Hash)
        {
            throw new InvalidOperationException(
                $"Model vocab_hash {Manifest.VocabHash} does not match loaded vocab hash {vocab.Hash}.");
        }
        if (expectedCatalogHash.HasValue && Manifest.CatalogHash != expectedCatalogHash.Value)
        {
            throw new InvalidOperationException(
                $"Model catalog_hash {Manifest.CatalogHash} does not match expected catalog hash {expectedCatalogHash.Value}.");
        }
        if (Manifest.Width != layout.Width)
        {
            throw new InvalidOperationException(
                $"Model width {Manifest.Width} does not match tokenizer width {layout.Width}.");
        }
        if (Manifest.HistoryWidth != layout.HistoryWidth)
        {
            throw new InvalidOperationException(
                $"Model history_width {Manifest.HistoryWidth} does not match tokenizer history_width {layout.HistoryWidth}.");
        }

        if (Manifest.InputNames != null && Manifest.InputNames.Contains("ban_card_ids", StringComparer.Ordinal))
        {
            throw new NotSupportedException("ONNX model requires unsupported input 'ban_card_ids'.");
        }
        string onnxPath = Manifest.ResolveOnnxPath(manifestPath);
        using SessionOptions opts = new SessionOptions
        {
            IntraOpNumThreads = Math.Max(1, intraOpThreads),
            InterOpNumThreads = 1,
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
        };
        opts.AddSessionConfigEntry("session.intra_op.allow_spinning", "0");
        _session = new InferenceSession(onnxPath, opts);
        _runOptions = new RunOptions();
        _hasFightWinLogit = _session.OutputMetadata.ContainsKey("fight_win_logit");
        _outputNames = _hasFightWinLogit ? OutputNamesWithFightWin : OutputNamesBase;
    }

    public InferenceResult Infer(
        CollatedBatch batch,
        int nActions,
        IReadOnlyCollection<int>? bannedActions = null,
        float temperature = 0f,
        int topK = 3,
        Random? rng = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        OrtValue[] inputs = new OrtValue[11];
        try
        {
            inputs[0] = OrtValue.CreateTensorValueFromMemory(batch.Types, new long[] { batch.M });
            inputs[1] = OrtValue.CreateTensorValueFromMemory(batch.Raw, new long[] { batch.M, batch.Width });
            inputs[2] = OrtValue.CreateTensorValueFromMemory(batch.Rel, new long[] { batch.M, 3 });
            inputs[3] = OrtValue.CreateTensorValueFromMemory(batch.Dest, new long[] { batch.M });
            inputs[4] = OrtValue.CreateTensorValueFromMemory(batch.Edges, new long[] { batch.Ne, 3 });
            inputs[5] = OrtValue.CreateTensorValueFromMemory(batch.TokMask, new long[] { 1, batch.T });
            inputs[6] = OrtValue.CreateTensorValueFromMemory(batch.ActMask, new long[] { 1, batch.A });
            inputs[7] = OrtValue.CreateTensorValueFromMemory(batch.KidMask, new long[] { batch.Nk });
            inputs[8] = OrtValue.CreateTensorValueFromMemory(batch.VarMask, new long[] { batch.Nv });
            inputs[9] = OrtValue.CreateTensorValueFromMemory(batch.Cond, new long[] { 1, 6 });
            inputs[10] = OrtValue.CreateTensorValueFromMemory(batch.History, new long[] { 1, batch.HistoryWidth });

            long t0 = Stopwatch.GetTimestamp();
            float[] logits;
            float value;
            float pWinLogit;
            float fightWinLogit;

            lock (_lock)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                using IDisposableReadOnlyCollection<OrtValue> outputs = _session.Run(_runOptions, InputNames, inputs, _outputNames);
                logits = outputs[0].GetTensorDataAsSpan<float>().ToArray();
                value = outputs[1].GetTensorDataAsSpan<float>()[0];
                pWinLogit = outputs[2].GetTensorDataAsSpan<float>()[0];
                fightWinLogit = _hasFightWinLogit ? outputs[3].GetTensorDataAsSpan<float>()[0] : 0f;
            }

            double latencyMs = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
            (int chosen, float[] probs, ActionCandidate[] top) = ActionSampler.Select(
                logits,
                nActions,
                bannedActions,
                temperature,
                topK,
                rng);

            return new InferenceResult(
                logits,
                probs,
                chosen,
                top,
                value,
                pWinLogit,
                ActionSampler.Sigmoid(pWinLogit),
                fightWinLogit,
                ActionSampler.Sigmoid(fightWinLogit),
                latencyMs);
        }
        finally
        {
            for (int i = 0; i < inputs.Length; i++)
            {
                inputs[i]?.Dispose();
            }
        }
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            _runOptions.Dispose();
            _session.Dispose();
        }
    }
}

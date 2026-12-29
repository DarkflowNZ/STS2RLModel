using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SpireNetMod.Core.Schema;
using SpireNetMod.Core.Tokenizer;

namespace SpireNetMod.Core.Inference;

public sealed class OnnxInferenceBackend : ISpireInferenceBackend
{
    private readonly InferenceSession _session;
    private readonly object _lock = new object();
    private bool _disposed;

    public ModelManifest Manifest { get; }

    public OnnxInferenceBackend(
        string manifestPath,
        VocabCatalog vocab,
        TokenLayout layout,
        int? expectedCatalogHash = null,
        int intraOpThreads = 1)
    {
        Manifest = ModelManifest.Load(manifestPath);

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
        _session = new InferenceSession(onnxPath, opts);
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

        var inputs = new List<NamedOnnxValue>(11)
        {
            NamedOnnxValue.CreateFromTensor("types", new DenseTensor<long>(batch.Types, new[] { batch.M })),
            NamedOnnxValue.CreateFromTensor("raw", new DenseTensor<short>(batch.Raw, new[] { batch.M, batch.Width })),
            NamedOnnxValue.CreateFromTensor("rel", new DenseTensor<long>(batch.Rel, new[] { batch.M, 3 })),
            NamedOnnxValue.CreateFromTensor("dest", new DenseTensor<long>(batch.Dest, new[] { batch.M })),
            NamedOnnxValue.CreateFromTensor("edges", new DenseTensor<long>(batch.Edges, new[] { batch.Ne, 3 })),
            NamedOnnxValue.CreateFromTensor("tok_mask", new DenseTensor<bool>(batch.TokMask, new[] { 1, batch.T })),
            NamedOnnxValue.CreateFromTensor("act_mask", new DenseTensor<bool>(batch.ActMask, new[] { 1, batch.A })),
            NamedOnnxValue.CreateFromTensor("kid_mask", new DenseTensor<bool>(batch.KidMask, new[] { batch.Nk })),
            NamedOnnxValue.CreateFromTensor("var_mask", new DenseTensor<bool>(batch.VarMask, new[] { batch.Nv })),
            NamedOnnxValue.CreateFromTensor("cond", new DenseTensor<long>(batch.Cond, new[] { 1, 6 })),
            NamedOnnxValue.CreateFromTensor("history", new DenseTensor<short>(batch.History, new[] { 1, batch.HistoryWidth })),
        };

        long t0 = Stopwatch.GetTimestamp();
        float[] logits;
        float value;
        float pWinLogit;
        float fightWinLogit;

        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> outputs = _session.Run(inputs);
            logits = outputs.First(o => o.Name == "logits").AsEnumerable<float>().ToArray();
            value = outputs.First(o => o.Name == "value").AsEnumerable<float>().First();
            pWinLogit = outputs.First(o => o.Name == "pwin_logit").AsEnumerable<float>().First();
            DisposableNamedOnnxValue? fw = outputs.FirstOrDefault(o => o.Name == "fight_win_logit");
            fightWinLogit = fw != null ? fw.AsEnumerable<float>().First() : 0f;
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

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            _session.Dispose();
        }
    }
}

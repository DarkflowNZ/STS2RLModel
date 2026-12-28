using System;
using System.Collections.Generic;
using SpireNetMod.Core.Tokenizer;

namespace SpireNetMod.Core.Inference;

public interface ISpireInferenceBackend : IDisposable
{
    ModelManifest Manifest { get; }

    InferenceResult Infer(
        CollatedBatch batch,
        int nActions,
        IReadOnlyCollection<int>? bannedActions = null,
        float temperature = 0f,
        int topK = 3,
        Random? rng = null);
}

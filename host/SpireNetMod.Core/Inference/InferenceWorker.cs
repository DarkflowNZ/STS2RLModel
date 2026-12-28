using System;
using System.Collections.Generic;
using System.Threading;
using SpireNetMod.Core.Tokenizer;

namespace SpireNetMod.Core.Inference;

public sealed class InferenceWorker : IDisposable
{
    private sealed class WorkItem
    {
        public long Generation;
        public CollatedBatch Batch = null!;
        public int NActions;
        public IReadOnlyCollection<int>? BannedActions;
        public float Temperature;
        public int TopK;
        public Action<long, InferenceResult?, Exception?> Callback = null!;
    }

    private readonly ISpireInferenceBackend _backend;
    private readonly object _gate = new object();
    private readonly AutoResetEvent _signal = new AutoResetEvent(false);
    private readonly Thread _thread;
    private WorkItem? _pending;
    private bool _stopping;
    private bool _disposed;

    public long DroppedCount { get; private set; }

    public InferenceWorker(ISpireInferenceBackend backend)
    {
        _backend = backend;
        _thread = new Thread(RunLoop)
        {
            IsBackground = true,
            Name = "SpireNetInferenceWorker",
        };
        _thread.Start();
    }

    public void Submit(
        long generation,
        CollatedBatch batch,
        int nActions,
        IReadOnlyCollection<int>? bannedActions,
        Action<long, InferenceResult?, Exception?> callback,
        float temperature = 0f,
        int topK = 3)
    {
        lock (_gate)
        {
            if (_stopping || _disposed)
            {
                return;
            }
            if (_pending != null)
            {
                DroppedCount++;
            }
            _pending = new WorkItem
            {
                Generation = generation,
                Batch = batch,
                NActions = nActions,
                BannedActions = bannedActions,
                Temperature = temperature,
                TopK = topK,
                Callback = callback,
            };
        }
        _signal.Set();
    }

    private void RunLoop()
    {
        while (true)
        {
            _signal.WaitOne();
            WorkItem? item;
            lock (_gate)
            {
                item = _pending;
                _pending = null;
                if (item == null)
                {
                    if (_stopping)
                    {
                        return;
                    }
                    continue;
                }
            }

            InferenceResult? result = null;
            Exception? error = null;
            try
            {
                result = _backend.Infer(
                    item.Batch,
                    item.NActions,
                    item.BannedActions,
                    item.Temperature,
                    item.TopK);
            }
            catch (Exception ex)
            {
                error = ex;
            }

            item.Callback(item.Generation, result, error);
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }
            _stopping = true;
            _pending = null;
        }
        _signal.Set();
        _thread.Join(2000);
        lock (_gate)
        {
            _disposed = true;
        }
        _signal.Dispose();
    }
}

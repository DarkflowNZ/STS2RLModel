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
    private readonly Dictionary<string, WorkItem> _pendingBySource = new Dictionary<string, WorkItem>(StringComparer.Ordinal);
    private readonly Queue<string> _readyOrder = new Queue<string>();
    private bool _stopping;
    private bool _disposed;
    private long _droppedCount;

    public long DroppedCount => Interlocked.Read(ref _droppedCount);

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
        int topK = 3,
        string sourceKey = "default")
    {
        string key = string.IsNullOrEmpty(sourceKey) ? "default" : sourceKey;
        WorkItem? dropped = null;
        bool reject = false;
        lock (_gate)
        {
            if (_stopping || _disposed)
            {
                reject = true;
            }
            else
            {
                if (_pendingBySource.TryGetValue(key, out WorkItem? existing))
                {
                    dropped = existing;
                    Interlocked.Increment(ref _droppedCount);
                }
                else
                {
                    _readyOrder.Enqueue(key);
                }
                _pendingBySource[key] = new WorkItem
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
        }
        if (reject)
        {
            callback(generation, null, null);
            return;
        }
        if (dropped != null)
        {
            dropped.Callback(dropped.Generation, null, null);
        }
        try
        {
            _signal.Set();
        }
        catch (ObjectDisposedException)
        {
        }
    }

    private void RunLoop()
    {
        while (true)
        {
            WorkItem? item = null;
            bool shouldWait = false;
            lock (_gate)
            {
                while (_readyOrder.Count > 0)
                {
                    string key = _readyOrder.Dequeue();
                    if (_pendingBySource.Remove(key, out WorkItem? next))
                    {
                        item = next;
                        break;
                    }
                }
                if (item == null)
                {
                    if (_stopping)
                    {
                        return;
                    }
                    shouldWait = true;
                }
            }

            if (shouldWait)
            {
                try
                {
                    _signal.WaitOne();
                }
                catch (ObjectDisposedException)
                {
                    return;
                }
                continue;
            }

            InferenceResult? result = null;
            Exception? error = null;
            try
            {
                result = _backend.Infer(
                    item!.Batch,
                    item.NActions,
                    item.BannedActions,
                    item.Temperature,
                    item.TopK);
            }
            catch (Exception ex)
            {
                error = ex;
            }

            item!.Callback(item.Generation, result, error);
        }
    }

    public void Dispose()
    {
        List<WorkItem>? dropped = null;
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }
            _stopping = true;
            if (_pendingBySource.Count > 0)
            {
                dropped = new List<WorkItem>(_pendingBySource.Values);
                _pendingBySource.Clear();
            }
            _readyOrder.Clear();
        }
        if (dropped != null)
        {
            for (int i = 0; i < dropped.Count; i++)
            {
                dropped[i].Callback(dropped[i].Generation, null, null);
            }
        }
        try
        {
            _signal.Set();
        }
        catch (ObjectDisposedException)
        {
        }
        bool joined = _thread.Join(2000);
        lock (_gate)
        {
            _disposed = true;
        }
        if (joined)
        {
            _signal.Dispose();
        }
    }
}

using System;
using System.Threading;

namespace SpireNetMod.Execution;

internal sealed class ActionExecutionGate
{
    public static ActionExecutionGate Shared { get; } = new();

    private int _held;
    private string? _inFlight;

    public bool IsHeld => Volatile.Read(ref _held) != 0;
    public string? InFlightAction => Volatile.Read(ref _inFlight);

    public bool TryAcquire(string actionName, out Lease? lease)
    {
        if (Interlocked.CompareExchange(ref _held, 1, 0) != 0)
        {
            lease = null;
            return false;
        }
        Volatile.Write(ref _inFlight, actionName);
        lease = new Lease(this);
        return true;
    }

    private void Release()
    {
        Volatile.Write(ref _inFlight, null);
        Volatile.Write(ref _held, 0);
    }

    internal sealed class Lease : IDisposable
    {
        private ActionExecutionGate? _gate;

        internal Lease(ActionExecutionGate gate)
        {
            _gate = gate;
        }

        public void Release()
        {
            Interlocked.Exchange(ref _gate, null)?.Release();
        }

        public void Dispose() => Release();
    }
}

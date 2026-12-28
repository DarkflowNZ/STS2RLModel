using System;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Nodes;
using Environment = System.Environment;

namespace SpireNetMod.Runtime;

internal static class GameThread
{
    private const string LogPrefix = "[SpireNetMod.GameThread]";

    private static readonly object Gate = new();
    private static volatile SynchronizationContext? _syncContext;
    private static volatile int _threadId;
    private static Task? _pendingFrameWait;

    public static void Initialize()
    {
        lock (Gate)
        {
            _threadId = Environment.CurrentManagedThreadId;
            _syncContext = SynchronizationContext.Current;
            if (_syncContext == null)
            {
                Log.Error($"{LogPrefix} Failed to capture SynchronizationContext.");
                return;
            }
            Log.Info($"{LogPrefix} Captured game thread context on managed thread {_threadId}");
        }
    }

    public static bool IsCurrentThread => Environment.CurrentManagedThreadId == _threadId;

    public static Task<T> InvokeAsync<T>(Func<T> action)
    {
        if (_syncContext == null)
        {
            throw new InvalidOperationException("Game thread context has not been initialized.");
        }

        if (Environment.CurrentManagedThreadId == _threadId)
        {
            return Task.FromResult(action());
        }

        var tcs = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);
        _syncContext.Post(_ =>
        {
            try
            {
                tcs.TrySetResult(action());
            }
            catch (Exception ex)
            {
                tcs.TrySetException(ex);
            }
        }, null);
        return tcs.Task;
    }

    public static Task InvokeAsync(Action action)
    {
        return InvokeAsync(() =>
        {
            action();
            return true;
        });
    }

    public static Task InvokeAsync(Func<Task> action)
    {
        return InvokeAsync(async () =>
        {
            await action();
            return true;
        });
    }

    public static Task<T> InvokeAsync<T>(Func<Task<T>> action)
    {
        if (_syncContext == null)
        {
            throw new InvalidOperationException("Game thread context has not been initialized.");
        }

        if (Environment.CurrentManagedThreadId == _threadId)
        {
            return action();
        }

        var tcs = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);
        _syncContext.Post(_ => _ = InvokeAsyncCore(action, tcs), null);
        return tcs.Task;
    }

    private static async Task InvokeAsyncCore<T>(Func<Task<T>> action, TaskCompletionSource<T> tcs)
    {
        try
        {
            var result = await action().ConfigureAwait(false);
            tcs.TrySetResult(result);
        }
        catch (Exception ex)
        {
            tcs.TrySetException(ex);
        }
    }

    public static Task WaitForNextFrameAsync()
    {
        if (_syncContext == null)
        {
            return Task.Delay(16);
        }

        if (Environment.CurrentManagedThreadId == _threadId)
        {
            return WaitForNextFrameCoreAsync();
        }

        return InvokeAsync(WaitForNextFrameCoreAsync);
    }

    public static async Task<bool> WaitForGameTaskAsync(Task task, TimeSpan timeout)
    {
        if (task.IsCompleted)
        {
            return true;
        }
        if (timeout <= TimeSpan.Zero)
        {
            return false;
        }

        using var cts = new CancellationTokenSource(timeout);
        var delay = Task.Delay(Timeout.InfiniteTimeSpan, cts.Token);
        var completed = await Task.WhenAny(task, delay);
        if (completed == task)
        {
            cts.Cancel();
            return true;
        }
        return false;
    }

    private static async Task WaitForNextFrameCoreAsync()
    {
        var game = NGame.Instance;
        if (game == null || !GodotObject.IsInstanceValid(game))
        {
            await Task.Delay(16);
            return;
        }

        var tree = game.GetTree();
        if (tree == null || !GodotObject.IsInstanceValid(tree))
        {
            await Task.Delay(16);
            return;
        }

        if (_pendingFrameWait == null || _pendingFrameWait.IsCompleted)
        {
            var pending = AwaitProcessFrame(game, tree);
            _ = pending.ContinueWith(
                static t => _ = t.Exception,
                CancellationToken.None,
                TaskContinuationOptions.OnlyOnFaulted | TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default);
            _pendingFrameWait = pending;
        }

        var frame = _pendingFrameWait;
        using var delayCts = new CancellationTokenSource();
        var delay = Task.Delay(50, delayCts.Token);
        var completed = await Task.WhenAny(frame, delay);
        if (completed == frame)
        {
            delayCts.Cancel();
        }

        if (frame.IsCompleted && ReferenceEquals(_pendingFrameWait, frame))
        {
            _pendingFrameWait = null;
        }

        if (completed != frame)
        {
            return;
        }

        await frame;
    }

    private static async Task AwaitProcessFrame(NGame game, SceneTree tree)
    {
        await game.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
    }
}

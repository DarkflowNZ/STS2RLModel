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
    private static SceneTree? _hookedTree;
    private static TaskCompletionSource<bool>? _nextFrameTcs;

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

        if (!ReferenceEquals(_hookedTree, tree))
        {
            if (_hookedTree != null && GodotObject.IsInstanceValid(_hookedTree))
            {
                _hookedTree.ProcessFrame -= OnProcessFrame;
            }
            _hookedTree = tree;
            tree.ProcessFrame += OnProcessFrame;
        }

        var tcs = _nextFrameTcs;
        if (tcs == null || tcs.Task.IsCompleted)
        {
            tcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            _nextFrameTcs = tcs;
        }

        try
        {
            await tcs.Task.WaitAsync(TimeSpan.FromMilliseconds(50));
        }
        catch (TimeoutException)
        {
        }
    }

    private static void OnProcessFrame()
    {
        var tcs = Interlocked.Exchange(ref _nextFrameTcs, null);
        tcs?.TrySetResult(true);
    }
}

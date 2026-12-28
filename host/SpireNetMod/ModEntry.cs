using System;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Threading;
using Godot;
using MegaCrit.Sts2.Core.Logging;
using SpireNetMod.Advisor;
using SpireNetMod.Multiplayer;
using SpireNetMod.Runtime;
using SpireNetMod.Ui;

namespace SpireNetMod;

public static class ModBootstrap
{
    private const string LogPrefix = "[SpireNetMod]";
    private static int _shutdownHooksRegistered;
    private static int _resolversInstalled;
    private static string _modDir = "";

    public static string ModDirectory => _modDir;

    public static void Initialize(string modDir)
    {
        try
        {
            _modDir = string.IsNullOrWhiteSpace(modDir)
                ? (Path.GetDirectoryName(typeof(ModBootstrap).Assembly.Location) ?? AppContext.BaseDirectory)
                : modDir;
            InstallNativeResolver(_modDir);
            Log.Info($"{LogPrefix} Initializing from {_modDir}");
            RegisterShutdownHooks();
            GameThread.Initialize();
            TurboController.InstallPrefsGuard();
            VirtualBotPatches.Install();
            SpireNetRuntime.Instance.Initialize(_modDir);
            if (!IsHeadlessDisplay())
            {
                AdvisorHighlighter.Install();
                SpireNetHud.Install();
            }
            Log.Info($"{LogPrefix} Ready.");
        }
        catch (Exception ex)
        {
            Log.Error($"{LogPrefix} Initialize failed: {ex}");
            throw;
        }
    }

    private static void InstallNativeResolver(string modDir)
    {
        if (Interlocked.Exchange(ref _resolversInstalled, 1) != 0)
        {
            return;
        }

        string[] searchDirs =
        {
            modDir,
            Path.Combine(modDir, "SpireNetMod"),
            Path.Combine(modDir, "runtimes", "win-x64", "native"),
            Path.Combine(modDir, "SpireNetMod", "runtimes", "win-x64", "native"),
        };

        try
        {
            Assembly ortAsm = typeof(Microsoft.ML.OnnxRuntime.InferenceSession).Assembly;
            NativeLibrary.SetDllImportResolver(ortAsm, (libraryName, _, _) =>
            {
                string fileName = libraryName.EndsWith(".dll", StringComparison.OrdinalIgnoreCase)
                    ? libraryName
                    : libraryName + ".dll";
                for (int i = 0; i < searchDirs.Length; i++)
                {
                    string candidate = Path.Combine(searchDirs[i], fileName);
                    if (File.Exists(candidate) && NativeLibrary.TryLoad(candidate, out IntPtr handle))
                    {
                        return handle;
                    }
                }
                return IntPtr.Zero;
            });
        }
        catch (Exception ex)
        {
            Log.Warn($"{LogPrefix} Native resolver skipped: {ex.GetType().Name}: {ex.Message}");
        }
    }

    private static bool IsHeadlessDisplay()
    {
        try
        {
            return string.Equals(DisplayServer.GetName(), "headless", StringComparison.OrdinalIgnoreCase);
        }
        catch
        {
            return false;
        }
    }

    private static void RegisterShutdownHooks()
    {
        if (Interlocked.Exchange(ref _shutdownHooksRegistered, 1) != 0)
        {
            return;
        }

        AppDomain.CurrentDomain.ProcessExit += (_, _) => Shutdown();
        AppDomain.CurrentDomain.DomainUnload += (_, _) => Shutdown();
    }

    private static void Shutdown()
    {
        try
        {
            SpireNetRuntime.Instance.Shutdown();
            VirtualBotPatches.Uninstall();
            AdvisorHighlighter.Uninstall();
            SpireNetHud.Uninstall();
            TurboController.Release();
        }
        catch (Exception ex)
        {
            Log.Error($"{LogPrefix} Shutdown failed: {ex}");
        }
    }
}

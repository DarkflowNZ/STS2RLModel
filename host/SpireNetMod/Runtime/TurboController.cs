using System;
using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Saves.Managers;
using MegaCrit.Sts2.Core.Settings;

namespace SpireNetMod.Runtime;

internal static class TurboController
{
    private const string LogPrefix = "[SpireNetMod.Turbo]";
    private static readonly object Gate = new();
    private static FastModeType? _applied;
    private static FastModeType? _original;
    private static bool _engaged;
    private static bool _guardInstalled;
    private static bool _guardAvailable;

    public static bool Engaged
    {
        get
        {
            lock (Gate)
            {
                return _engaged;
            }
        }
    }

    public static void InstallPrefsGuard()
    {
        lock (Gate)
        {
            if (_guardInstalled)
            {
                return;
            }
            _guardInstalled = true;
        }

        try
        {
            var method = typeof(PrefsSaveManager).GetMethod(
                "SavePrefs",
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)
                ?? throw new MissingMethodException("PrefsSaveManager.SavePrefs");
            var harmony = new Harmony("SpireNetMod.turbo-prefs-guard");
            harmony.Patch(
                method,
                prefix: new HarmonyMethod(typeof(TurboController), nameof(BeforeSavePrefs)),
                finalizer: new HarmonyMethod(typeof(TurboController), nameof(AfterSavePrefs)));
            lock (Gate)
            {
                _guardAvailable = true;
            }
        }
        catch (Exception ex)
        {
            lock (Gate)
            {
                _guardAvailable = false;
            }
            Log.Warn($"{LogPrefix} Prefs guard unavailable ({ex.GetType().Name}); Turbo capped at Fast.");
        }
    }

    public static void Engage()
    {
        try
        {
            var prefs = SaveManager.Instance.PrefsSave;
            var current = prefs.FastMode;
            var multiplayer = IsMultiplayerRun();
            bool guardAvailable;
            lock (Gate)
            {
                guardAvailable = _guardAvailable;
            }

            var target = multiplayer || !guardAvailable ? FastModeType.Fast : FastModeType.Instant;
            if ((int)current >= (int)target)
            {
                lock (Gate)
                {
                    _engaged = true;
                }
                return;
            }

            lock (Gate)
            {
                _original ??= current;
                _applied = target;
                _engaged = true;
            }

            prefs.FastMode = target;
            Log.Info($"{LogPrefix} Speed {current} -> {target}.");
        }
        catch (Exception ex)
        {
            Log.Warn($"{LogPrefix} Could not engage Turbo: {ex.GetType().Name}: {ex.Message}");
        }
    }

    public static void CapForMultiplayer()
    {
        lock (Gate)
        {
            if (_applied != FastModeType.Instant)
            {
                return;
            }
        }

        try
        {
            if (!IsMultiplayerRun())
            {
                return;
            }
            var prefs = SaveManager.Instance.PrefsSave;
            lock (Gate)
            {
                if (prefs.FastMode != _applied)
                {
                    return;
                }
                _applied = FastModeType.Fast;
            }
            prefs.FastMode = FastModeType.Fast;
            Log.Info($"{LogPrefix} Multiplayer run: capped Turbo at Fast.");
        }
        catch (Exception ex)
        {
            Log.Warn($"{LogPrefix} Multiplayer cap failed: {ex.GetType().Name}");
        }
    }

    public static void Release()
    {
        FastModeType? applied;
        FastModeType? original;
        lock (Gate)
        {
            applied = _applied;
            original = _original;
            _applied = null;
            _original = null;
            _engaged = false;
        }

        if (applied == null || original == null)
        {
            return;
        }

        try
        {
            var prefs = SaveManager.Instance.PrefsSave;
            if (prefs.FastMode == applied.Value)
            {
                prefs.FastMode = original.Value;
                Log.Info($"{LogPrefix} Speed restored to {original.Value}.");
            }
        }
        catch (Exception ex)
        {
            Log.Warn($"{LogPrefix} Could not restore speed: {ex.GetType().Name}: {ex.Message}");
        }
    }

    private static bool IsMultiplayerRun()
    {
        var rm = RunManager.Instance;
        return rm?.DebugOnlyGetState() != null && rm.NetService?.Type.IsMultiplayer() == true;
    }

    private static void BeforeSavePrefs(PrefsSaveManager __instance, out FastModeType? __state)
    {
        __state = null;
        try
        {
            FastModeType? applied;
            FastModeType? original;
            lock (Gate)
            {
                applied = _applied;
                original = _original;
            }

            var prefs = __instance.Prefs;
            if (applied == null || original == null || prefs == null || prefs.FastMode != applied.Value)
            {
                return;
            }

            prefs.FastMode = original.Value;
            __state = applied;
        }
        catch
        {
        }
    }

    private static Exception? AfterSavePrefs(PrefsSaveManager __instance, FastModeType? __state, Exception? __exception)
    {
        if (__state is { } applied)
        {
            try
            {
                if (__instance.Prefs != null)
                {
                    __instance.Prefs.FastMode = applied;
                }
            }
            catch
            {
            }
        }
        return __exception;
    }
}

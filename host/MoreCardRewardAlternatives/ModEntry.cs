using System;
using HarmonyLib;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Modding;

namespace MoreCardRewardAlternatives;

[ModInitializer(nameof(Initialize))]
public static class ModEntry
{
    private const string ModId = "MoreCardRewardAlternatives";
    private static Harmony? _harmony;

    public static void Initialize()
    {
        try
        {
            if (_harmony != null)
            {
                return;
            }
            _harmony = new Harmony(ModId);
            _harmony.PatchAll(typeof(ModEntry).Assembly);
            Log.Info($"[{ModId}] Patched CardRewardAlternative.Generate.");
        }
        catch (Exception ex)
        {
            Log.Error($"[{ModId}] Initialize failed: {ex}");
            throw;
        }
    }
}

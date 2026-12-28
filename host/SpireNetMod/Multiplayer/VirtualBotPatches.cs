using System;
using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Transport;
using MegaCrit.Sts2.Core.Multiplayer.Transport.ENet;
using MegaCrit.Sts2.Core.Multiplayer.Transport.Steam;
using MegaCrit.Sts2.Core.Nodes.Screens.CharacterSelect;
using MegaCrit.Sts2.Core.Platform;
using MegaCrit.Sts2.Core.Platform.Steam;
using SpireNetMod.Core.Policy;

namespace SpireNetMod.Multiplayer;

internal static class VirtualBotPatches
{
    private const string HarmonyId = "com.spirenet.mod.coop";
    private const string LogPrefix = "[SpireNetMod.CoopPatches]";
    private static Harmony? _harmony;

    public static void Install()
    {
        if (_harmony != null)
        {
            return;
        }

        _harmony = new Harmony(HarmonyId);

        PatchPrefix(
            AccessTools.Method(
                typeof(SteamHost),
                nameof(SteamHost.SendMessageToClient),
                new[] { typeof(ulong), typeof(byte[]), typeof(int), typeof(NetTransferMode), typeof(int) }),
            nameof(BlockVirtualBotPeerPrefix));

        PatchPrefix(
            AccessTools.Method(
                typeof(SteamHost),
                nameof(SteamHost.DisconnectClient),
                new[] { typeof(ulong), typeof(NetError), typeof(bool) }),
            nameof(BlockVirtualBotPeerPrefix));

        PatchPrefix(
            AccessTools.Method(
                typeof(SteamHost),
                nameof(SteamHost.GetConnectionForNetId),
                new[] { typeof(ulong) }),
            nameof(SteamGetConnectionPrefix));

        PatchPrefix(
            AccessTools.Method(
                typeof(ENetHost),
                nameof(ENetHost.SendMessageToClient),
                new[] { typeof(ulong), typeof(byte[]), typeof(int), typeof(NetTransferMode), typeof(int) }),
            nameof(BlockVirtualBotPeerPrefix));

        PatchPrefix(
            AccessTools.Method(
                typeof(ENetHost),
                nameof(ENetHost.DisconnectClient),
                new[] { typeof(ulong), typeof(NetError), typeof(bool) }),
            nameof(BlockVirtualBotPeerPrefix));

        PatchPrefix(
            AccessTools.Method(
                typeof(PlatformUtil),
                nameof(PlatformUtil.GetPlayerName),
                new[] { typeof(PlatformType), typeof(ulong) }),
            nameof(PlatformGetPlayerNamePrefix));

        PatchPrefix(
            AccessTools.Method(
                typeof(PlatformUtil),
                nameof(PlatformUtil.GetPlayerNameRaw),
                new[] { typeof(PlatformType), typeof(ulong) }),
            nameof(PlatformGetPlayerNamePrefix));

        PatchPrefix(
            AccessTools.Method(
                typeof(SteamPlatformUtilStrategy),
                nameof(SteamPlatformUtilStrategy.GetPlayerName),
                new[] { typeof(ulong) }),
            nameof(SteamGetPlayerNamePrefix));

        PatchPostfix(
            AccessTools.Method(typeof(CombatStateSynchronizer), nameof(CombatStateSynchronizer.StartSync)),
            nameof(CombatStateStartSyncPostfix));

        PatchPostfix(
            AccessTools.Method(typeof(GenericHookGameAction), nameof(GenericHookGameAction.SetChoiceContext)),
            nameof(HookSetChoiceContextPostfix));

        PatchPrefix(
            AccessTools.Method(typeof(GameActionPlayerChoiceContext), nameof(GameActionPlayerChoiceContext.SignalPlayerChoiceEnded)),
            nameof(GameActionChoiceEndedPrefix));

        PatchPrefix(
            AccessTools.Method(typeof(HookPlayerChoiceContext), nameof(HookPlayerChoiceContext.SignalPlayerChoiceEnded)),
            nameof(HookChoiceEndedPrefix));

        PatchPrefix(
            AccessTools.Method(
                typeof(PlayerChoiceSynchronizer),
                nameof(PlayerChoiceSynchronizer.WaitForRemoteChoice),
                new[] { typeof(Player), typeof(uint) }),
            nameof(WaitForRemoteChoicePrefix));

        PatchPostfix(
            AccessTools.Method(typeof(NCharacterSelectScreen), nameof(NCharacterSelectScreen.InitializeMultiplayerAsHost)),
            nameof(CharSelectInitHostPostfix));

        Log.Info($"{LogPrefix} Co-op virtual bot Harmony patches installed.");
    }

    public static void Uninstall()
    {
        if (_harmony == null)
        {
            return;
        }
        try
        {
            _harmony.UnpatchAll(HarmonyId);
        }
        catch (Exception ex)
        {
            Log.Warn($"{LogPrefix} Unpatch failed: {ex.Message}");
        }
        _harmony = null;
    }

    private static void PatchPrefix(MethodInfo? target, string prefixMethodName)
    {
        if (_harmony == null || target == null)
        {
            Log.Warn($"{LogPrefix} Skipped missing prefix target for {prefixMethodName}.");
            return;
        }
        var prefix = new HarmonyMethod(typeof(VirtualBotPatches), prefixMethodName);
        _harmony.Patch(target, prefix: prefix);
    }

    private static void PatchPostfix(MethodInfo? target, string postfixMethodName)
    {
        if (_harmony == null || target == null)
        {
            Log.Warn($"{LogPrefix} Skipped missing postfix target for {postfixMethodName}.");
            return;
        }
        var postfix = new HarmonyMethod(typeof(VirtualBotPatches), postfixMethodName);
        _harmony.Patch(target, postfix: postfix);
    }

    private static bool BlockVirtualBotPeerPrefix(ulong peerId)
    {
        return !VirtualBotIds.IsVirtualBot(peerId);
    }

    private static bool SteamGetConnectionPrefix(ulong peerId)
    {
        return !VirtualBotIds.IsVirtualBot(peerId);
    }

    private static bool PlatformGetPlayerNamePrefix(ulong playerId, ref string __result)
    {
        if (VirtualBotIds.IsVirtualBot(playerId))
        {
            __result = VirtualBotHost.Instance.GetDisplayName(playerId);
            return false;
        }
        return true;
    }

    private static bool SteamGetPlayerNamePrefix(ulong playerId, ref string __result)
    {
        if (VirtualBotIds.IsVirtualBot(playerId))
        {
            __result = VirtualBotHost.Instance.GetDisplayName(playerId);
            return false;
        }
        return true;
    }

    private static void CombatStateStartSyncPostfix()
    {
        VirtualBotHost.Instance.OnHostCombatStateSyncStarted();
    }

    private static void HookSetChoiceContextPostfix(GenericHookGameAction __instance)
    {
        if (VirtualBotIds.IsVirtualBot(__instance.OwnerId))
        {
            VirtualBotHost.Instance.ScheduleHookEnqueue(__instance.OwnerId, __instance.HookId, __instance.ActionType);
        }
    }

    private static void GameActionChoiceEndedPrefix(GameActionPlayerChoiceContext __instance)
    {
        var action = __instance.Action;
        if (action != null && VirtualBotIds.IsVirtualBot(action.OwnerId))
        {
            VirtualBotHost.Instance.ScheduleResumeAction(action.OwnerId, action.Id);
        }
    }

    private static void HookChoiceEndedPrefix(HookPlayerChoiceContext __instance)
    {
        var action = __instance.GameAction;
        if (action != null && VirtualBotIds.IsVirtualBot(action.OwnerId))
        {
            VirtualBotHost.Instance.ScheduleResumeAction(action.OwnerId, action.Id);
        }
    }

    private static void WaitForRemoteChoicePrefix(Player player, uint choiceId)
    {
        if (VirtualBotIds.IsVirtualBot(player.NetId))
        {
            VirtualBotHost.Instance.OnRemoteChoiceRequested(player, choiceId);
        }
    }

    private static void CharSelectInitHostPostfix(NCharacterSelectScreen __instance)
    {
        VirtualBotLobbyBridge.TrackLobby(__instance._lobby);
    }
}

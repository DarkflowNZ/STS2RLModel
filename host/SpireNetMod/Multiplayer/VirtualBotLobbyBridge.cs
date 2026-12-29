using System;
using System.Collections.Generic;
using System.Linq;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Game.Lobby;
using MegaCrit.Sts2.Core.Multiplayer.Messages.Lobby;
using MegaCrit.Sts2.Core.Nodes.Screens.CharacterSelect;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using SpireNetMod.Core.Policy;

namespace SpireNetMod.Multiplayer;

internal static class VirtualBotLobbyBridge
{
    private const string LogPrefix = "[SpireNetMod.LobbyBridge]";
    private static WeakReference<StartRunLobby>? _trackedLobby;
    private static WeakReference<LoadRunLobby>? _trackedLoadLobby;

    public static void TrackLobby(StartRunLobby? lobby)
    {
        _trackedLobby = lobby != null ? new WeakReference<StartRunLobby>(lobby) : null;
    }

    public static void TrackLoadLobby(LoadRunLobby? lobby)
    {
        _trackedLoadLobby = lobby != null ? new WeakReference<LoadRunLobby>(lobby) : null;
    }

    public static bool IsHostingAnyLobby()
    {
        return IsHostingLobby(out _, out _) || IsHostingLoadLobby(out _, out _);
    }

    public static bool IsHostingLoadLobby(out LoadRunLobby? lobby, out NetHostGameService? hostService)
    {
        lobby = null;
        hostService = null;

        if (MegaCrit.Sts2.Core.Runs.RunManager.Instance?.DebugOnlyGetState() != null)
        {
            _trackedLoadLobby = null;
            return false;
        }

        try
        {
            if (ActiveScreenContext.Instance?.GetCurrentScreen() is NMultiplayerLoadGameScreen loadScreen
                && loadScreen._runLobby != null
                && loadScreen._runLobby.NetService is NetHostGameService screenHs
                && screenHs.IsConnected)
            {
                _trackedLoadLobby = new WeakReference<LoadRunLobby>(loadScreen._runLobby);
                lobby = loadScreen._runLobby;
                hostService = screenHs;
                return true;
            }
        }
        catch (Exception ex)
        {
            Log.Warn($"VirtualBotLobbyBridge.TryGetActiveLoadLobby failed: {ex.GetType().Name}: {ex.Message}");
        }

        _trackedLoadLobby = null;
        return false;
    }

    public static bool TryGetLoadLobbyBotCharacter(ulong botId, out string? characterId)
    {
        characterId = null;
        if (!IsHostingLoadLobby(out var loadLobby, out _) || loadLobby?.Run?.Players == null)
        {
            return false;
        }

        foreach (var p in loadLobby.Run.Players)
        {
            if (p.NetId == botId)
            {
                characterId = p.CharacterId?.Entry;
                return !string.IsNullOrWhiteSpace(characterId);
            }
        }

        return false;
    }

    public static bool IsHostingLobby(out StartRunLobby? lobby, out NetHostGameService? hostService)
    {
        lobby = null;
        hostService = null;

        if (MegaCrit.Sts2.Core.Runs.RunManager.Instance?.DebugOnlyGetState() != null)
        {
            _trackedLobby = null;
            return false;
        }

        try
        {
            if (ActiveScreenContext.Instance?.GetCurrentScreen() is NCharacterSelectScreen charSelect
                && charSelect._lobby != null
                && charSelect._lobby.NetService is NetHostGameService screenHs
                && screenHs.IsConnected)
            {
                _trackedLobby = new WeakReference<StartRunLobby>(charSelect._lobby);
                lobby = charSelect._lobby;
                hostService = screenHs;
                return true;
            }
        }
        catch (Exception ex)
        {
            Log.Warn($"VirtualBotLobbyBridge.TryGetActiveLoadLobby failed: {ex.GetType().Name}: {ex.Message}");
        }

        _trackedLobby = null;
        return false;
    }

    public static string SyncBotsToLobby(int desiredBotCount, IReadOnlyList<string> characterIds)
    {
        if (IsHostingLoadLobby(out var loadLobby, out var loadHostService) && loadLobby != null && loadHostService != null)
        {
            return SyncBotsToLoadLobby(loadLobby, loadHostService);
        }

        if (!IsHostingLobby(out var lobby, out var hostService) || lobby == null || hostService == null)
        {
            return "Not hosting a multiplayer lobby";
        }

        try
        {
            int realPlayerCount = lobby.Players.Count(p => !VirtualBotIds.IsVirtualBot(p.id));
            int maxPlayers = Math.Max(1, lobby._maxPlayers);
            int maxBotsAllowed = Math.Max(0, maxPlayers - realPlayerCount);
            int targetBotCount = Math.Clamp(desiredBotCount, 0, Math.Min(VirtualBotIds.MaxBots, maxBotsAllowed));

            var peersToRemove = new List<ulong>();
            foreach (var p in lobby.Players)
            {
                if (VirtualBotIds.TryGetSlotIndex(p.id, out int slot) && slot >= targetBotCount)
                {
                    peersToRemove.Add(p.id);
                }
            }

            foreach (ulong botId in peersToRemove)
            {
                try
                {
                    lobby.OnDisconnectedFromClientAsHost(botId, new NetErrorInfo(NetError.Quit, selfInitiated: true));
                }
                catch (Exception ex)
                {
                    Log.Warn($"{LogPrefix} Error removing bot {botId}: {ex.Message}");
                }
                hostService._connectedPeers.RemoveAll(c => c.peerId == botId);
            }

            int synced = 0;
            var botIds = new List<ulong>(targetBotCount);
            for (int slot = 0; slot < targetBotCount; slot++)
            {
                ulong botId = VirtualBotIds.ForSlot(slot);
                EnsurePeerData(hostService, botId);

                if (!lobby.Players.Any(p => p.id == botId))
                {
                    lobby.OnConnectedToClientAsHost(botId);

                    var joinMsg = new ClientLobbyJoinRequestMessage
                    {
                        maxAscensionUnlocked = lobby.MaxAscension,
                        unlockState = lobby.GetUnlockState().ToSerializable(),
                    };
                    hostService._messageBus.SendMessageToAllHandlers(joinMsg, botId);
                }

                string desiredChar = slot < characterIds.Count
                    ? VirtualBotIds.NormalizeCharacterId(characterIds[slot], slot)
                    : VirtualBotIds.NormalizeCharacterId(null, slot);
                var charModel = ResolveCharacter(desiredChar);
                if (charModel != null)
                {
                    var charMsg = new LobbyPlayerChangedCharacterMessage
                    {
                        character = charModel,
                    };
                    hostService._messageBus.SendMessageToAllHandlers(charMsg, botId);
                    if (charMsg.ShouldBroadcast)
                    {
                        hostService.BroadcastMessage(charMsg, excludePeerId: botId, channel: 0, overrideSenderId: botId);
                    }
                }

                botIds.Add(botId);
                synced++;
            }

            foreach (ulong botId in botIds)
            {
                var readyMsg = new LobbyPlayerSetReadyMessage
                {
                    ready = true,
                };
                hostService._messageBus.SendMessageToAllHandlers(readyMsg, botId);
                if (readyMsg.ShouldBroadcast)
                {
                    hostService.BroadcastMessage(readyMsg, excludePeerId: botId, channel: 0, overrideSenderId: botId);
                }
            }

            return $"Synced {synced} bot(s) to lobby";
        }
        catch (Exception ex)
        {
            Log.Error($"{LogPrefix} SyncBotsToLobby failed: {ex}");
            return $"Lobby sync failed: {ex.Message}";
        }
    }

    public static string SyncBotsToLoadLobby(LoadRunLobby loadLobby, NetHostGameService hostService)
    {
        try
        {
            var savedPlayers = loadLobby.Run?.Players;
            if (savedPlayers == null || savedPlayers.Count == 0)
            {
                return "No players in saved run";
            }

            var botIds = new List<ulong>();
            foreach (var p in savedPlayers)
            {
                if (!VirtualBotIds.IsVirtualBot(p.NetId))
                {
                    continue;
                }
                botIds.Add(p.NetId);
                EnsurePeerData(hostService, p.NetId);

                if (!loadLobby.Players.Any(lp => lp.id == p.NetId))
                {
                    loadLobby.OnConnectedToClientAsHost(p.NetId);

                    var joinMsg = new ClientLoadJoinRequestMessage();
                    hostService._messageBus.SendMessageToAllHandlers(joinMsg, p.NetId);
                }
            }

            if (botIds.Count == 0)
            {
                return "No virtual bots in save";
            }

            foreach (ulong botId in botIds)
            {
                var readyMsg = new LobbyPlayerSetReadyMessage
                {
                    ready = true,
                };
                hostService._messageBus.SendMessageToAllHandlers(readyMsg, botId);
                if (readyMsg.ShouldBroadcast)
                {
                    hostService.BroadcastMessage(readyMsg, excludePeerId: botId, channel: 0, overrideSenderId: botId);
                }
            }

            return $"Rejoined {botIds.Count} bot(s) from save";
        }
        catch (Exception ex)
        {
            Log.Error($"{LogPrefix} SyncBotsToLoadLobby failed: {ex}");
            return $"Save lobby rejoin failed: {ex.Message}";
        }
    }

    private static void EnsurePeerData(NetHostGameService hostService, ulong botId)
    {
        for (int i = 0; i < hostService._connectedPeers.Count; i++)
        {
            if (hostService._connectedPeers[i].peerId == botId)
            {
                var existing = hostService._connectedPeers[i];
                existing.readyForBroadcasting = true;
                hostService._connectedPeers[i] = existing;
                return;
            }
        }

        hostService._connectedPeers.Add(new NetClientData
        {
            peerId = botId,
            readyForBroadcasting = true,
            versionInfo = hostService.LocalVersion,
        });
    }

    private static CharacterModel? ResolveCharacter(string characterId)
    {
        var all = ModelDb.AllCharacters.ToList();
        if (all.Count == 0)
        {
            return null;
        }
        var match = all.FirstOrDefault(c =>
            string.Equals(c.Id?.Entry, characterId, StringComparison.OrdinalIgnoreCase));
        return match ?? all[0];
    }
}

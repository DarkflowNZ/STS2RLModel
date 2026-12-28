# Phase 0 Steam Lobby & Virtual Bot Seat Spike

Verified directly against `host/publicized/sts2.dll` (v0.111.1).

## Key Types & Hook Points

### `MegaCrit.Sts2.Core.Multiplayer.NetHostGameService`
- Fields: `_netHost` (`NetHost`), `_messageBus` (`NetMessageBus`), `_connectedPeers` (`List<NetClientData>`).
- Outbound unicast: `SendMessageToClientInternal<T>(T message, ulong peerId, int channel, ulong? overrideSenderId)`.
  - Intercept messages addressed to virtual bot `peerId` and deliver in-process instead of sending over `SteamHost`.
- Outbound broadcast: `BroadcastMessage<T>(T message, ulong excludePeerId, int channel, ulong overrideSenderId)`.
  - Keep real Steam broadcasts flowing to remote human clients while offering a copy to virtual bot seats.
- Inbound bot actions: inject real client `INetMessage`s via `_messageBus.SendMessageToAllHandlers(message, botNetId)`.
- Lifecycle: `OnPeerConnected(ulong peerId)`, `HandshakeSucceeded(ulong senderId, PeerVersionInfo versionInfo)`, `SetPeerReadyForBroadcasting(ulong peerId)`, `DisconnectClient(ulong peerId, NetError reason, bool now)`.

### `MegaCrit.Sts2.Core.Multiplayer.Transport.Steam.SteamHost`
- Fields: `_lobbyId` (`CSteamID?`), `_socket` (`HSteamListenSocket`), `_connections` (`List<ClientConnection>`).
- Guard `GetConnectionForNetId`, `DisconnectClient`, and `IsInLobby` so synthetic virtual bot NetIds are never passed into Steamworks P2P calls.

### `MegaCrit.Sts2.Core.Multiplayer.Game.Lobby.StartRunLobby` & `RunLobby`
- `StartRunLobby`: `OnConnectedToClientAsHost(ulong playerId)`, `HandleClientLobbyJoinRequestMessage(msg, senderId)`, `TryAddPlayerInFirstAvailableSlot(unlockState, maxAscensionUnlocked, isModded, playerId)`, `SetReady`, `BeginRunForAllPlayersIfAllReady`.
- `RunLobby`: tracks `Players` (`List<RunLobbyPlayer>`), `RemotePlayerDisconnected`, `PlayerRejoined`.

### `MegaCrit.Sts2.Core.Platform.PlatformUtil` & `SteamPlatformUtilStrategy`
- `PlatformUtil.GetPlayerName(PlatformType platformType, ulong playerId)` / `SteamPlatformUtilStrategy.GetPlayerName(ulong playerId)`.
- On the host: Harmony prefix returns bot display names (e.g. `SpireNet Bot 1`) for synthetic bot NetIds without calling Steamworks.
- On an unmodified remote friend client: `SteamFriends.GetFriendPersonaName` will be called with the synthetic `ulong` ID. Phase 4 live Steam test must confirm exact display behavior (expected blank/unknown name, no crash).

## Verdict

No hard Steamworks protocol barrier blocks in-process virtual bot seats on a real `SteamHost`. Virtual bot seats can join `StartRunLobby` / `RunLobby`, receive broadcasts, and send real client `INetMessage`s that the host executes and relays over Steam to a remote friend in lockstep.

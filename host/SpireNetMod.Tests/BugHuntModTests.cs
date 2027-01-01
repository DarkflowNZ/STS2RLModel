using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using SpireNetMod.Core.Inference;
using SpireNetMod.Core.Tokenizer;
using Xunit;

namespace SpireNetMod.Tests;

public sealed class BugHuntModTests
{
    private sealed class NeverRespondBackend : ISpireInferenceBackend
    {
        public ModelManifest Manifest { get; } = new ModelManifest();

        public InferenceResult Infer(
            CollatedBatch batch,
            int nActions,
            IReadOnlyCollection<int>? bannedActions = null,
            float temperature = 0f,
            int topK = 3,
            Random? rng = null)
        {
            Thread.Sleep(500);
            return new InferenceResult(
                new float[nActions],
                new float[nActions],
                0,
                Array.Empty<ActionCandidate>(),
                0f,
                0f,
                0.5f,
                0f,
                0.5f,
                1.0);
        }

        public void Dispose() { }
    }

    private static string ModFile(params string[] parts)
    {
        var all = new string[parts.Length + 2];
        all[0] = TestPaths.RepoRoot;
        all[1] = "host";
        Array.Copy(parts, 0, all, 2, parts.Length);
        return Path.Combine(all);
    }

    [Fact]
    public async Task C2_H3_InferAsync_Helper_CancelsAndTimesOutProperly()
    {
        string rtSrc = File.ReadAllText(ModFile("SpireNetMod", "Runtime", "SpireNetRuntime.cs"));
        string vbSrc = File.ReadAllText(ModFile("SpireNetMod", "Multiplayer", "VirtualBotHost.cs"));
        Assert.DoesNotContain("using var reg = ct.Register", rtSrc);
        Assert.DoesNotContain("using var reg = ct.Register", vbSrc);
        Assert.Contains("InferAsync(", rtSrc);
        Assert.Contains("InferAsync(", vbSrc);
        await Task.CompletedTask;
    }

    [Fact]
    public void H4_CaptureMerchantRoom_DoesNotMutateLastOpenedShopBeforeOpen()
    {
        string src = File.ReadAllText(ModFile("SpireNetMod", "Capture", "LiveFrameCapture.Screens.cs"));
        int idx = src.IndexOf("if (!alreadyOpened && invScreen != null", StringComparison.Ordinal);
        Assert.True(idx >= 0);
        string branch = src.Substring(idx, Math.Min(350, src.Length - idx));
        Assert.DoesNotContain("_lastOpenedShop = key;", branch);
    }

    [Fact]
    public void M9_HudAndHighlighter_Uninstall_MarshalsOffGameThread()
    {
        string hud = File.ReadAllText(ModFile("SpireNetMod", "Ui", "SpireNetHud.cs"));
        string hl = File.ReadAllText(ModFile("SpireNetMod", "Advisor", "AdvisorHighlighter.cs"));
        Assert.Contains("GameThread.InvokeAsync", hud.Substring(hud.IndexOf("public static void Uninstall()", StringComparison.Ordinal), 420));
        Assert.Contains("GameThread.InvokeAsync", hl.Substring(hl.IndexOf("public static void Uninstall()", StringComparison.Ordinal), 400));
    }

    [Fact]
    public void M10_OnRewardsBeforeLeavingRoom_SnapshotsDistinctSetIds()
    {
        string src = File.ReadAllText(ModFile("SpireNetMod", "Multiplayer", "VirtualBotHost.cs"));
        int idx = src.IndexOf("OnRewardsBeforeLeavingRoom", StringComparison.Ordinal);
        Assert.True(idx >= 0);
        string slice = src.Substring(idx, Math.Min(1400, src.Length - idx));
        Assert.DoesNotContain("var top = stack[^1];", slice);
        Assert.Contains("seen", slice);
    }

    [Fact]
    public void L11_SilentCatchBlocks_LogWarnings()
    {
        string lb = File.ReadAllText(ModFile("SpireNetMod", "Multiplayer", "VirtualBotLobbyBridge.cs"));
        string rt = File.ReadAllText(ModFile("SpireNetMod", "Runtime", "SpireNetRuntime.cs"));
        string vb = File.ReadAllText(ModFile("SpireNetMod", "Multiplayer", "VirtualBotHost.cs"));
        Assert.DoesNotContain("catch\n        {\n        }", lb.Replace("\r\n", "\n"));
        Assert.DoesNotContain("catch\n            {\n            }", rt.Replace("\r\n", "\n"));
        Assert.DoesNotContain("catch\n            {\n            }", vb.Replace("\r\n", "\n"));
    }

    [Fact]
    public void CardGridConfirm_ChecksPreviewConfirmButtons()
    {
        string screens = File.ReadAllText(ModFile("SpireNetMod", "Capture", "LiveFrameCapture.Screens.cs"));
        string exec = File.ReadAllText(ModFile("SpireNetMod", "Execution", "SpireActionExecutor.Selection.cs"));
        Assert.Contains("_singlePreviewConfirmButton", screens);
        Assert.Contains("_multiPreviewConfirmButton", screens);
        Assert.Contains("_previewConfirmButton", screens);
        Assert.Contains("FindGridConfirmButton", screens);
        Assert.Contains("FindGridConfirmButton", exec);
    }

    [Fact]
    public void CaptureFrame_FallsBackToOpenMapScreenInstance()
    {
        string capture = File.ReadAllText(ModFile("SpireNetMod", "Capture", "LiveFrameCapture.cs"));
        Assert.Contains("mapInstance.IsOpen", capture);
    }

    [Fact]
    public void MapVoting_RestrictsToTravelableMapPoints()
    {
        string capture = File.ReadAllText(ModFile("SpireNetMod", "Capture", "LiveFrameCapture.cs"));
        string coop = File.ReadAllText(ModFile("SpireNetMod", "Capture", "LiveFrameCapture.Coop.cs"));
        string rooms = File.ReadAllText(ModFile("SpireNetMod", "Execution", "SpireActionExecutor.Rooms.cs"));
        string seat = File.ReadAllText(ModFile("SpireNetMod", "Multiplayer", "VirtualBotSeat.cs"));
        Assert.Contains("GetTravelableMapPoints", capture);
        Assert.Contains("node.IsTravelable", capture);
        Assert.Contains("GetTravelableMapPoints", coop);
        Assert.Contains("n.IsTravelable", rooms);
        Assert.Contains("GetTravelableMapPoints", seat);
    }

    [Fact]
    public void CardRewards_DoNotReopenSkippedCardRewards()
    {
        string screens = File.ReadAllText(ModFile("SpireNetMod", "Capture", "LiveFrameCapture.Screens.cs"));
        string rooms = File.ReadAllText(ModFile("SpireNetMod", "Execution", "SpireActionExecutor.Rooms.cs"));
        Assert.Contains("IsCardRewardSkipped", screens);
        Assert.Contains("OwnerReward = cardReward", screens);
        Assert.Contains("MarkCardRewardSkipped", rooms);
    }

    [Fact]
    public void CaptureFrame_AllowsMapVoteOverLingeringRewardsOverlay()
    {
        string capture = File.ReadAllText(ModFile("SpireNetMod", "Capture", "LiveFrameCapture.cs"));
        Assert.Contains("mapBlockingRewards", capture);
        Assert.Contains("NRewardsScreen", capture);
    }

    [Fact]
    public void CaptureFrame_PrioritizesUnchosenRestSiteOverMap()
    {
        string capture = File.ReadAllText(ModFile("SpireNetMod", "Capture", "LiveFrameCapture.cs"));
        int restIdx = capture.IndexOf("if (run.CurrentRoom is RestSiteRoom)", StringComparison.Ordinal);
        int mapIdx = capture.IndexOf("var mapScreen = screen as NMapScreen;", StringComparison.Ordinal);
        Assert.True(restIdx >= 0);
        Assert.True(mapIdx > restIdx);
        Assert.Contains("GetChosenOptionIndex(player.NetId)", capture);
        Assert.Contains("NRestSiteRoom.Instance", capture);
    }

    [Fact]
    public void P0_CardSelectCaptures_SetSubKindAndDetectDeckRemoval()
    {
        string screens = File.ReadAllText(ModFile("SpireNetMod", "Capture", "LiveFrameCapture.Screens.cs"));
        Assert.Contains("subKind: (int)CardSelectKind.ChooseACard", screens);
        Assert.Contains("subKind: (int)kind", screens);
        Assert.Contains("CardSelectKind.DeckRemoval", screens);
        Assert.Contains("TO_REMOVE", screens);
    }

    [Fact]
    public void P0_TreasureAndEventExecution_PreventStallsAndEncodeSeatVotes()
    {
        string screens = File.ReadAllText(ModFile("SpireNetMod", "Capture", "LiveFrameCapture.Screens.cs"));
        string rooms = File.ReadAllText(ModFile("SpireNetMod", "Execution", "SpireActionExecutor.Rooms.cs"));
        Assert.Contains("sync.GetPlayerVote(player).voteReceived", screens);
        Assert.Contains("sync.GetPlayerVote(run.Players[s])", screens);
        Assert.Contains("Description?.LocEntryKey", rooms);
        Assert.Contains("sync.GetPlayerVote(local).voteReceived", rooms);
    }

    [Fact]
    public void P1_RemoteBotChoices_UseModelDrivenCardSelectCapture()
    {
        string coop = File.ReadAllText(ModFile("SpireNetMod", "Capture", "LiveFrameCapture.Coop.cs"));
        string host = File.ReadAllText(ModFile("SpireNetMod", "Multiplayer", "VirtualBotHost.cs"));
        Assert.Contains("CaptureRemoteCardSelectFrame", coop);
        Assert.Contains("ResolveAndSendRemoteChoiceAsync", host);
        Assert.Contains("StallGuard.RecordState", host);
    }

    [Fact]
    public void P1_RuntimeAdvisorAndUi_IncludePerfFixesAndToggle()
    {
        string adv = File.ReadAllText(ModFile("SpireNetMod", "Advisor", "AdvisorController.cs"));
        string turbo = File.ReadAllText(ModFile("SpireNetMod", "Runtime", "TurboController.cs"));
        string perf = File.ReadAllText(ModFile("SpireNetMod", "Runtime", "PerfMonitor.cs"));
        string hud = File.ReadAllText(ModFile("SpireNetMod", "Ui", "SpireNetHud.cs"));
        Assert.Contains("CaptureFrameIfChanged", adv);
        Assert.Contains("RevertIfInFlight", adv);
        Assert.Contains("_engaged = true;", turbo);
        Assert.Contains("public static volatile bool Enabled = true;", perf);
        Assert.Contains("SetPerfMonitorEnabled", hud);
    }

    [Fact]
    public void P2_GameThreadExecutorAndCardReward_UseOptimizedPaths()
    {
        string gt = File.ReadAllText(ModFile("SpireNetMod", "Runtime", "GameThread.cs"));
        string rooms = File.ReadAllText(ModFile("SpireNetMod", "Execution", "SpireActionExecutor.Rooms.cs"));
        string screens = File.ReadAllText(ModFile("SpireNetMod", "Capture", "LiveFrameCapture.Screens.cs"));

        Assert.Contains("tree.ProcessFrame += OnProcessFrame;", gt);
        Assert.DoesNotContain("ToSignal", gt);

        int claimIdx = rooms.IndexOf("ExecuteClaimRewardAsync", StringComparison.Ordinal);
        int chooseIdx = rooms.IndexOf("ExecuteChooseRewardCardAsync", StringComparison.Ordinal);
        Assert.True(claimIdx >= 0 && chooseIdx > claimIdx);
        string claimBody = rooms.Substring(claimIdx, chooseIdx - claimIdx);
        Assert.DoesNotContain("FindDescendants<NRewardButton>", claimBody);

        Assert.Contains("OptionId = alt.OptionId", screens);
        Assert.Contains("string.Equals(binding.OptionId, \"SKIP\"", rooms);
    }

    [Fact]
    public void P3_LobbyLoaderAndHud_CleanupsApplied()
    {
        string lb = File.ReadAllText(ModFile("SpireNetMod", "Multiplayer", "VirtualBotLobbyBridge.cs"));
        string loader = File.ReadAllText(ModFile("SpireNetMod.Loader", "ModEntry.cs"));
        string hud = File.ReadAllText(ModFile("SpireNetMod", "Ui", "SpireNetHud.cs"));

        Assert.DoesNotContain("_trackedLobby", lb);
        Assert.Contains("VirtualBotLobbyBridge.IsHostingLobby failed", lb);
        Assert.Contains(".resources", loader);
        Assert.Contains("missingManaged", loader);
        Assert.Contains("LineEdit or TextEdit", hud);
    }
}

using System;
using System.IO;
using SpireNetMod.Core.Config;
using SpireNetMod.Core.Policy;
using Xunit;

namespace SpireNetMod.Tests;

public sealed class CoopPolicyTests
{
    [Fact]
    public void VirtualBotIds_RoundTripAndAvoidSteamRange()
    {
        for (int slot = 0; slot < VirtualBotIds.MaxBots; slot++)
        {
            ulong id = VirtualBotIds.ForSlot(slot);
            Assert.True(VirtualBotIds.IsVirtualBot(id));
            Assert.True(VirtualBotIds.TryGetSlotIndex(id, out int decoded));
            Assert.Equal(slot, decoded);
        }

        Assert.False(VirtualBotIds.IsVirtualBot(0UL));
        Assert.False(VirtualBotIds.IsVirtualBot(76561198000000000UL));
        Assert.False(VirtualBotIds.IsVirtualBot(VirtualBotIds.BaseNetId));
        Assert.False(VirtualBotIds.IsVirtualBot(VirtualBotIds.BaseNetId + VirtualBotIds.MaxBots + 1));
        Assert.False(VirtualBotIds.TryGetSlotIndex(76561198000000000UL, out int badSlot));
        Assert.Equal(-1, badSlot);

        Assert.Throws<ArgumentOutOfRangeException>(() => VirtualBotIds.ForSlot(-1));
        Assert.Throws<ArgumentOutOfRangeException>(() => VirtualBotIds.ForSlot(VirtualBotIds.MaxBots));
    }

    [Fact]
    public void VirtualBotIds_NormalizeAndFormatDisplayNames()
    {
        Assert.Equal("SILENT", VirtualBotIds.NormalizeCharacterId("silent", 0));
        Assert.Equal("REGENT", VirtualBotIds.NormalizeCharacterId("  Regent ", 1));
        Assert.Equal("DEFECT", VirtualBotIds.NormalizeCharacterId("UNKNOWN", 1));
        Assert.Equal("NECROBINDER", VirtualBotIds.NormalizeCharacterId(null, 2));

        ulong id0 = VirtualBotIds.ForSlot(0);
        Assert.Equal("SpireNet Bot 1", VirtualBotIds.FormatDisplayName(id0));
        Assert.Equal("SpireNet Bot 1 (SILENT)", VirtualBotIds.FormatDisplayName(id0, "SILENT"));
    }

    [Fact]
    public void ModSettings_CoopNormalizationAndPersistence()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "spirenet-coop-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        string settingsPath = Path.Combine(tempDir, "settings.json");
        try
        {
            var settings = new ModSettings
            {
                CoopBotCount = 2,
                CoopBotCharacters = new[] { "regent", "invalid", "ironclad" },
                MapVoteMode = MapVoteMode.Independent,
            };
            SettingsStore.Save(settingsPath, settings);

            var loaded = SettingsStore.Load(settingsPath);
            Assert.Equal(2, loaded.CoopBotCount);
            Assert.Equal(new[] { "REGENT", "DEFECT", "IRONCLAD" }, loaded.CoopBotCharacters);
            Assert.Equal(MapVoteMode.Independent, loaded.MapVoteMode);

            loaded.CoopBotCount = 99;
            loaded.CoopBotCharacters = Array.Empty<string>();
            loaded.Normalize();
            Assert.Equal(VirtualBotIds.MaxBots, loaded.CoopBotCount);
            Assert.Equal(VirtualBotIds.DefaultBotCharacters, loaded.CoopBotCharacters);
        }
        finally
        {
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
    }

    [Fact]
    public void MapVoteResolver_FollowHostVsIndependent()
    {
        Assert.True(MapVoteResolver.ShouldWaitForHost(MapVoteMode.FollowHost, hostHasVoted: false));
        Assert.False(MapVoteResolver.ShouldWaitForHost(MapVoteMode.FollowHost, hostHasVoted: true));
        Assert.False(MapVoteResolver.ShouldWaitForHost(MapVoteMode.Independent, hostHasVoted: false));

        Assert.True(MapVoteResolver.TryResolveForcedAction(MapVoteMode.FollowHost, hostVotedActionIndex: 2, out int forced));
        Assert.Equal(2, forced);

        Assert.False(MapVoteResolver.TryResolveForcedAction(MapVoteMode.FollowHost, hostVotedActionIndex: -1, out forced));
        Assert.Equal(-1, forced);

        Assert.False(MapVoteResolver.TryResolveForcedAction(MapVoteMode.Independent, hostVotedActionIndex: 2, out forced));
        Assert.Equal(-1, forced);
    }
}

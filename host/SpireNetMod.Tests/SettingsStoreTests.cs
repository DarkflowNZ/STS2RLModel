using System;
using System.IO;
using SpireNetMod.Core.Config;
using SpireNetMod.Core.Policy;
using Xunit;

namespace SpireNetMod.Tests;

public sealed class SettingsStoreTests
{
    [Fact]
    public void AtomicSaveLoadAndBackupRecoveryWork()
    {
        string dir = Path.Combine(Path.GetTempPath(), "spirenet-settings-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, "settings.json");
        try
        {
            ModSettings s1 = new ModSettings
            {
                Mode = SpireNetMode.AutoPlay,
                Temperature = 0.25f,
                IntraOpThreads = 4,
                TurboEnabled = true,
                AdvisorTopK = 5,
                MapVoteMode = MapVoteMode.Independent,
                StallThreshold = 10,
            };
            SettingsStore.Save(path, s1);

            ModSettings s2 = new ModSettings
            {
                Mode = SpireNetMode.Advisor,
                Temperature = 99f,
                IntraOpThreads = 0,
                AdvisorTopK = 50,
            };
            SettingsStore.Save(path, s2);

            ModSettings loaded = SettingsStore.Load(path);
            Assert.Equal(SpireNetMode.Advisor, loaded.Mode);
            Assert.Equal(5f, loaded.Temperature);
            Assert.Equal(1, loaded.IntraOpThreads);
            Assert.Equal(10, loaded.AdvisorTopK);

            File.WriteAllText(path, "{corrupt json");
            ModSettings recovered = SettingsStore.Load(path);
            Assert.Equal(SpireNetMode.AutoPlay, recovered.Mode);
            Assert.Equal(0.25f, recovered.Temperature);
            Assert.Equal(4, recovered.IntraOpThreads);
            Assert.True(recovered.TurboEnabled);
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, recursive: true);
            }
        }
    }
}

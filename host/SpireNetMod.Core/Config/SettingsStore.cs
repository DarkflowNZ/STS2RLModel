using System;
using System.IO;
using System.Text;
using System.Text.Json;

namespace SpireNetMod.Core.Config;

public static class SettingsStore
{
    private static readonly object SaveLock = new object();
    private static readonly JsonSerializerOptions JsonOptions = new JsonSerializerOptions
    {
        WriteIndented = true,
    };

    public static ModSettings Load(string path)
    {
        ModSettings? settings = TryRead(path);
        if (settings == null)
        {
            settings = TryRead(path + ".bak");
        }
        if (settings == null)
        {
            settings = new ModSettings();
        }
        settings.Normalize();
        return settings;
    }

    public static void Save(string path, ModSettings settings)
    {
        settings.Normalize();
        string full = Path.GetFullPath(path);
        string? dir = Path.GetDirectoryName(full);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        string json = JsonSerializer.Serialize(settings, JsonOptions);
        string tmp = full + "." + Guid.NewGuid().ToString("N") + ".tmp";
        string bak = full + ".bak";
        lock (SaveLock)
        {
            try
            {
                File.WriteAllText(tmp, json, Encoding.UTF8);
                if (File.Exists(full))
                {
                    File.Replace(tmp, full, bak, ignoreMetadataErrors: true);
                }
                else
                {
                    File.Move(tmp, full);
                }
            }
            finally
            {
                if (File.Exists(tmp))
                {
                    try { File.Delete(tmp); } catch { }
                }
            }
        }
    }

    private static ModSettings? TryRead(string path)
    {
        if (!File.Exists(path))
        {
            return null;
        }
        try
        {
            string json = File.ReadAllText(path, Encoding.UTF8);
            return JsonSerializer.Deserialize<ModSettings>(json);
        }
        catch
        {
            return null;
        }
    }
}

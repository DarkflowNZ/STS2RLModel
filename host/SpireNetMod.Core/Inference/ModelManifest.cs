using System;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using SpireNetMod.Core.Tokenizer;

namespace SpireNetMod.Core.Inference;

public sealed class ModelManifest
{
    [JsonPropertyName("checkpoint")]
    public string Checkpoint { get; set; } = "";

    [JsonPropertyName("onnx_file")]
    public string OnnxFile { get; set; } = "";

    [JsonPropertyName("version")]
    public int Version { get; set; }

    [JsonPropertyName("opset")]
    public int Opset { get; set; }

    [JsonPropertyName("vocab_hash")]
    public int VocabHash { get; set; }

    [JsonPropertyName("catalog_hash")]
    public int CatalogHash { get; set; }

    [JsonPropertyName("reset_flags")]
    public int? ResetFlags { get; set; }

    [JsonPropertyName("tokenizer")]
    public TokenizerConfig Tokenizer { get; set; } = new TokenizerConfig();

    [JsonPropertyName("input_names")]
    public string[] InputNames { get; set; } = Array.Empty<string>();

    [JsonPropertyName("output_names")]
    public string[] OutputNames { get; set; } = Array.Empty<string>();

    [JsonPropertyName("width")]
    public int Width { get; set; }

    [JsonPropertyName("history_width")]
    public int HistoryWidth { get; set; }

    public static ModelManifest Load(string manifestPath)
    {
        string json = File.ReadAllText(manifestPath);
        ModelManifest? m = JsonSerializer.Deserialize<ModelManifest>(json);
        if (m == null)
        {
            throw new InvalidDataException($"Failed to deserialize manifest: {manifestPath}");
        }
        return m;
    }

    public string ResolveOnnxPath(string manifestPath)
    {
        if (Path.IsPathRooted(OnnxFile))
        {
            return OnnxFile;
        }
        string dir = Path.GetDirectoryName(Path.GetFullPath(manifestPath)) ?? ".";
        return Path.Combine(dir, OnnxFile);
    }
}

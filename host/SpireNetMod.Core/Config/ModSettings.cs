using System;
using System.Text.Json.Serialization;
using SpireNetMod.Core.Policy;

namespace SpireNetMod.Core.Config;

public sealed class ModSettings
{
    [JsonPropertyName("mode")]
    public SpireNetMode Mode { get; set; } = SpireNetMode.Advisor;

    [JsonPropertyName("manifest_path")]
    public string ManifestPath { get; set; } = "";

    [JsonPropertyName("temperature")]
    public float Temperature { get; set; } = 0f;

    [JsonPropertyName("intra_op_threads")]
    public int IntraOpThreads { get; set; } = 2;

    [JsonPropertyName("turbo_enabled")]
    public bool TurboEnabled { get; set; } = false;

    [JsonPropertyName("advisor_top_k")]
    public int AdvisorTopK { get; set; } = 3;

    [JsonPropertyName("map_vote_mode")]
    public MapVoteMode MapVoteMode { get; set; } = MapVoteMode.FollowHost;

    [JsonPropertyName("record_frames")]
    public bool RecordFrames { get; set; } = false;

    [JsonPropertyName("perf_monitor_enabled")]
    public bool PerfMonitorEnabled { get; set; } = true;

    [JsonPropertyName("stall_threshold")]
    public int StallThreshold { get; set; } = 8;

    [JsonPropertyName("show_highlights")]
    public bool ShowHighlights { get; set; } = true;

    [JsonPropertyName("advisor_debounce_ms")]
    public int AdvisorDebounceMs { get; set; } = 150;

    [JsonPropertyName("advisor_secondary_min_prob")]
    public float AdvisorSecondaryMinProb { get; set; } = 0.10f;

    [JsonPropertyName("coop_bot_count")]
    public int CoopBotCount { get; set; } = 0;

    [JsonPropertyName("coop_bot_characters")]
    public string[] CoopBotCharacters { get; set; } = { "SILENT", "DEFECT", "NECROBINDER" };

    public void Normalize()
    {
        if (!Enum.IsDefined(typeof(SpireNetMode), Mode))
        {
            Mode = SpireNetMode.Advisor;
        }
        if (!Enum.IsDefined(typeof(MapVoteMode), MapVoteMode))
        {
            MapVoteMode = MapVoteMode.FollowHost;
        }
        ManifestPath ??= "";
        if (float.IsNaN(Temperature) || float.IsInfinity(Temperature))
        {
            Temperature = 0f;
        }
        Temperature = Math.Clamp(Temperature, 0f, 5f);
        IntraOpThreads = Math.Clamp(IntraOpThreads, 1, 16);
        AdvisorTopK = Math.Clamp(AdvisorTopK, 1, 10);
        StallThreshold = Math.Clamp(StallThreshold, 2, 64);
        AdvisorDebounceMs = Math.Clamp(AdvisorDebounceMs, 50, 2000);
        if (float.IsNaN(AdvisorSecondaryMinProb) || float.IsInfinity(AdvisorSecondaryMinProb))
        {
            AdvisorSecondaryMinProb = 0.10f;
        }
        AdvisorSecondaryMinProb = Math.Clamp(AdvisorSecondaryMinProb, 0.01f, 0.99f);
        CoopBotCount = Math.Clamp(CoopBotCount, 0, VirtualBotIds.MaxBots);
        var normalizedChars = new string[VirtualBotIds.MaxBots];
        for (int i = 0; i < VirtualBotIds.MaxBots; i++)
        {
            string? existing = CoopBotCharacters != null && i < CoopBotCharacters.Length
                ? CoopBotCharacters[i]
                : null;
            normalizedChars[i] = VirtualBotIds.NormalizeCharacterId(existing, i);
        }
        CoopBotCharacters = normalizedChars;
    }
}

using System;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace SpireNetMod.Core.Tokenizer;

public sealed class TokenizerConfig
{
    [JsonPropertyName("pool_children")]
    public bool PoolChildren { get; set; } = true;

    [JsonPropertyName("token_buckets")]
    public int[] TokenBuckets { get; set; } = { 20, 28, 40, 64, 80, 96, 128, 160, 192, 224, 256, 320, 384 };

    [JsonPropertyName("action_align")]
    public int ActionAlign { get; set; } = 8;

    [JsonPropertyName("child_align")]
    public int ChildAlign { get; set; } = 64;

    [JsonPropertyName("public_history")]
    public bool PublicHistory { get; set; } = false;

    [JsonPropertyName("cycle_ban")]
    public bool CycleBan { get; set; } = true;

    [JsonPropertyName("mend_target")]
    public bool MendTarget { get; set; } = true;

    [JsonPropertyName("coop_features")]
    public bool CoopFeatures { get; set; } = true;

    [JsonPropertyName("commit_select")]
    public bool CommitSelect { get; set; } = true;

    [JsonPropertyName("forecast")]
    public bool Forecast { get; set; } = true;

    [JsonPropertyName("calc")]
    public bool Calc { get; set; } = true;

    [JsonPropertyName("removal_rule")]
    public bool RemovalRule { get; set; } = true;

    [JsonPropertyName("removal_ratings")]
    public string? RemovalRatings { get; set; }

    [JsonPropertyName("map_tokens")]
    public string MapTokens { get; set; } = "no_combat";

    [JsonPropertyName("route_summary")]
    public bool RouteSummary { get; set; } = true;

    [JsonPropertyName("second_boss_table")]
    public bool SecondBossTable { get; set; } = true;

    [JsonPropertyName("rules_mode")]
    public string RulesMode { get; set; } = "free";

    [JsonPropertyName("mask_dominated_potion_discard")]
    public bool MaskDominatedPotionDiscard { get; set; } = false;

    [JsonPropertyName("mask_reward_relic_before_card")]
    public bool MaskRewardRelicBeforeCard { get; set; } = true;

    [JsonPropertyName("known_draw_positions")]
    public bool KnownDrawPositions { get; set; } = true;

    [JsonPropertyName("structured_obs")]
    public bool StructuredObs { get; set; } = true;

    [JsonPropertyName("public_inputs_v2")]
    public bool PublicInputsV2 { get; set; } = true;

    public int Bucket(int nTokens)
    {
        for (int i = 0; i < TokenBuckets.Length; i++)
        {
            if (TokenBuckets[i] >= nTokens)
            {
                return TokenBuckets[i];
            }
        }
        return ((nTokens + 63) / 64) * 64;
    }

    public static int Align(int n, int alignment)
    {
        if (alignment <= 1)
        {
            return Math.Max(1, n);
        }
        int rounded = ((n + alignment - 1) / alignment) * alignment;
        return Math.Max(alignment, rounded);
    }

    public static TokenizerConfig FromJson(JsonElement element)
    {
        return element.Deserialize<TokenizerConfig>() ?? new TokenizerConfig();
    }
}

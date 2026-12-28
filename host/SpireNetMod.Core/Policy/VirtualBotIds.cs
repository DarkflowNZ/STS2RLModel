using System;

namespace SpireNetMod.Core.Policy;

public static class VirtualBotIds
{
    public const ulong BaseNetId = 0x7E57_5012_0000_0000UL;
    public const int MaxBots = 3;

    public static readonly string[] ValidCharacters =
    {
        "IRONCLAD",
        "SILENT",
        "DEFECT",
        "NECROBINDER",
        "REGENT",
    };

    public static readonly string[] DefaultBotCharacters =
    {
        "SILENT",
        "DEFECT",
        "NECROBINDER",
    };

    public static ulong ForSlot(int slotIndex)
    {
        if (slotIndex < 0 || slotIndex >= MaxBots)
        {
            throw new ArgumentOutOfRangeException(nameof(slotIndex), slotIndex, $"Slot index must be in [0, {MaxBots - 1}].");
        }
        return BaseNetId + (ulong)(slotIndex + 1);
    }

    public static bool IsVirtualBot(ulong netId)
    {
        return netId > BaseNetId && netId <= BaseNetId + (ulong)MaxBots;
    }

    public static bool TryGetSlotIndex(ulong netId, out int slotIndex)
    {
        if (IsVirtualBot(netId))
        {
            slotIndex = (int)(netId - BaseNetId - 1);
            return true;
        }
        slotIndex = -1;
        return false;
    }

    public static string NormalizeCharacterId(string? characterId, int slotIndex)
    {
        if (!string.IsNullOrWhiteSpace(characterId))
        {
            string trimmed = characterId.Trim().ToUpperInvariant();
            for (int i = 0; i < ValidCharacters.Length; i++)
            {
                if (string.Equals(ValidCharacters[i], trimmed, StringComparison.Ordinal))
                {
                    return ValidCharacters[i];
                }
            }
        }
        int safeSlot = Math.Clamp(slotIndex, 0, MaxBots - 1);
        return DefaultBotCharacters[safeSlot];
    }

    public static string FormatDisplayName(ulong netId, string? characterId = null)
    {
        if (TryGetSlotIndex(netId, out int slot))
        {
            return string.IsNullOrWhiteSpace(characterId)
                ? $"SpireNet Bot {slot + 1}"
                : $"SpireNet Bot {slot + 1} ({characterId})";
        }
        return $"SpireNet Bot ({netId})";
    }
}

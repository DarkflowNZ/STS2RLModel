using System;
using System.Collections.Generic;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.ControllerInput;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Rewards;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Rewards;

namespace MoreCardRewardAlternatives;

[HarmonyPatch(typeof(CardRewardAlternative), nameof(CardRewardAlternative.Generate), typeof(CardReward))]
internal static class CardRewardAlternativeGeneratePatch
{
    private const string LimitMessage = "More than 2 card reward alternatives are not supported.";

    private static readonly FieldInfo? HotkeysField =
        AccessTools.Field(typeof(CardRewardAlternative), "<Hotkeys>k__BackingField");

    private static readonly ConditionalWeakTable<CardReward, List<CardRewardAlternative>> ActiveLists = new();

    private static IEnumerable<CodeInstruction> Transpiler(IEnumerable<CodeInstruction> instructions)
    {
        List<CodeInstruction> list = new List<CodeInstruction>(instructions);
        bool patched = false;

        for (int i = 0; i < list.Count - 2; i++)
        {
            if (list[i].opcode == OpCodes.Ldstr
                && list[i].operand is string message
                && string.Equals(message, LimitMessage, StringComparison.Ordinal)
                && list[i + 1].opcode == OpCodes.Newobj
                && list[i + 2].opcode == OpCodes.Throw)
            {
                list[i].opcode = OpCodes.Nop;
                list[i].operand = null;
                list[i + 1].opcode = OpCodes.Nop;
                list[i + 1].operand = null;
                list[i + 2].opcode = OpCodes.Nop;
                list[i + 2].operand = null;
                patched = true;
                break;
            }
        }

        if (!patched)
        {
            Log.Warn("[MoreCardRewardAlternatives] Could not locate the >2 alternatives throw in CardRewardAlternative.Generate.");
        }

        return list;
    }

    private static void Postfix(CardReward cardReward, ref IReadOnlyList<CardRewardAlternative>? __result)
    {
        if (__result == null)
        {
            return;
        }

        if (__result.Count > 1 && HotkeysField != null)
        {
            AssignDistinctHotkeys(__result);
        }

        if (cardReward != null)
        {
            List<CardRewardAlternative> shared = ActiveLists.GetOrCreateValue(cardReward);
            if (!ReferenceEquals(shared, __result))
            {
                shared.Clear();
                for (int i = 0; i < __result.Count; i++)
                {
                    shared.Add(__result[i]);
                }
                __result = shared;
            }
        }
    }

    private static void AssignDistinctHotkeys(IReadOnlyList<CardRewardAlternative> alternatives)
    {
        HashSet<string> used = new HashSet<string>(StringComparer.Ordinal);

        for (int i = 0; i < alternatives.Count; i++)
        {
            CardRewardAlternative alt = alternatives[i];
            if (alt.AfterSelected == PostAlternateCardRewardAction.EndSelectionAndDoNotCompleteReward)
            {
                string[] existing = alt.Hotkeys;
                if (existing != null)
                {
                    for (int j = 0; j < existing.Length; j++)
                    {
                        if (!string.IsNullOrEmpty(existing[j]))
                        {
                            used.Add(existing[j]);
                        }
                    }
                }
            }
        }

        string[] pool = GetHotkeyPool();

        for (int i = 0; i < alternatives.Count; i++)
        {
            CardRewardAlternative alt = alternatives[i];
            if (alt.AfterSelected == PostAlternateCardRewardAction.EndSelectionAndDoNotCompleteReward)
            {
                continue;
            }

            string[] existing = alt.Hotkeys;
            bool hasUniqueExisting = existing != null && existing.Length > 0;
            if (hasUniqueExisting)
            {
                for (int j = 0; j < existing!.Length; j++)
                {
                    if (string.IsNullOrEmpty(existing[j]) || used.Contains(existing[j]))
                    {
                        hasUniqueExisting = false;
                        break;
                    }
                }
            }

            if (hasUniqueExisting)
            {
                for (int j = 0; j < existing!.Length; j++)
                {
                    used.Add(existing[j]);
                }
                continue;
            }

            string? assigned = null;
            for (int p = 0; p < pool.Length; p++)
            {
                if (!used.Contains(pool[p]))
                {
                    assigned = pool[p];
                    used.Add(assigned);
                    break;
                }
            }

            if (assigned != null)
            {
                HotkeysField!.SetValue(alt, new[] { assigned });
            }
        }
    }

    private static string[] GetHotkeyPool()
    {
        return new[]
        {
            (string)MegaInput.viewExhaustPileAndTabRight,
            (string)MegaInput.endTurn,
            (string)MegaInput.viewDrawPile,
            (string)MegaInput.viewDiscardPile,
            (string)MegaInput.selectCard1,
            (string)MegaInput.selectCard2,
            (string)MegaInput.selectCard3,
            (string)MegaInput.selectCard4,
            (string)MegaInput.selectCard5,
            (string)MegaInput.selectCard6,
            (string)MegaInput.selectCard7,
            (string)MegaInput.selectCard8,
            (string)MegaInput.selectCard9,
            (string)MegaInput.selectCard10,
        };
    }
}

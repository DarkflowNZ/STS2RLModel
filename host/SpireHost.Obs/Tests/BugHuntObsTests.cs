using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using SpireHost.Boot;
using SpireHost.Driver;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Schema;

namespace SpireHost.Obs.Tests;

public static class BugHuntObsTests
{
    public static object Run(HostSession session, ObsRuntime.Loaded l, out bool ok)
    {
        var results = new List<object>();
        bool allOk = true;

        void Check(string name, Func<(bool pass, string detail)> fn)
        {
            try
            {
                var (pass, detail) = fn();
                results.Add(new { name, ok = pass, detail });
                if (!pass) allOk = false;
            }
            catch (Exception ex)
            {
                results.Add(new { name, ok = false, detail = $"{ex.GetType().Name}: {ex.Message}" });
                allOk = false;
            }
        }

        Check("M-5_ObsEncoder_Begin_ClearsChoiceOfferCellRows", () =>
        {
            string src = ReadRepoFile("host", "SpireHost.Obs", "Encoding", "ObsEncoder.cs");
            bool hasChoice = src.Contains("Array.Fill(_choiceRow, -1)");
            bool hasOffer = src.Contains("Array.Fill(_offerCardRow, -1)");
            bool hasCell = src.Contains("Array.Fill(_cellRow, -1)");
            bool pass = hasChoice && hasOffer && hasCell;
            return (pass, $"choice={hasChoice}, offer={hasOffer}, cell={hasCell}");
        });

        Check("M-6_FrameWriter_Build_GuardsPubTables25And26", () =>
        {
            var fw = new FrameWriter();
            fw.Clear();
            fw.AddPubMapNodeOdds(0, 0, 0, 0, 0, 0, 0);
            bool threw = false;
            try
            {
                fw.Build(forecast: false, calc: false, structuredRefs: false, publicInputsV2: false);
            }
            catch (InvalidOperationException)
            {
                threw = true;
            }
            return (threw, $"threw={threw}");
        });

        Check("M-7_ObsEncoder_Map_ChecksActLowerBound", () =>
        {
            string src = ReadRepoFile("host", "SpireHost.Obs", "Encoding", "ObsEncoder.Map.cs");
            bool pass = src.Contains("act >= 0 && act < history.Count");
            return (pass, $"hasLowerBound={pass}");
        });

        Check("M-8_ObsEncoder_Forecast_EmptyRandomBranchGuard", () =>
        {
            string src = ReadRepoFile("host", "SpireHost.Obs", "Encoding", "ObsEncoder.Forecast.cs");
            bool pass = src.Contains("if (branches.Count == 0)");
            return (pass, $"hasEmptyGuard={pass}");
        });

        Check("L-8_SelectionCapture_InferDeckSourceModel_NotSilentCatch", () =>
        {
            string src = ReadRepoFile("host", "SpireHost.Driver.Combat", "SelectionCapture.cs");
            int idx = src.IndexOf("InferDeckSourceModel", StringComparison.Ordinal);
            string slice = idx >= 0 ? src.Substring(idx, Math.Min(1200, src.Length - idx)) : "";
            bool pass = !slice.Contains("catch\r\n        {\r\n") && !slice.Contains("catch\n        {\n");
            return (pass, $"hasTypedLoggedCatch={pass}");
        });

        Check("L-9_ObsEncoder_Options_NoUnorderedDictFallback", () =>
        {
            string src = ReadRepoFile("host", "SpireHost.Obs", "Encoding", "ObsEncoder.Options.cs");
            int idx = src.IndexOf("TryGetFutureOfPotionsCardType", StringComparison.Ordinal);
            string slice = idx >= 0 ? src.Substring(idx, Math.Min(1200, src.Length - idx)) : "";
            bool pass = !slice.Contains("foreach (KeyValuePair<PotionModel, CardType> kv in map)");
            return (pass, $"noDictIndexFallback={pass}");
        });

        Check("L-10_RunDriver_NoDuplicateResetCalls", () =>
        {
            string src = ReadRepoFile("host", "SpireHost.Driver", "RunDriver.cs");
            string dup = "DrawPileKnowledgePatches.ResetTransientState();\r\n        ctx.DrawKnowledge.Clear();\r\n        DrawPileKnowledgePatches.ResetTransientState();";
            string dupLf = dup.Replace("\r\n", "\n");
            bool pass = !src.Contains(dup) && !src.Contains(dupLf);
            return (pass, $"noDupReset={pass}");
        });

        Check("CALC-H1_M1_KnifeTrap_PerCandidateDynamicBuffer", () =>
        {
            string src = ReadRepoFile("host", "SpireHost.Obs", "Encoding", "ObsEncoder.Calc.cs");
            bool hasPerItem = src.Contains("_kKtShivOff");
            bool noFixed64Cap = !src.Contains("ktCnt < _ktShivDmgBuf.Length");
            bool pass = hasPerItem && noFixed64Cap;
            return (pass, $"perItemOffset={hasPerItem}, noFixed64Cap={noFixed64Cap}");
        });

        Check("CALC-H2_NonGuarded_Kill_GatedByShouldDie", () =>
        {
            string src = ReadRepoFile("host", "SpireHost.Obs", "Encoding", "ObsEncoder.Calc.cs");
            bool pass = src.Contains("kill = false;") && src.Contains("killBeforeAct = false;");
            return (pass, $"gatedByShouldDie={pass}");
        });

        Check("CALC-M2_MaxTaintedPlays_ScalesWithParticleWall", () =>
        {
            string src = ReadRepoFile("host", "SpireHost.Obs", "Encoding", "ObsEncoder.Calc.cs");
            bool pass = !src.Contains("maxTaintedPlays += 12;") && src.Contains("maxPwTainted");
            return (pass, $"scaledParticleWall={pass}");
        });

        Check("CALC-M3_NonActingSeat_DoesNotUnconditionallyApplySandpitLoss", () =>
        {
            string src = ReadRepoFile("host", "SpireHost.Obs", "Encoding", "ObsEncoder.Calc.cs");
            bool pass = !src.Contains("if (!emitFoe)\r\n            {\r\n                lossMin = sandpitEscapeLossMin;") &&
                        !src.Contains("if (!emitFoe)\n            {\n                lossMin = sandpitEscapeLossMin;");
            return (pass, $"noUncondSandpitLoss={pass}");
        });

        Check("CALC-M4_FranticEscape_RespectsMaxSkillsAndFreeBitSkill", () =>
        {
            string src = ReadRepoFile("host", "SpireHost.Obs", "Encoding", "ObsEncoder.Calc.cs");
            int idx = src.IndexOf("if (cc.Model is not FranticEscape)", StringComparison.Ordinal);
            string slice = idx >= 0 ? src.Substring(idx, Math.Min(3000, src.Length - idx)) : "";
            bool pass = slice.Contains("MaxSkills") && slice.Contains("FreeBitSkill");
            return (pass, $"handlesSkillsAndWaiver={pass}");
        });

        Check("CALC-M5_BuildBlockCands_IncludesCloakClaspAndRippleBasin", () =>
        {
            string src = ReadRepoFile("host", "SpireHost.Obs", "Encoding", "ObsEncoder.Calc.cs");
            int idx = src.IndexOf("|| c.IsRepeatableParticleWall", StringComparison.Ordinal);
            string slice = idx >= 0 ? src.Substring(idx, Math.Min(350, src.Length - idx)) : "";
            bool pass = slice.Contains("cloakClasp") && slice.Contains("rippleBasin");
            return (pass, $"mustOptimizeRelics={pass}");
        });

        Check("CALC-L1_ThornsReflect_ChecksPlayerAlive", () =>
        {
            string src = ReadRepoFile("host", "SpireHost.Obs", "Encoding", "ObsEncoder.Calc.cs");
            bool pass = src.Contains("foeCanDie[sf] && !simDead[sf] && totalLoss < playerHp)");
            return (pass, $"checksPlayerAlive={pass}");
        });

        Check("CALC-L2_FoeToKill_GuardsZeroHp", () =>
        {
            string src = ReadRepoFile("host", "SpireHost.Obs", "Encoding", "ObsEncoder.Calc.cs");
            bool pass = !src.Contains("if (toKill != -1)");
            return (pass, $"guardsZeroToKill={pass}");
        });

        Check("CALC-L3_JudgementLoop_NoUnreachableCode", () =>
        {
            string src = ReadRepoFile("host", "SpireHost.Obs", "Encoding", "ObsEncoder.Calc.cs");
            bool pass = !src.Contains("continue; // v0.111.1 has no Judgement card.");
            return (pass, $"noDeadJudgementBody={pass}");
        });

        ok = allOk;
        return new { checks = results };
    }

    private static string ReadRepoFile(params string[] parts)
    {
        string dir = AppContext.BaseDirectory;
        while (!string.IsNullOrEmpty(dir))
        {
            if (Directory.Exists(Path.Combine(dir, "host")) && File.Exists(Path.Combine(dir, "bug_hunt.md")))
            {
                var all = new string[parts.Length + 1];
                all[0] = dir;
                Array.Copy(parts, 0, all, 1, parts.Length);
                return File.ReadAllText(Path.Combine(all));
            }
            dir = Path.GetDirectoryName(dir) ?? "";
        }
        throw new DirectoryNotFoundException("Repository root not found");
    }
}

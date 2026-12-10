/**
 * @fileoverview CLI entrypoint to run one Issues detector arm against the in-memory Production Corpus.
 */

import { writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { scoreIssuesRun } from "../eval/scorer.js";
import { buildProductionCorpus } from "../fixtures/production-corpus.js";
import { resolveSwarmBackend } from "../generators/profiles.js";
import type { SailServiceTier } from "../generators/sail.js";
import { runIssuesAgent } from "../harness/run-issues-agent.js";

function parseArgs(argv: string[]): {
  arm?: string;
  lead?: string;
  subagent?: string;
  mode?: "single" | "swarm";
  serviceTier?: SailServiceTier;
  name?: string;
  persist: boolean;
} {
  let arm: string | undefined;
  let lead: string | undefined;
  let subagent: string | undefined;
  let mode: "single" | "swarm" | undefined;
  let serviceTier: SailServiceTier | undefined;
  let name: string | undefined;
  let persist = true;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (a === "--arm" && argv[i + 1]) arm = argv[++i]!;
    else if (a === "--lead" && argv[i + 1]) lead = argv[++i]!;
    else if (a === "--subagent" && argv[i + 1]) subagent = argv[++i]!;
    else if (a === "--mode" && argv[i + 1]) mode = argv[++i] as "single" | "swarm";
    else if (a === "--service-tier" && argv[i + 1]) serviceTier = argv[++i] as SailServiceTier;
    else if (a === "--name" && argv[i + 1]) name = argv[++i]!;
    else if (a === "--no-persist") persist = false;
  }
  return {
    arm: arm ?? (lead ? undefined : "claude-sonnet-swarm"),
    lead,
    subagent,
    mode,
    serviceTier,
    name,
    persist,
  };
}

async function main(): Promise<void> {
  const parsed = parseArgs(process.argv.slice(2));
  const backend = resolveSwarmBackend({
    arm: parsed.arm,
    lead: parsed.lead,
    subagent: parsed.subagent,
    mode: parsed.mode,
    serviceTier: parsed.serviceTier,
    name: parsed.name,
  });

  const corpus = buildProductionCorpus();
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  const persistDir = parsed.persist ? resolve("../../runs", `${stamp}_${backend.name}`) : undefined;

  const result = await runIssuesAgent({
    corpus,
    backend,
    persistDir,
    log: (msg) => console.log(msg),
  });

  const score = scoreIssuesRun(corpus, result);

  if (persistDir) {
    await writeFile(join(persistDir, "score.json"), JSON.stringify(score, null, 2), "utf8");
  }

  console.log("\n=== SCORE SUMMARY ===");
  console.log(
    JSON.stringify(
      {
        arm: score.armName,
        mode: score.mode,
        status: score.runStatus,
        overallScore: score.overallScore,
        recall: score.recall,
        precision: score.precision,
        f1: score.f1,
        traceRecall: Number(score.traceRecall.toFixed(3)),
        citationPrecision: Number(score.citationPrecision.toFixed(3)),
        splitPass: score.splitPass,
        mergePass: score.mergePass,
        silentFailurePass: score.silentFailurePass,
        resurfacePass: score.resurfacePass,
        trapPassRate: score.trapPassRate,
        swarmStats: score.swarmStats,
        costUsd: Number(score.costUsd.toFixed(4)),
        costBreakdown: {
          lead: Number(result.usage.lead.costUsd.toFixed(4)),
          subagents: Number(result.usage.subagents.costUsd.toFixed(4)),
        },
        durationSec: score.durationSec,
        totalTokens: score.totalTokens,
        falsePositiveIssueIds: score.falsePositiveIssueIds,
        gtDetails: score.gtDetails.map((g) => ({
          gt: g.gtId,
          matched: g.matched,
          actionOk: g.actionCorrect,
          traces: `${g.traceOverlapCount}/${g.gtTraceCount}`,
          notes: g.notes,
        })),
        trapDetails: score.trapDetails.map((t) => ({
          trap: t.trapId,
          passed: t.passed,
          violations: t.violatingIssueIds.length,
          attemptedViolations: t.attemptedWriteViolations,
          notebook: t.recordedInNotebook,
        })),
      },
      null,
      2,
    ),
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

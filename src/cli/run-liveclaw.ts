/**
 * @fileoverview Runs one Issues detector arm (`single` or 2-role `swarm`: Lead -> N Subagents)
 * against a frozen Project A LiveClawBench SQLite corpus, scores it with `issues-bench-score`,
 * and optionally exports the full hierarchical OTLP trace to Judgment Project B.
 *
 * Examples:
 *   corepack pnpm run run:liveclaw -- --arm astra-glm53-swarm
 *   corepack pnpm run run:liveclaw -- --lead astra --subagent ds-flash --max-concurrent 12
 *   corepack pnpm run run:liveclaw -- --arm openai-astra-single
 */

import { execFileSync } from "node:child_process";
import { readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { resolveSwarmBackend } from "../generators/profiles.js";
import type { SailReasoningEffort, SailServiceTier } from "../generators/sail.js";
import { runIssuesAgent } from "../harness/run-issues-agent.js";
import { exportRunToJudgmentOtlp } from "../telemetry/judgment-otlp-exporter.js";

const PROJECT_A_ORG_ID = process.env.JUDGMENT_ORG_ID ?? "org_issues_bench";
const DEFAULT_PROJECT_A_ID = process.env.JUDGMENT_PROJECT_ID ?? "project_issues_bench";

interface CliArgs {
  arm?: string;
  lead?: string;
  subagent?: string;
  mode?: "single" | "swarm";
  serviceTier?: SailServiceTier;
  leadEffort?: SailReasoningEffort;
  subagentEffort?: SailReasoningEffort;
  maxLeadSteps?: number;
  maxLeadTurns?: number;
  maxSubagentSteps?: number;
  maxConcurrentSubagents?: number;
  name?: string;
  outDir?: string;
  sqliteDir?: string;
  manifestPath?: string;
  groundTruthPath?: string;
  projectAId?: string;
  testRunId?: string;
  testCaseId?: string;
  skipExport: boolean;
  judgeMode: "llm" | "rubric";
  llmModel: string;
  llmProvider: "openai" | "anthropic";
  judgePanel?: number;
  judgeSeed?: number;
}

function parseArgs(argv: string[]): CliArgs {
  let arm: string | undefined;
  let lead: string | undefined;
  let subagent: string | undefined;
  let mode: "single" | "swarm" | undefined;
  let serviceTier: SailServiceTier | undefined;
  let leadEffort: SailReasoningEffort | undefined;
  let subagentEffort: SailReasoningEffort | undefined;
  let maxLeadSteps: number | undefined;
  let maxLeadTurns: number | undefined;
  let maxSubagentSteps: number | undefined;
  let maxConcurrentSubagents: number | undefined;
  let name: string | undefined;
  let outDir: string | undefined;
  let sqliteDir: string | undefined;
  let manifestPath: string | undefined;
  let groundTruthPath: string | undefined;
  let projectAId: string | undefined;
  let testRunId: string | undefined;
  let testCaseId: string | undefined;
  let skipExport = false;
  let judgeMode: "llm" | "rubric" = "llm";
  let llmModel = "gpt-5.4-mini";
  let llmProvider: "openai" | "anthropic" = "openai";
  let judgePanel: number | undefined;
  let judgeSeed: number | undefined;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (a === "--arm" && argv[i + 1]) arm = argv[++i]!;
    else if (a === "--lead" && argv[i + 1]) lead = argv[++i]!;
    else if (a === "--subagent" && argv[i + 1]) subagent = argv[++i]!;
    else if (a === "--mode" && argv[i + 1]) mode = argv[++i] as "single" | "swarm";
    else if (a === "--service-tier" && argv[i + 1]) serviceTier = argv[++i] as SailServiceTier;
    else if (a === "--lead-effort" && argv[i + 1]) leadEffort = argv[++i] as SailReasoningEffort;
    else if (a === "--subagent-effort" && argv[i + 1]) subagentEffort = argv[++i] as SailReasoningEffort;
    else if (a === "--max-lead-steps" && argv[i + 1]) maxLeadSteps = Number(argv[++i]!);
    else if (a === "--max-lead-turns" && argv[i + 1]) maxLeadTurns = Number(argv[++i]!);
    else if (a === "--max-subagent-steps" && argv[i + 1]) maxSubagentSteps = Number(argv[++i]!);
    else if (a === "--max-concurrent" && argv[i + 1]) maxConcurrentSubagents = Number(argv[++i]!);
    else if (a === "--name" && argv[i + 1]) name = argv[++i]!;
    else if (a === "--out-dir" && argv[i + 1]) outDir = argv[++i]!;
    else if (a === "--sqlite-dir" && argv[i + 1]) sqliteDir = argv[++i]!;
    else if (a === "--manifest" && argv[i + 1]) manifestPath = argv[++i]!;
    else if (a === "--ground-truth" && argv[i + 1]) groundTruthPath = argv[++i]!;
    else if (a === "--project-a-id" && argv[i + 1]) projectAId = argv[++i]!;
    else if (a === "--test-run-id" && argv[i + 1]) testRunId = argv[++i]!;
    else if (a === "--test-case-id" && argv[i + 1]) testCaseId = argv[++i]!;
    else if (a === "--skip-export") skipExport = true;
    else if (a === "--judge-mode" && argv[i + 1]) judgeMode = argv[++i] as "llm" | "rubric";
    else if (a === "--llm-model" && argv[i + 1]) llmModel = argv[++i]!;
    else if (a === "--llm-provider" && argv[i + 1]) llmProvider = argv[++i] as "openai" | "anthropic";
    else if (a === "--judge-panel" && argv[i + 1]) judgePanel = Number(argv[++i]!);
    else if (a === "--judge-seed" && argv[i + 1]) judgeSeed = Number(argv[++i]!);
  }
  return {
    arm: arm ?? (lead ? undefined : "openai-astra-single"),
    lead,
    subagent,
    mode,
    serviceTier,
    leadEffort,
    subagentEffort,
    maxLeadSteps,
    maxLeadTurns,
    maxSubagentSteps,
    maxConcurrentSubagents,
    name,
    outDir,
    sqliteDir,
    manifestPath,
    groundTruthPath,
    projectAId,
    testRunId,
    testCaseId,
    skipExport,
    judgeMode,
    llmModel,
    llmProvider,
    judgePanel,
    judgeSeed,
  };
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const backend = resolveSwarmBackend({
    arm: args.arm,
    lead: args.lead,
    subagent: args.subagent,
    mode: args.mode,
    serviceTier: args.serviceTier,
    leadEffort: args.leadEffort,
    subagentEffort: args.subagentEffort,
    name: args.name,
  });

  const repoRoot = resolve("../..");
  const resolvedManifest = args.manifestPath
    ? resolve(repoRoot, args.manifestPath)
    : join(repoRoot, "data/v5/manifest.json");
  const resolvedGroundTruth = args.groundTruthPath
    ? resolve(repoRoot, args.groundTruthPath)
    : join(repoRoot, "data/v5/ground_truth.json");
  const projectAId = args.projectAId ?? DEFAULT_PROJECT_A_ID;

  const manifest = JSON.parse(await readFile(resolvedManifest, "utf8")) as {
    stats: { window_start: string; window_end: string };
  };

  const sqliteDir = args.sqliteDir
    ? resolve(repoRoot, args.sqliteDir)
    : join(repoRoot, ".cache/liveclaw_v5_db_behaviors_10pct");
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  const persistDir = args.outDir
    ? resolve(repoRoot, args.outDir)
    : join(repoRoot, "runs", `liveclaw_${stamp}_${backend.name}`);

  const result = await runIssuesAgent({
    sqliteCorpus: {
      sqliteDir,
      organizationId: PROJECT_A_ORG_ID,
      projectId: projectAId,
      windowStart: manifest.stats.window_start,
      windowEnd: manifest.stats.window_end,
    },
    backend,
    persistDir,
    maxLeadSteps: args.maxLeadSteps ?? (backend.mode === "single" ? 90 : 16),
    maxLeadTurns: args.maxLeadTurns ?? 8,
    maxSubagentSteps: args.maxSubagentSteps ?? 25,
    maxConcurrentSubagents: args.maxConcurrentSubagents,
    log: (msg) => console.log(msg),
  });

  const predPath = join(persistDir, "predictions.json");
  const llmScorePath = join(persistDir, "score_llm.json");
  const rubricScorePath = join(persistDir, "score_rubric.json");

  let evalScore: Record<string, unknown> | undefined;
  try {
    execFileSync(
      "uv",
      [
        "run",
        "issues-bench-score",
        "--ground-truth",
        resolvedGroundTruth,
        "--predictions",
        predPath,
        "--judge-mode",
        "rubric",
        "--out-json",
        rubricScorePath,
      ],
      { cwd: repoRoot, stdio: "pipe" },
    );
    evalScore = JSON.parse(await readFile(rubricScorePath, "utf8")) as Record<string, unknown>;

    if (args.judgeMode === "llm") {
      const llmArgs = [
        "run",
        "issues-bench-score",
        "--ground-truth",
        resolvedGroundTruth,
        "--predictions",
        predPath,
        "--judge-mode",
        "llm",
        "--llm-provider",
        args.llmProvider,
        "--llm-model",
        args.llmModel,
        "--out-json",
        llmScorePath,
      ];
      if (args.judgePanel !== undefined) llmArgs.push("--judge-panel", String(args.judgePanel));
      if (args.judgeSeed !== undefined) llmArgs.push("--judge-seed", String(args.judgeSeed));
      execFileSync("uv", llmArgs, { cwd: repoRoot, stdio: "pipe" });
      evalScore = JSON.parse(await readFile(llmScorePath, "utf8")) as Record<string, unknown>;
    }
  } catch (err) {
    console.error("[score] official scorer failed:", err instanceof Error ? err.message : String(err));
  }

  let otlpExport: Record<string, unknown> | null = null;
  const evalProjectId = process.env.JUDGMENT_EVAL_PROJECT_ID;
  const evalApiKey = process.env.JUDGMENT_EVAL_API_KEY;
  const apiUrl = process.env.JUDGMENT_API_URL ?? "https://api.judgmentlabs.ai";

  if (!args.skipExport && evalProjectId && evalApiKey && result._agentCaptures) {
    try {
      const exp = await exportRunToJudgmentOtlp({
        apiUrl,
        apiKey: evalApiKey,
        projectId: evalProjectId,
        environment: "eval",
        testRunId: args.testRunId,
        testCaseId: args.testCaseId,
        corpusProjectId: projectAId,
        runResult: result,
        agentCaptures: result._agentCaptures,
        evalScore,
      });
      otlpExport = {
        ...exp,
        url: `https://app.judgmentlabs.ai/org/${PROJECT_A_ORG_ID}/project/${evalProjectId}/monitoring/traces/${exp.traceId}`,
      };
      await writeFile(join(persistDir, "otlp_export.json"), JSON.stringify(otlpExport, null, 2), "utf8");
      console.log(
        `[otlp] exported ${exp.spansExported} spans (${exp.batchesSent} batch(es), ${(exp.compressedBytes / 1024).toFixed(1)} KB gz) -> trace_id=${exp.traceId}`,
      );
    } catch (err) {
      console.error("[otlp] export failed:", err instanceof Error ? err.message : String(err));
    }
  }

  const summary = {
    arm: result.armName,
    mode: result.mode,
    status: result.runStatus,
    ...(result.errorMessage ? { errorMessage: result.errorMessage } : {}),
    backend: {
      lead: backend.lead,
      subagent: backend.subagent,
    },
    issuesCreated: result.createdIssueIds.length,
    durationSec: Number((result.durationMs / 1000).toFixed(1)),
    costUsd: Number(result.usage.total.costUsd.toFixed(4)),
    costBreakdown: {
      lead: Number(result.usage.lead.costUsd.toFixed(4)),
      subagents: Number(result.usage.subagents.costUsd.toFixed(4)),
    },
    totalTokens: result.usage.total.totalTokens,
    subagentsSpawned: result.swarmMembers.filter((m) => m.role === "subagent").length,
    failedSubagents: result.swarmMembers.filter((m) => m.role === "subagent" && (m.state === "failed" || Boolean(m.error))).length,
    swarmMessages: result.swarmMessages.length,
    blackboard: result.blackboard
      ? {
          version: result.blackboard.version,
          activeEntries: result.blackboard.entries.length,
          deletedCount: result.blackboard.deletedCount,
          rejectedWritesCount: result.blackboard.rejectedWritesCount,
        }
      : null,
    rejectedWriteAttempts: result.rejectedWriteAttempts.length,
    scoreSummary: (evalScore as { summary?: unknown } | undefined)?.summary ?? null,
    diagnostics: (evalScore as { diagnostics?: unknown } | undefined)?.diagnostics ?? null,
    otlpExport,
    persistDir,
  };

  await writeFile(join(persistDir, "arm_summary.json"), JSON.stringify(summary, null, 2), "utf8");
  console.log("\n=== LIVECLAW ARM SUMMARY ===");
  console.log(JSON.stringify(summary, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

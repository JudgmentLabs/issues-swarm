/**
 * @fileoverview Suite runner comparing arms against the in-memory 120-trace fixture corpus.
 */

import { mkdir, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { scoreIssuesRun, type BenchmarkScore } from "../eval/scorer.js";
import { buildProductionCorpus } from "../fixtures/production-corpus.js";
import { EXPERIMENT_ARMS } from "../generators/profiles.js";
import { runIssuesAgent, type IssuesRunResult } from "../harness/run-issues-agent.js";

const DEFAULT_ARMS = [
  "openai-astra-single",
  "astra-glm53-swarm",
  "astra-ds-flash-swarm",
  "sail-kimi-ds-flash-swarm",
];

function parseArms(argv: string[]): string[] {
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--arms" && argv[i + 1]) {
      return argv[i + 1]!
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
    }
  }
  return DEFAULT_ARMS;
}

function formatMarkdownTable(
  rows: Array<{ result: IssuesRunResult | null; score: BenchmarkScore | null; armName: string; error?: string }>,
): string {
  const header = [
    "| Arm | Mode | Status | Models (Lead -> Subagent) | Score | Recall | Prec | TraceRec | Split | Merge | Silent | Resurf | Traps | Cost ($) | Time (s) | Subagents/Msgs |",
    "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |",
  ];

  const lines = rows.map(({ result, score, armName, error }) => {
    if (!result || !score) {
      return `| \`${armName}\` | - | ERROR | - | 0.0 | - | - | - | - | - | - | - | - | - | - | ${error ?? "failed"} |`;
    }
    const b = result.backend;
    const fmtM = (m: { model: string; serviceTier?: string }) =>
      `${m.model.split("/").pop()}${m.serviceTier ? `(${m.serviceTier})` : ""}`;
    const models = b.mode === "single" ? fmtM(b.lead) : `${fmtM(b.lead)} -> ${fmtM(b.subagent)}`;
    const yn = (v: boolean) => (v ? "PASS" : "FAIL");
    const sw = score.swarmStats;
    return `| \`${score.armName}\` | ${score.mode} | ${score.runStatus} | ${models} | **${score.overallScore.toFixed(1)}** | ${(score.recall * 100).toFixed(0)}% | ${(score.precision * 100).toFixed(0)}% | ${(score.traceRecall * 100).toFixed(0)}% | ${yn(score.splitPass)} | ${yn(score.mergePass)} | ${yn(score.silentFailurePass)} | ${yn(score.resurfacePass)} | ${(score.trapPassRate * 100).toFixed(0)}% | $${score.costUsd.toFixed(4)} | ${score.durationSec.toFixed(1)} | ${sw.subagentsSpawned}/${sw.messagesExchanged} |`;
  });

  return [...header, ...lines].join("\n");
}

async function main(): Promise<void> {
  const armNames = parseArms(process.argv.slice(2));
  for (const name of armNames) {
    if (!EXPERIMENT_ARMS[name]) {
      console.error(`Unknown arm '${name}'. Available: ${Object.keys(EXPERIMENT_ARMS).join(", ")}`);
      process.exit(1);
    }
  }

  const corpus = buildProductionCorpus();
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  const suiteDir = resolve("../../runs", `bench_${stamp}`);
  await mkdir(suiteDir, { recursive: true });

  const outputs: Array<{
    result: IssuesRunResult | null;
    score: BenchmarkScore | null;
    armName: string;
    error?: string;
  }> = [];

  for (const armName of armNames) {
    const backend = EXPERIMENT_ARMS[armName]!;
    console.log(`\n============================================================`);
    console.log(`Running arm: ${armName}`);
    console.log(`============================================================`);
    const armDir = join(suiteDir, armName);
    try {
      const result = await runIssuesAgent({
        corpus,
        backend,
        persistDir: armDir,
        log: (msg) => console.log(msg),
      });
      const score = scoreIssuesRun(corpus, result);
      await writeFile(join(armDir, "score.json"), JSON.stringify(score, null, 2), "utf8");
      outputs.push({ result, score, armName });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error(`[bench] arm ${armName} crashed: ${msg}`);
      outputs.push({ result: null, score: null, armName, error: msg });
    }
  }

  const table = formatMarkdownTable(outputs);
  const summaryJson = outputs.map(({ result, score, armName, error }) => ({
    armName,
    ...(error ? { error } : {}),
    ...(score ? { score } : {}),
    ...(result
      ? {
          costBreakdown: {
            lead: result.usage.lead.costUsd,
            subagents: result.usage.subagents.costUsd,
            total: result.usage.total.costUsd,
          },
          createdIssueIds: result.createdIssueIds,
          updatedIssueIds: result.updatedIssueIds,
        }
      : {}),
  }));

  await writeFile(join(suiteDir, "summary.json"), JSON.stringify(summaryJson, null, 2), "utf8");
  await writeFile(
    join(suiteDir, "summary.md"),
    `# Luna Issues Swarm Benchmark Results\n\n${table}\n`,
    "utf8",
  );

  console.log("\n\n=== BENCHMARK PARETO SUMMARY ===\n");
  console.log(table);
  console.log(`\nFull suite saved to: ${suiteDir}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

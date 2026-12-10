/**
 * @fileoverview Two-Stage Agentic Semantic Map-Reduce Runner for Production Issue Detection.
 *
 * Stage 1 (Map — high fan-out cheap open-weight Sail workers or closed baselines):
 *   Reads 100% of raw traces in workflow-coherent batches (~8 traces/batch) and extracts
 *   structured anomaly records with exact verbatim evidence & trace/span IDs.
 *
 * Stage 2 (Agentic Reduce + Verify — lean Frontier / Mid / Kimi Luna agent):
 *   Receives the complete materialized Stage-1 Map index, uses full read-only SQLite
 *   telemetry tools (`sql_query`, `search_spans`, `get_trace`, `get_span`) to merge
 *   cross-workflow manifestations, adversarially filter Map false alarms against raw spans
 *   and passing baselines, and batch-persist verified Production Issues under the EXACT
 *   same frozen `<issue_standard>` as Single-Agent and Swarm arms.
 */

import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { projectControl, type Block, type Control, type JsonObject } from "@luna/core";
import { AnthropicGenerator } from "@luna/generator-anthropic";
import { OpenAIGenerator } from "@luna/generator-openai";
import { FilesystemHarness } from "@luna/harness-filesystem";
import { LocalHarness } from "@luna/harness-local";
import { DefaultResolver } from "@luna/resolver-default";
import { Registry } from "@luna/serializable";
import { aggregateBlocksUsage, sumUsageTotals } from "../generators/cost.js";
import { toLunaGeneratorConfig, type SwarmBackendConfig } from "../generators/profiles.js";
import { SailGenerator, type SailReasoningEffort } from "../generators/sail.js";
import { BoundedResolver } from "../harness/bounded-resolver.js";
import type { IssuesRunResult, SqliteCorpusConfig } from "../harness/run-issues-agent.js";
import {
  buildRunUserPrompt,
  PRODUCTION_ISSUES_NOTEBOOK_PATH,
  SHARED_ISSUE_STANDARD,
} from "../prompts/issues-playbook.js";
import { IssuesStore } from "../store/issues-store.js";
import { JudgmentTelemetryDB } from "../store/telemetry-db.js";
import {
  countGeneratedBlocks,
  endedTurnOnToolCalls,
  extractAssistantText,
  type AnyLunaHarness,
} from "../swarm/runtime.js";
import {
  createJudgmentReadToolProvider,
  createJudgmentWriteToolProvider,
} from "../tools/judgment-tools.js";
import { runCombinePhase, type CombinedCandidate } from "./combine.js";
import { runMapPhase, type MapFinding } from "./map-worker.js";
import { buildMapBatchesFromSqlite } from "./trace-digest.js";

export interface RunMapReduceOptions {
  readonly sqliteCorpus: SqliteCorpusConfig;
  readonly backend: SwarmBackendConfig;
  readonly persistDir?: string;
  readonly mapConcurrency?: number;
  readonly mapEffortOverride?: SailReasoningEffort;
  readonly maxTracesPerBatch?: number;
  readonly maxReducerSteps?: number;
  readonly secrets?: Record<string, string>;
  readonly log?: (msg: string) => void;
}

function collectSecrets(overrides?: Record<string, string>): Record<string, string> {
  const out: Record<string, string> = {};
  if (process.env.OPENAI_API_KEY) out.openai_api_key = process.env.OPENAI_API_KEY;
  if (process.env.ANTHROPIC_API_KEY) out.anthropic_api_key = process.env.ANTHROPIC_API_KEY;
  if (process.env.SAIL_API_KEY) out.sail_api_key = process.env.SAIL_API_KEY;
  if (overrides) Object.assign(out, overrides);
  return out;
}

function buildReducerSystemPrompt(): string {
  return `You are Judgment's Production Issue Detector **Agentic Map-Reduce Synthesizer & Verifier**.
Parallel Map workers have ALREADY read **100% of raw traces** across every workflow in this evidence window and extracted structured per-batch candidate findings below.

<sql_schema>
SQL dialect is SQLite (use \`LIKE\`, \`LOWER()\`, \`json_extract()\`, \`json_each()\`; timestamps use \`started_at\`):
- \`telemetry.traces\` — trace-level records including status, duration, input, output, metadata, and \`attributes_json\`
- \`telemetry.spans\` — span-level tree (agent, llm, tool, retrieval, chain) with \`span_name\`, \`status\`, \`tool_status\`, \`tool_error_code\`, \`input\`, \`output\`, \`error_message\`, \`duration_ms\`, \`cost_usd\`, \`attributes_json\`
- \`telemetry.scores\`, \`config.judges\`, \`config.behaviors\` — judge definitions, behavior labels, and per-trace/span verdicts (when configured)
- \`conversations.observations\` — LLM turn observations linked by \`trace_id\` and \`span_id\`
</sql_schema>

<context_hygiene>
- Keep SQL queries compact and aggregated (\`COUNT(*)\`, \`GROUP BY\`, \`SUBSTR(col, 1, 200)\`, \`LIMIT\`).
- Use targeted \`sql_query\`, \`search_spans\`, \`get_trace\`, and \`get_span\` calls to **verify**, **deduplicate**, and **measure true corpus-wide recurrence** of the Stage-1 Map findings — do NOT re-scan the entire corpus blindly from scratch.
- Batch-persist all verified Production Issues together via \`batch_create_issues\` rather than one per turn.
</context_hygiene>

${SHARED_ISSUE_STANDARD}

<mapreduce_reduce_protocol>
Execute a **lean, fast, HIGH-PRECISION Final Verification & Persistence pass (target: 4–7 steps total — do NOT re-investigate the entire corpus from scratch!)**:
1. **Governance Check (Step 1):** Call \`list_issues\` and \`read_memory_files(["${PRODUCTION_ISSUES_NOTEBOOK_PATH}"])\` once.
2. **Targeted Spot-Verification (Steps 2–4):** The Stage-2a Tree Combiner has ALREADY merged all Stage-1 Map findings from 100% of traces into the compact candidate slate below (each with verbatim evidence, \`trace_id\`s, and \`span_id\`s).
   - For candidates already backed by \`>= 3\` verified traces and concrete verbatim mechanisms, do NOT waste extra steps re-dumping every trace — only run **1–3 batched SQL / \`get_span\` checks** to:
     (a) confirm true corpus recurrence for \`verify_recurrence\` / low-count (1–2 trace) candidates,
     (b) verify any ambiguous or suspicious candidate against raw spans & passing baselines so benign self-recovered retries, expected sandbox/demo behavior, or minor stylistic quirks are **DROPPED**, and
     (c) make sure cross-workflow manifestations of the same root cause are merged into ONE issue and no single workflow defect is over-split into overlapping cards.
3. **Batch-Persist & Close (Steps 5–7):** Call \`batch_create_issues\` ONCE to persist ALL confirmed systemic issues (preserving exact verbatim tool/endpoint/command/table/value/error evidence and verified \`trace_id\` / \`span_id\` citations up to 10), write any confirmed 1–2 trace below-bar items to \`${PRODUCTION_ISSUES_NOTEBOOK_PATH}\`, and finish with \`## N issues detected\`.
</mapreduce_reduce_protocol>`;
}

function formatCombinedCandidatesForReducer(
  candidates: readonly CombinedCandidate[],
  rawFindingsCount: number,
  corpusSummaryText: string,
): string {
  const lines: string[] = [
    "## Stage-1 Map + Stage-2a Tree-Combined Candidate Slate",
    corpusSummaryText,
    `Stage-1 raw batch findings: ${rawFindingsCount} -> Stage-2a deduplicated candidates: ${candidates.length}`,
    "",
  ];
  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i]!;
    lines.push(
      `[${i + 1}] (${c.severity}, hint=${c.disposition_hint}) observed_traces=${c.total_observed_traces} | workflows=[${c.workflows.slice(0, 6).join(", ")}${c.workflows.length > 6 ? `, +${c.workflows.length - 6}` : ""}] | title="${c.title}"`,
    );
    lines.push(`    mechanism: ${c.mechanism}`);
    if (c.baseline_comparison) lines.push(`    baseline: ${c.baseline_comparison}`);
    lines.push(`    trace_ids(${c.affected_trace_ids.length}): ${c.affected_trace_ids.join(", ")}`);
    if (c.key_span_ids.length > 0) lines.push(`    span_ids: ${c.key_span_ids.join(", ")}`);
  }
  return lines.join("\n");
}

/**
 * Deterministically compacts Stage-1 Map findings by clustering identical
 * `(workflow_set, anomaly_key)` entries across batches of the same workflow so
 * the Reducer gets 100% of signal with zero redundant repetition.
 */
function formatMapFindingsForReducer(
  findings: readonly MapFinding[],
  corpusSummaryText: string,
  maxChars = 110_000,
): string {
  interface Cluster {
    key: string;
    workflows: Set<string>;
    titles: Set<string>;
    mechanisms: string[];
    traceIds: Set<string>;
    spanIds: Set<string>;
    severities: Set<string>;
    baselines: Set<string>;
    crossWorkflow: boolean;
    batchCount: number;
  }

  const clusters = new Map<string, Cluster>();
  for (const f of findings) {
    const wfTag = f.workflows.length === 1 ? f.workflows[0]! : "mixed";
    const clusterId = f.is_cross_workflow_signal
      ? `global::${f.anomaly_key}`
      : `${wfTag}::${f.anomaly_key}`;
    let c = clusters.get(clusterId);
    if (!c) {
      c = {
        key: f.anomaly_key,
        workflows: new Set(),
        titles: new Set(),
        mechanisms: [],
        traceIds: new Set(),
        spanIds: new Set(),
        severities: new Set(),
        baselines: new Set(),
        crossWorkflow: f.is_cross_workflow_signal,
        batchCount: 0,
      };
      clusters.set(clusterId, c);
    }
    for (const w of f.workflows) c.workflows.add(w);
    c.titles.add(f.title);
    if (c.mechanisms.length < 3 && !c.mechanisms.includes(f.mechanism)) {
      c.mechanisms.push(f.mechanism);
    }
    for (const tid of f.affected_trace_ids) c.traceIds.add(tid);
    for (const sid of f.key_span_ids) c.spanIds.add(sid);
    c.severities.add(f.severity);
    if (f.baseline_comparison) c.baselines.add(f.baseline_comparison);
    if (f.is_cross_workflow_signal) c.crossWorkflow = true;
    c.batchCount += 1;
  }

  const sevRank = (s: Set<string>): number =>
    s.has("critical") ? 4 : s.has("high") ? 3 : s.has("medium") ? 2 : 1;

  // Sort by affected trace count desc, then severity desc
  const sorted = Array.from(clusters.values()).sort(
    (a, b) =>
      b.traceIds.size - a.traceIds.size ||
      sevRank(b.severities) - sevRank(a.severities) ||
      a.key.localeCompare(b.key),
  );

  const lines: string[] = [
    "## Stage-1 Full-Corpus Semantic Map Summary",
    corpusSummaryText,
    `Raw batch findings extracted: ${findings.length} -> pre-grouped into ${sorted.length} candidate clusters`,
    "",
    "### Candidate Clusters (sorted by distinct affected trace count)",
  ];

  let curChars = lines.join("\n").length;
  let included = 0;

  for (let i = 0; i < sorted.length; i++) {
    const c = sorted[i]!;
    const tids = Array.from(c.traceIds);
    const sids = Array.from(c.spanIds).slice(0, 6);
    const wfs = Array.from(c.workflows).slice(0, 6).join(", ");
    const sev = c.severities.has("critical")
      ? "critical"
      : c.severities.has("high")
        ? "high"
        : c.severities.has("medium")
          ? "medium"
          : "low";
    const block = [
      `[${i + 1}] (${sev}${c.crossWorkflow ? ", cross-workflow" : ""}) traces=${tids.length} batches=${c.batchCount} | workflows=[${wfs}${c.workflows.size > 6 ? `, +${c.workflows.size - 6} more` : ""}] | title="${Array.from(c.titles)[0]}"`,
      `    mechanism: ${c.mechanisms.join(" // ").slice(0, 650)}`,
      ...(c.baselines.size > 0
        ? [`    baseline: ${Array.from(c.baselines)[0]!.slice(0, 200)}`]
        : []),
      `    trace_ids(${tids.length}): ${tids.slice(0, 12).join(", ")}${tids.length > 12 ? ` (+${tids.length - 12} more)` : ""}`,
      ...(sids.length > 0 ? [`    span_ids: ${sids.join(", ")}`] : []),
    ].join("\n");

    if (curChars + block.length + 2 > maxChars) {
      lines.push(`... (${sorted.length - included} lower-count single-trace clusters truncated for context budget) ...`);
      break;
    }
    lines.push(block);
    curChars += block.length + 2;
    included += 1;
  }

  return lines.join("\n");
}

export async function runIssuesMapReduce(opts: RunMapReduceOptions): Promise<IssuesRunResult> {
  const started = Date.now();
  const meta = opts.sqliteCorpus;
  const db = JudgmentTelemetryDB.openReadOnlyDir(meta.sqliteDir);
  const issuesStore = new IssuesStore({
    db,
    initialIssues: meta.initialIssues ?? [],
    initialMemoryFiles: meta.initialMemoryFiles ?? {},
    now: () => meta.windowEnd,
  });

  opts.log?.(
    `[run] starting arm=${opts.backend.name} mode=mapreduce mapper=${opts.backend.subagent.model}${opts.backend.subagent.serviceTier ? `@${opts.backend.subagent.serviceTier}` : ""} reducer=${opts.backend.lead.model}${opts.backend.lead.serviceTier ? `@${opts.backend.lead.serviceTier}` : ""}`,
  );

  // Stage 1: Build workflow-coherent trace batches & run parallel Semantic Map
  const { batches, corpusSummaryText } = buildMapBatchesFromSqlite(meta.sqliteDir, {
    maxTracesPerBatch: opts.maxTracesPerBatch ?? 5,
  });

  const mapResult = await runMapPhase({
    batches,
    mapModel: opts.backend.subagent,
    mapEffortOverride: opts.mapEffortOverride ?? "low",
    concurrency: opts.mapConcurrency,
    log: opts.log,
  });

  if (mapResult.batchesFailed > Math.max(5, Math.floor(mapResult.batchesTotal * 0.1))) {
    db.close();
    throw new Error(
      `Map phase aborted: ${mapResult.batchesFailed}/${mapResult.batchesTotal} batches failed (check API key/credits). Refusing to run Reducer on incomplete Map index.`,
    );
  }

  // Stage 2a: Tree Combiner on the cheap Map model (1 non-tool call, ~$0.01–$0.03, ZERO truncation!)
  const combineResult = await runCombinePhase({
    findings: mapResult.findings,
    combineModel: opts.backend.subagent,
    corpusSummaryText,
    effortOverride: opts.mapEffortOverride ?? "low",
    log: opts.log,
  });

  const combinedMapUsage = sumUsageTotals([mapResult.usage, combineResult.usage]);

  if (opts.persistDir) {
    await mkdir(opts.persistDir, { recursive: true });
    await writeFile(
      join(opts.persistDir, "map_findings.json"),
      JSON.stringify(
        {
          mapModel: opts.backend.subagent,
          batchesTotal: mapResult.batchesTotal,
          batchesSucceeded: mapResult.batchesSucceeded,
          batchesFailed: mapResult.batchesFailed,
          durationMs: mapResult.durationMs,
          usage: mapResult.usage,
          combineDurationMs: combineResult.durationMs,
          combineUsage: combineResult.usage,
          combinedCandidatesCount: combineResult.candidates.length,
          combinedCandidates: combineResult.candidates,
          findingsCount: mapResult.findings.length,
          findings: mapResult.findings,
        },
        null,
        2,
      ),
      "utf8",
    );
  }

  // Stage 2: Lean Agentic Reducer with full read-only SQLite + write tools
  const secrets = collectSecrets(opts.secrets);
  const toolsCtx = {
    db,
    issuesStore,
    log: opts.log,
  };
  const JudgmentReadToolProvider = createJudgmentReadToolProvider(toolsCtx);
  const JudgmentWriteToolProvider = createJudgmentWriteToolProvider(toolsCtx);

  const registry = new Registry()
    .add(OpenAIGenerator)
    .add(AnthropicGenerator)
    .add(SailGenerator)
    .add(DefaultResolver)
    .add(BoundedResolver)
    .add(JudgmentReadToolProvider)
    .add(JudgmentWriteToolProvider);

  const reportError = (error: unknown, failure: { code: string; message: string }) => {
    opts.log?.(`  [luna-error] ${failure.code}: ${failure.message} (${String(error)})`);
  };

  let harness: AnyLunaHarness;
  if (opts.persistDir) {
    const lunaStateDir = join(opts.persistDir, "luna-state");
    await mkdir(lunaStateDir, { recursive: true });
    harness = new FilesystemHarness({ dir: lunaStateDir, registry });
  } else {
    harness = new LocalHarness({ registry, reportError });
  }

  const reducerId = `reducer_${opts.backend.name}_${Date.now()}`;
  const reducerMaxSteps = opts.maxReducerSteps ?? 8;
  const systemPrompt = buildReducerSystemPrompt();
  const generator = toLunaGeneratorConfig(opts.backend.lead, systemPrompt);

  let runStatus: "completed" | "failed" | "cancelled" = "completed";
  let errorMessage: string | undefined;
  let reducerBlocks: readonly Block[] = [];
  let finalReport = "";
  const reducerStarted = Date.now();

  const keepAlive = setInterval(() => {}, 10_000);
  try {
    await harness.create({
      agentId: reducerId,
      secrets,
      blocks: [
        {
          items: [
            {
              type: "control",
              data: {
                generator: generator as { $id: `generator:${string}`; $args: JsonObject },
                resolver: {
                  $id: "resolver:bounded",
                  $args: {
                    maxSteps: reducerMaxSteps,
                    maxTotalSteps: reducerMaxSteps + 12,
                  },
                },
                toolProviders: [
                  { $id: "toolprovider:judgment-read", $args: {} },
                  { $id: "toolprovider:judgment-write", $args: {} },
                ],
                execution: {
                  retry: {
                    maxAttempts: 6,
                    initialDelayMs: 2_000,
                    maxDelayMs: 20_000,
                    backoffMultiplier: 2,
                    jitterRatio: 0.25,
                  },
                },
              },
            },
          ],
        },
      ],
    });

    const baseUserPrompt = buildRunUserPrompt({
      organizationId: meta.organizationId,
      projectId: meta.projectId,
      windowStart: meta.windowStart,
      windowEnd: meta.windowEnd,
    });
    const mapDigest =
      !combineResult.usedFallback && combineResult.candidates.length > 0
        ? formatCombinedCandidatesForReducer(
            combineResult.candidates,
            mapResult.findings.length,
            corpusSummaryText,
          )
        : formatMapFindingsForReducer(mapResult.findings, corpusSummaryText);
    const fullUserPrompt = `${baseUserPrompt}\n\n${mapDigest}`;

    opts.log?.(
      `  [reduce] starting agentic reducer on ${opts.backend.lead.model}${opts.backend.lead.serviceTier ? `@${opts.backend.lead.serviceTier}` : ""} (max_steps=${reducerMaxSteps}, map_digest_chars=${mapDigest.length})...`,
    );

    const { run } = await harness.start({
      agentId: reducerId,
      idempotencyKey: `reduce_${reducerId}_1`,
      blocks: [{ items: [{ type: "message", data: { role: "user", content: fullUserPrompt } }] }],
    });

    for await (const observed of harness.observe({ agentId: reducerId, runId: run.id })) {
      if (observed.durable && observed.event.type === "run-updated") {
        const r = observed.event.run;
        if (r.status === "failed") {
          runStatus = "failed";
          errorMessage = r.failure.message;
        } else if (r.status === "cancelled") {
          runStatus = "cancelled";
        }
      }
    }

    let snapshot = await harness.get({ agentId: reducerId });
    reducerBlocks = snapshot.blocks;
    finalReport = extractAssistantText(reducerBlocks);

    // Pit-of-success write-only wrap-up if Reducer hit step cap before persisting
    if (runStatus === "completed" && (endedTurnOnToolCalls(reducerBlocks) || !finalReport)) {
      const prevControl = projectControl(reducerBlocks);
      const lifetimeSteps = countGeneratedBlocks(reducerBlocks);
      const wrapBlocks: Block[] = [];
      if (prevControl) {
        const wrapControl: Control = {
          ...prevControl,
          resolver: {
            $id: "resolver:bounded",
            $args: { maxSteps: 10, maxTotalSteps: lifetimeSteps + 12 },
          },
          toolProviders: prevControl.toolProviders.filter(
            (tp) => tp.$id === "toolprovider:judgment-write",
          ),
        };
        wrapBlocks.push({ items: [{ type: "control", data: wrapControl }] });
      }
      wrapBlocks.push({
        items: [
          {
            type: "message",
            data: {
              role: "user",
              content:
                "You reached your step budget. Immediately persist ALL confirmed systemic issues via `batch_create_issues` (or `update_issue`), record below-bar candidates in `memory/issues_notebook.md`, and close with `## N issues detected`.",
            },
          },
        ],
      });
      opts.log?.(`  [reduce] reducer wrap-up turn starting...`);
      const { run: wrapRun } = await harness.start({
        agentId: reducerId,
        idempotencyKey: `reduce_wrap_${reducerId}_2`,
        blocks: wrapBlocks,
      });
      for await (const observed of harness.observe({ agentId: reducerId, runId: wrapRun.id })) {
        if (observed.durable && observed.event.type === "run-updated") {
          const r = observed.event.run;
          if (r.status === "failed") {
            runStatus = "failed";
            errorMessage = r.failure.message;
          }
        }
      }
      snapshot = await harness.get({ agentId: reducerId });
      reducerBlocks = snapshot.blocks;
      finalReport = extractAssistantText(reducerBlocks);
    }
  } catch (err) {
    runStatus = "failed";
    errorMessage = err instanceof Error ? err.message : String(err);
  } finally {
    clearInterval(keepAlive);
    await harness.shutdown();
    db.close();
  }

  const reducerUsage = aggregateBlocksUsage(reducerBlocks, opts.backend.lead);
  const reducerDurationMs = Date.now() - reducerStarted;
  const totalUsage = sumUsageTotals([reducerUsage, combinedMapUsage]);
  const totalDurationMs = Date.now() - started;

  const persistableResult: IssuesRunResult = {
    armName: opts.backend.name,
    description: opts.backend.description,
    mode: "swarm",
    backend: opts.backend,
    runStatus,
    ...(errorMessage ? { errorMessage } : {}),
    durationMs: totalDurationMs,
    finalReport,
    issues: issuesStore.listIssues(),
    createdIssueIds: [...issuesStore.createdIssueIds],
    updatedIssueIds: [...issuesStore.updatedIssueIds],
    notebookContent: issuesStore.getMemoryContent(PRODUCTION_ISSUES_NOTEBOOK_PATH),
    rejectedWriteAttempts: [...issuesStore.rejectedWriteAttempts],
    swarmMembers: [
      {
        name: "map-workers",
        agentId: `map_${opts.backend.name}`,
        role: "subagent",
        model: opts.backend.subagent.model,
        provider: opts.backend.subagent.provider,
        serviceTier: opts.backend.subagent.serviceTier,
        state: mapResult.batchesFailed === mapResult.batchesTotal ? "failed" : "idle",
        turnsCompleted: mapResult.batchesSucceeded,
        durationMs: mapResult.durationMs,
        usage: combinedMapUsage,
        latestMessagePreview: `Mapped ${mapResult.batchesSucceeded}/${mapResult.batchesTotal} batches -> ${mapResult.findings.length} raw findings -> ${combineResult.candidates.length} combined candidates`,
      },
      {
        name: "reducer",
        agentId: reducerId,
        role: "lead",
        model: opts.backend.lead.model,
        provider: opts.backend.lead.provider,
        serviceTier: opts.backend.lead.serviceTier,
        state: runStatus === "failed" ? "failed" : "idle",
        turnsCompleted: 1,
        durationMs: reducerDurationMs,
        usage: reducerUsage,
        latestMessagePreview: finalReport.slice(0, 600),
      },
    ],
    swarmMessages: [],
    usage: {
      lead: reducerUsage,
      subagents: combinedMapUsage,
      total: totalUsage,
    },
  };

  if (opts.persistDir) {
    await mkdir(opts.persistDir, { recursive: true });
    await writeFile(
      join(opts.persistDir, "result.json"),
      JSON.stringify(persistableResult, null, 2),
      "utf8",
    );
    await writeFile(
      join(opts.persistDir, "predictions.json"),
      JSON.stringify({ arm: opts.backend.name, issues: persistableResult.issues }, null, 2),
      "utf8",
    );
  }

  opts.log?.(
    `[run] finished arm=${opts.backend.name} mode=mapreduce status=${runStatus} in ${(totalDurationMs / 1000).toFixed(1)}s | created=${persistableResult.createdIssueIds.length} updated=${persistableResult.updatedIssueIds.length} | map=$${mapResult.usage.costUsd.toFixed(4)} (${mapResult.batchesSucceeded}/${mapResult.batchesTotal}) reduce=$${reducerUsage.costUsd.toFixed(4)} (${reducerUsage.steps}st) | total_cost=$${totalUsage.costUsd.toFixed(4)}`,
  );

  return persistableResult;
}

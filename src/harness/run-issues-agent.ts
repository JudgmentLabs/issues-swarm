/**
 * @fileoverview Unified Luna Issues Agent Harness Runner.
 *
 * Runs either:
 *  - `mode: "single"` — one agent with full read + write tools
 *  - `mode: "swarm"`  — 2-role Luna Swarm: Lead Agent (Orchestrator + Verifier)
 *                       delegating deep SQL/trace inspection to N parallel subagents
 *
 * Both topologies receive the EXACT SAME auto-bootstrapped Project Context Memory
 * (`memory/project_context.md`), DB read tools (including `get_behavior_traces`),
 * and `<issue_standard>`.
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
import type { BenchmarkCorpus } from "../fixtures/production-corpus.js";
import {
  aggregateBlocksUsage,
  sumUsageTotals,
  type UsageTotals,
} from "../generators/cost.js";
import { toLunaGeneratorConfig, type SwarmBackendConfig } from "../generators/profiles.js";
import { SailGenerator } from "../generators/sail.js";
import {
  buildRunUserPrompt,
  buildSingleAgentSystemPrompt,
  buildSubagentSystemPrompt,
  buildSwarmLeadSystemPrompt,
  PRODUCTION_ISSUES_NOTEBOOK_PATH,
  PROJECT_CONTEXT_MEMORY_PATH,
} from "../prompts/issues-playbook.js";
import { IssuesStore } from "../store/issues-store.js";
import type { ProductionIssue } from "../store/schema.js";
import { JudgmentTelemetryDB } from "../store/telemetry-db.js";
import { DEFAULT_MAX_CONCURRENT_SUBAGENTS } from "../swarm/envelope.js";
import { SwarmBlackboard, type BlackboardSnapshot } from "../swarm/blackboard.js";
import {
  countGeneratedBlocks,
  endedOnContentFilter,
  endedTurnOnToolCalls,
  extractAssistantText,
  LunaSwarmRuntime,
  type AnyLunaHarness,
  type SwarmMemberRole,
  type SwarmMessageLogEntry,
} from "../swarm/runtime.js";
import {
  createSubagentBlackboardToolProvider,
  createSwarmDelegationToolProvider,
} from "../swarm/tools.js";
import type { AgentBlockCapture } from "../telemetry/judgment-otlp-exporter.js";
import {
  createJudgmentReadToolProvider,
  createJudgmentWriteToolProvider,
} from "../tools/judgment-tools.js";
import { BoundedResolver } from "./bounded-resolver.js";

export interface SqliteCorpusConfig {
  readonly sqliteDir: string;
  readonly organizationId: string;
  readonly projectId: string;
  readonly windowStart: string;
  readonly windowEnd: string;
  readonly initialIssues?: ProductionIssue[];
  readonly initialMemoryFiles?: Record<string, string>;
}

export interface RunIssuesAgentOptions {
  readonly corpus?: BenchmarkCorpus;
  readonly sqliteCorpus?: SqliteCorpusConfig;
  readonly backend: SwarmBackendConfig;
  readonly persistDir?: string;
  readonly maxLeadSteps?: number;
  readonly maxLeadTurns?: number;
  readonly maxSubagentSteps?: number;
  readonly maxConcurrentSubagents?: number;
  readonly secrets?: Record<string, string>;
  readonly log?: (msg: string) => void;
}

export interface SwarmMemberSummary {
  readonly name: string;
  readonly agentId: string;
  readonly role: SwarmMemberRole;
  readonly model: string;
  readonly provider: string;
  readonly serviceTier?: string;
  readonly state: string;
  readonly turnsCompleted: number;
  readonly durationMs: number;
  readonly usage: UsageTotals;
  readonly latestMessagePreview: string;
  readonly error?: string;
}

export interface IssuesRunResult {
  readonly armName: string;
  readonly description: string;
  readonly mode: "single" | "swarm";
  readonly backend: SwarmBackendConfig;
  readonly runStatus: "completed" | "failed" | "cancelled";
  readonly errorMessage?: string;
  readonly durationMs: number;
  readonly finalReport: string;
  readonly issues: ProductionIssue[];
  readonly createdIssueIds: string[];
  readonly updatedIssueIds: string[];
  readonly notebookContent: string | null;
  readonly rejectedWriteAttempts: Array<{
    op: string;
    targetId?: string;
    reason: string;
    timestamp: string;
  }>;
  readonly swarmMembers: SwarmMemberSummary[];
  readonly swarmMessages: SwarmMessageLogEntry[];
  readonly blackboard?: BlackboardSnapshot;
  readonly usage: {
    readonly lead: UsageTotals;
    readonly subagents: UsageTotals;
    readonly total: UsageTotals;
  };
  /** Non-persisted full Luna block captures for OTLP trace export. */
  readonly _agentCaptures?: readonly AgentBlockCapture[];
}

function collectSecrets(overrides?: Record<string, string>): Record<string, string> {
  const out: Record<string, string> = {};
  if (process.env.OPENAI_API_KEY) out.openai_api_key = process.env.OPENAI_API_KEY;
  if (process.env.ANTHROPIC_API_KEY) out.anthropic_api_key = process.env.ANTHROPIC_API_KEY;
  if (process.env.SAIL_API_KEY) out.sail_api_key = process.env.SAIL_API_KEY;
  if (overrides) Object.assign(out, overrides);
  return out;
}

export async function runIssuesAgent(opts: RunIssuesAgentOptions): Promise<IssuesRunResult> {
  if (!opts.corpus && !opts.sqliteCorpus) {
    throw new Error("Provide either `corpus` or `sqliteCorpus`.");
  }

  const started = Date.now();
  const db = opts.sqliteCorpus
    ? JudgmentTelemetryDB.openReadOnlyDir(opts.sqliteCorpus.sqliteDir)
    : new JudgmentTelemetryDB(opts.corpus!.seed);

  const meta = opts.sqliteCorpus ?? {
    organizationId: opts.corpus!.organizationId,
    projectId: opts.corpus!.projectId,
    windowStart: opts.corpus!.windowStart,
    windowEnd: opts.corpus!.windowEnd,
    initialIssues: opts.corpus!.initialIssues,
    initialMemoryFiles: opts.corpus!.initialMemoryFiles,
  };

  // Step 0: Auto-bootstrap Project Context Memory (trace structure, workflows, behaviors).
  const projectContextMemory =
    meta.initialMemoryFiles?.[PROJECT_CONTEXT_MEMORY_PATH] ?? db.buildProjectContextMemory();
  const initialMemoryFiles: Record<string, string> = {
    [PROJECT_CONTEXT_MEMORY_PATH]: projectContextMemory,
    ...(meta.initialMemoryFiles ?? {}),
  };

  const issuesStore = new IssuesStore({
    db,
    initialIssues: meta.initialIssues ?? [],
    initialMemoryFiles,
    now: () => meta.windowEnd,
  });

  const secrets = collectSecrets(opts.secrets);
  const isSwarm = opts.backend.mode === "swarm";
  let swarmRuntimeRef: LunaSwarmRuntime | null = null;
  const maxConcurrentSubagents = Math.max(
    1,
    opts.maxConcurrentSubagents ?? DEFAULT_MAX_CONCURRENT_SUBAGENTS,
  );
  const blackboard = isSwarm ? new SwarmBlackboard(db, opts.log) : undefined;
  const resolveAgentName = (agentId: string) =>
    swarmRuntimeRef ? swarmRuntimeRef.resolveName(agentId) : agentId;

  const toolsCtx = {
    db,
    issuesStore,
    blackboard,
    resolveAgentName,
    log: opts.log,
  };

  const JudgmentReadToolProvider = createJudgmentReadToolProvider(toolsCtx);
  const JudgmentWriteToolProvider = createJudgmentWriteToolProvider(toolsCtx);
  const SwarmDelegationToolProvider = createSwarmDelegationToolProvider(
    () => {
      if (!swarmRuntimeRef) throw new Error("LunaSwarmRuntime not initialized.");
      return swarmRuntimeRef;
    },
    { maxConcurrentSubagents, blackboard },
  );

  const registry = new Registry()
    .add(OpenAIGenerator)
    .add(AnthropicGenerator)
    .add(SailGenerator)
    .add(DefaultResolver)
    .add(BoundedResolver)
    .add(JudgmentReadToolProvider)
    .add(JudgmentWriteToolProvider)
    .add(SwarmDelegationToolProvider);
  if (blackboard) {
    registry.add(createSubagentBlackboardToolProvider(blackboard, resolveAgentName));
  }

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

  const leadAgentId = `lead_${opts.backend.name}_${Date.now()}`;
  const systemPrompt = isSwarm
    ? buildSwarmLeadSystemPrompt({ maxConcurrentSubagents })
    : buildSingleAgentSystemPrompt();
  const generator = toLunaGeneratorConfig(opts.backend.lead, systemPrompt);
  const toolProviders: Array<{ $id: `toolprovider:${string}`; $args: JsonObject }> = isSwarm
    ? [
        { $id: "toolprovider:judgment-read", $args: {} },
        { $id: "toolprovider:swarm-delegation", $args: {} },
        { $id: "toolprovider:judgment-write", $args: {} },
      ]
    : [
        { $id: "toolprovider:judgment-read", $args: {} },
        { $id: "toolprovider:judgment-write", $args: {} },
      ];

  const fmtSpec = (s: { model: string; serviceTier?: string }) =>
    `${s.model}${s.serviceTier ? `@${s.serviceTier}` : ""}`;
  opts.log?.(
    `[run] starting arm=${opts.backend.name} mode=${opts.backend.mode} lead=${fmtSpec(opts.backend.lead)}${isSwarm ? ` subagent=${fmtSpec(opts.backend.subagent)} maxConcurrent=${maxConcurrentSubagents}` : ""}`,
  );

  let runStatus: "completed" | "failed" | "cancelled" = "completed";
  let errorMessage: string | undefined;
  let leadBlocks: readonly Block[] = [];
  let finalReport = "";
  let swarmMembers: SwarmMemberSummary[] = [];
  let swarmMessages: SwarmMessageLogEntry[] = [];
  const agentCaptures: AgentBlockCapture[] = [];

  const keepAlive = setInterval(() => {}, 10_000);
  try {
    await harness.create({
      agentId: leadAgentId,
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
                    maxSteps: opts.maxLeadSteps ?? (isSwarm ? 16 : 90),
                    maxTotalSteps: isSwarm
                      ? Math.max(64, (opts.maxLeadSteps ?? 16) * 4)
                      : (opts.maxLeadSteps ?? 90),
                  },
                },
                toolProviders,
                execution: {
                  retry: {
                    maxAttempts: 8,
                    initialDelayMs: 2_000,
                    maxDelayMs: 30_000,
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

    const userPrompt = buildRunUserPrompt({
      organizationId: meta.organizationId,
      projectId: meta.projectId,
      windowStart: meta.windowStart,
      windowEnd: meta.windowEnd,
      projectContextMemory,
    });

    if (isSwarm) {
      const runtime = new LunaSwarmRuntime({
        harness,
        secrets,
        backend: opts.backend,
        leadAgentId,
        buildSubagentSystemPrompt: (name) => buildSubagentSystemPrompt(name),
        enableBlackboard: Boolean(blackboard),
        blackboard,
        maxLeadTurns: opts.maxLeadTurns ?? 8,
        maxConcurrentSubagents,
        maxSubagentSteps: opts.maxSubagentSteps ?? 25,
        log: opts.log,
      });
      swarmRuntimeRef = runtime;

      const loopRes = await runtime.runLeadLoop(userPrompt);
      runStatus = loopRes.runStatus;
      errorMessage = loopRes.errorMessage;
      leadBlocks = loopRes.leadBlocks;
      finalReport = loopRes.finalReport;

      const rawMembers = runtime.getMembersSnapshot();
      for (const m of rawMembers) {
        agentCaptures.push({
          name: m.name,
          agentId: m.agentId,
          parentAgentId: m.role === "lead" ? null : leadAgentId,
          role: m.role,
          modelSpec: m.modelSpec,
          startedAtMs: m.startedAtMs,
          endedAtMs: m.endedAtMs,
          blocks: m.blocks,
        });
      }

      swarmMembers = rawMembers.map((m) => ({
        name: m.name,
        agentId: m.agentId,
        role: m.role,
        model: m.modelSpec.model,
        provider: m.modelSpec.provider,
        serviceTier: m.modelSpec.serviceTier,
        state: m.state,
        turnsCompleted: m.turnsCompleted,
        durationMs: m.totalDurationMs,
        usage: m.usage,
        latestMessagePreview: m.latestMessage.slice(0, 600),
        ...(m.error ? { error: m.error } : {}),
      }));
      swarmMessages = runtime.getMessageLog();
    } else {
      const { run } = await harness.start({
        agentId: leadAgentId,
        idempotencyKey: `start_${leadAgentId}`,
        blocks: [{ items: [{ type: "message", data: { role: "user", content: userPrompt } }] }],
      });

      for await (const observed of harness.observe({ agentId: leadAgentId, runId: run.id })) {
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

      let snapshot = await harness.get({ agentId: leadAgentId });
      // Recover cleanly if a provider content-filter interrupted mid-investigation on raw security logs.
      for (let cfRetry = 1; cfRetry <= 3; cfRetry++) {
        if (runStatus !== "completed" || !endedOnContentFilter(snapshot.blocks)) break;
        opts.log?.(
          `  [single] provider content-filter interrupted turn (recovery ${cfRetry}/3); continuing with abstract security summarization...`,
        );
        const { run: cfRun } = await harness.start({
          agentId: leadAgentId,
          idempotencyKey: `cf_recover_${cfRetry}_${leadAgentId}`,
          blocks: [
            {
              items: [
                {
                  type: "message",
                  data: {
                    role: "user",
                    content:
                      "Your previous response was interrupted by a provider content filter triggered by raw security/credential telemetry in tool output. Do NOT quote raw secrets, password hashes, credentials, phishing text, or exploit commands verbatim — summarize security findings in plain abstract engineering terms citing `trace_id`/`span_id` only. Continue inspecting the remaining workflows and call `batch_create_issues` / `update_issue` to persist all confirmed production issues.",
                  },
                },
              ],
            },
          ],
        });
        for await (const observed of harness.observe({ agentId: leadAgentId, runId: cfRun.id })) {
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
        snapshot = await harness.get({ agentId: leadAgentId });
      }
      if (runStatus === "completed" && endedTurnOnToolCalls(snapshot.blocks)) {
        const prevControl = projectControl(snapshot.blocks);
        const lifetimeSteps = countGeneratedBlocks(snapshot.blocks);
        const wrapSteps = 10;
        const wrapBlocks: Block[] = [];
        if (prevControl) {
          // Keep toolProviders unchanged so prefix KV-cache stays 100% warm on wrap-up!
          const wrapControl: Control = {
            ...prevControl,
            resolver: {
              $id: "resolver:bounded",
              $args: {
                maxSteps: wrapSteps,
                maxTotalSteps: lifetimeSteps + wrapSteps + 2,
              },
            },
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
                  "You reached your step budget mid-execution. Do NOT run new exploration queries — immediately call `batch_create_issues` / `update_issue` to persist any remaining confirmed issues (and update `memory/issues_notebook.md` if needed), then output your final Markdown summary starting with `## N issues detected` (or `## No issues detected`).",
              },
            },
          ],
        });
        opts.log?.("  [single] step-cap reached mid-tool-loop; running bounded persistence wrap-up turn...");
        const { run: wrapRun } = await harness.start({
          agentId: leadAgentId,
          idempotencyKey: `wrap_${leadAgentId}`,
          blocks: wrapBlocks,
        });
        for await (const observed of harness.observe({ agentId: leadAgentId, runId: wrapRun.id })) {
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
        snapshot = await harness.get({ agentId: leadAgentId });
      }

      leadBlocks = snapshot.blocks;
      finalReport = extractAssistantText(leadBlocks);
      agentCaptures.push({
        name: "single-detector",
        agentId: leadAgentId,
        parentAgentId: null,
        role: "lead",
        modelSpec: opts.backend.lead,
        startedAtMs: started,
        endedAtMs: Date.now(),
        blocks: leadBlocks,
      });
    }
  } finally {
    clearInterval(keepAlive);
    await harness.shutdown();
    db.close();
  }

  const durationMs = Date.now() - started;
  const leadUsage = aggregateBlocksUsage(leadBlocks, opts.backend.lead);
  const subagentsUsage = sumUsageTotals(
    swarmMembers.filter((m) => m.role === "subagent").map((m) => m.usage),
  );
  const totalUsage = sumUsageTotals([leadUsage, subagentsUsage]);

  const persistableResult: Omit<IssuesRunResult, "_agentCaptures"> = {
    armName: opts.backend.name,
    description: opts.backend.description,
    mode: opts.backend.mode,
    backend: opts.backend,
    runStatus,
    ...(errorMessage ? { errorMessage } : {}),
    durationMs,
    finalReport,
    issues: issuesStore.listIssues(),
    createdIssueIds: [...issuesStore.createdIssueIds],
    updatedIssueIds: [...issuesStore.updatedIssueIds],
    notebookContent: issuesStore.getMemoryContent(PRODUCTION_ISSUES_NOTEBOOK_PATH),
    rejectedWriteAttempts: [...issuesStore.rejectedWriteAttempts],
    swarmMembers,
    swarmMessages,
    ...(blackboard ? { blackboard: blackboard.getSnapshot() } : {}),
    usage: {
      lead: leadUsage,
      subagents: subagentsUsage,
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
    `[run] finished arm=${opts.backend.name} status=${runStatus} in ${(durationMs / 1000).toFixed(1)}s | created=${persistableResult.createdIssueIds.length} updated=${persistableResult.updatedIssueIds.length} | subagents=${swarmMembers.filter((m) => m.role === "subagent").length} | total_cost=$${totalUsage.costUsd.toFixed(4)} (lead=$${leadUsage.costUsd.toFixed(4)} sub=$${subagentsUsage.costUsd.toFixed(4)})`,
  );

  return {
    ...persistableResult,
    _agentCaptures: agentCaptures,
  };
}

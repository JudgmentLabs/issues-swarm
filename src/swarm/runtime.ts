/**
 * @fileoverview Clean 2-role Asynchronous Luna Swarm Runtime:
 *   Lead Agent (Orchestrator + Verifier) <-> N Parallel SQL Investigation Subagents.
 *
 * Lifecycle:
 *  1. Lead runs a turn, orienting on Project Context Memory + Behaviors/SQL and calling
 *     `spawn_subagent({ name, brief })` (or `message_subagent`) in parallel.
 *  2. When Lead ends its turn, the runtime awaits all active subagents in parallel.
 *     If a subagent hits its per-turn step cap mid-tool-loop, it gets one bounded
 *     no-tool wrap-up turn so it always returns its findings + coverage report.
 *  3. All completed subagent reports arrive in Lead's next turn wrapped in
 *     `<subagent_report from="...">`. Lead can spawn another wave, message existing
 *     subagents for follow-ups, spot-check cited spans directly via SQLite, and
 *     persist confirmed issues via `batch_create_issues` / `update_issue`.
 *  4. If Lead hits its own step/turn cap mid-tool-loop, it gets one bounded
 *     write-only wrap-up turn so verified issues are never stranded.
 */

import { projectControl, type Block, type Control, type JsonObject } from "@luna/core";
import type { FilesystemHarness } from "@luna/harness-filesystem";
import type { LocalHarness } from "@luna/harness-local";
import { aggregateBlocksUsage, emptyUsage, type UsageTotals } from "../generators/cost.js";
import {
  toLunaGeneratorConfig,
  type ModelSpec,
  type SwarmBackendConfig,
} from "../generators/profiles.js";
import {
  DEFAULT_MAX_CONCURRENT_SUBAGENTS,
  LEAD_NAME,
  MAX_MESSAGE_LENGTH,
  MAX_SUBAGENT_REPORT_CHARS,
  wrapSubagentReport,
} from "./envelope.js";
import type { SwarmBlackboard } from "./blackboard.js";

export type AnyLunaHarness = LocalHarness | FilesystemHarness;
export type SwarmMemberRole = "lead" | "subagent";
export type SwarmMemberState = "idle" | "working" | "stopped" | "failed";

export interface SwarmMessageLogEntry {
  readonly id: string;
  readonly from: string;
  readonly to: string;
  readonly kind: "assignment" | "report";
  readonly preview: string;
  readonly timestamp: string;
}

export interface SwarmMemberRecord {
  readonly name: string;
  readonly agentId: string;
  readonly role: SwarmMemberRole;
  readonly modelSpec: ModelSpec;
  state: SwarmMemberState;
  currentRunId: string | null;
  pendingMessages: string[];
  turnsCompleted: number;
  latestMessage: string;
  recentTools: string[];
  usage: UsageTotals;
  totalDurationMs: number;
  startedAtMs: number;
  endedAtMs: number;
  blocks: readonly Block[];
  baseControl?: Control;
  needsControlRestore?: boolean;
  error?: string;
}

export interface SwarmRuntimeOptions {
  readonly harness: AnyLunaHarness;
  readonly secrets: Record<string, string>;
  readonly backend: SwarmBackendConfig;
  readonly leadAgentId: string;
  readonly buildSubagentSystemPrompt: (name: string) => string;
  readonly enableBlackboard?: boolean;
  readonly blackboard?: SwarmBlackboard;
  readonly maxLeadTurns?: number;
  readonly maxConcurrentSubagents?: number;
  readonly maxSubagentSteps?: number;
  readonly maxSubagentTotalSteps?: number;
  readonly maxLeadWrapUpSteps?: number;
  readonly log?: (msg: string) => void;
}

const NAME_PATTERN = /^[a-z][a-z0-9-]{1,39}$/;

/**
 * Returns true if the latest generation block in the current turn ended on tool calls
 * (meaning BoundedResolver cut off the turn mid-tool-loop before a final text response).
 */
export function endedTurnOnToolCalls(blocks: readonly Block[]): boolean {
  for (let i = blocks.length - 1; i >= 0; i--) {
    const b = blocks[i]!;
    const meta = b.metadata as { finishReason?: unknown } | undefined;
    if (meta?.finishReason !== undefined) {
      return meta.finishReason === "tool-calls";
    }
    if (b.items.some((it) => it.type === "message" && it.data.role === "user")) {
      return false;
    }
  }
  return false;
}

export function endedOnContentFilter(blocks: readonly Block[]): boolean {
  for (let i = blocks.length - 1; i >= 0; i--) {
    const b = blocks[i]!;
    const meta = b.metadata as { finishReason?: unknown } | undefined;
    if (meta?.finishReason !== undefined) {
      return meta.finishReason === "content-filter";
    }
    if (b.items.some((it) => it.type === "message" && it.data.role === "user")) {
      return false;
    }
  }
  return false;
}

export function countGeneratedBlocks(blocks: readonly Block[]): number {
  let count = 0;
  for (const b of blocks) {
    const meta = b.metadata as { finishReason?: unknown } | undefined;
    if (meta?.finishReason !== undefined) count += 1;
  }
  return count;
}

/**
 * Extracts the latest assistant text produced in the CURRENT turn (stopping at the
 * latest user message block so a follow-up turn never replays a stale prior report).
 */
export function extractAssistantText(blocks: readonly Block[]): string {
  for (let i = blocks.length - 1; i >= 0; i--) {
    const b = blocks[i]!;
    for (let j = b.items.length - 1; j >= 0; j--) {
      const item = b.items[j]!;
      if (item.type === "message" && item.data.role === "user") {
        return "";
      }
      if (item.type === "message" && item.data.role === "assistant") {
        const c = item.data.content;
        if (typeof c === "string" && c.trim()) return c.trim();
        if (Array.isArray(c)) {
          const text = c
            .filter((p): p is { type: "text"; text: string } => p.type === "text")
            .map((p) => p.text)
            .join("\n")
            .trim();
          if (text) return text;
        }
      }
    }
  }
  return "";
}

function extractRecentToolNames(blocks: readonly Block[], max = 6): string[] {
  const names: string[] = [];
  for (let i = blocks.length - 1; i >= 0 && names.length < max; i--) {
    const b = blocks[i]!;
    for (let j = b.items.length - 1; j >= 0 && names.length < max; j--) {
      const item = b.items[j]!;
      if (item.type === "tool-call") {
        names.push(item.data.name);
      }
    }
  }
  return names.reverse();
}

function clampMessage(body: string, maxChars = MAX_MESSAGE_LENGTH): string {
  if (body.length <= maxChars) return body;
  const keep = maxChars - 120;
  return `${body.slice(0, keep)}\n...[clamped ${body.length - keep} chars; structured findings are on the Blackboard via board_read]`;
}

export class LunaSwarmRuntime {
  private readonly members = new Map<string, SwarmMemberRecord>();
  private readonly agentIdToName = new Map<string, string>();
  private readonly activeSubagents = new Map<string, Promise<void>>();
  private readonly leadInbox: Array<{ from: string; body: string }> = [];
  private readonly messageLog: SwarmMessageLogEntry[] = [];
  private msgSeq = 1;
  private runSeq = 1;

  private readonly maxLeadTurns: number;
  private readonly maxConcurrentSubagents: number;
  private readonly maxSubagentSteps: number;
  private readonly maxSubagentTotalSteps: number;
  private readonly maxLeadWrapUpSteps: number;
  private readonly enableBlackboard: boolean;

  constructor(private readonly opts: SwarmRuntimeOptions) {
    this.maxLeadTurns = Math.max(1, opts.maxLeadTurns ?? 8);
    this.maxConcurrentSubagents = Math.max(
      1,
      opts.maxConcurrentSubagents ?? DEFAULT_MAX_CONCURRENT_SUBAGENTS,
    );
    this.maxSubagentSteps = Math.max(2, opts.maxSubagentSteps ?? 25);
    this.maxSubagentTotalSteps = Math.max(
      this.maxSubagentSteps,
      opts.maxSubagentTotalSteps ?? this.maxSubagentSteps + 12,
    );
    this.maxLeadWrapUpSteps = Math.max(4, opts.maxLeadWrapUpSteps ?? 6);
    this.enableBlackboard = opts.enableBlackboard ?? false;

    this.members.set(LEAD_NAME, {
      name: LEAD_NAME,
      agentId: opts.leadAgentId,
      role: "lead",
      modelSpec: opts.backend.lead,
      state: "idle",
      currentRunId: null,
      pendingMessages: [],
      turnsCompleted: 0,
      latestMessage: "",
      recentTools: [],
      usage: emptyUsage(),
      totalDurationMs: 0,
      startedAtMs: Date.now(),
      endedAtMs: Date.now(),
      blocks: [],
    });
    this.agentIdToName.set(opts.leadAgentId, LEAD_NAME);
  }

  resolveName(agentId: string): string {
    return this.agentIdToName.get(agentId) ?? LEAD_NAME;
  }

  getMembersSnapshot(): SwarmMemberRecord[] {
    return Array.from(this.members.values()).map((m) => ({
      ...m,
      pendingMessages: [...m.pendingMessages],
      recentTools: [...m.recentTools],
      usage: { ...m.usage },
    }));
  }

  getMessageLog(): SwarmMessageLogEntry[] {
    return [...this.messageLog];
  }

  private recordLog(from: string, to: string, kind: "assignment" | "report", body: string): void {
    this.messageLog.push({
      id: `msg_${this.msgSeq++}`,
      from,
      to,
      kind,
      preview: body.replace(/\s+/g, " ").slice(0, 180),
      timestamp: new Date().toISOString(),
    });
  }

  async spawnSubagent(params: {
    name: string;
    brief: string;
  }): Promise<
    | { ok: true; name: string; state: SwarmMemberState; model: string; note: string }
    | { ok: false; error: string }
  > {
    if (!NAME_PATTERN.test(params.name) || params.name === LEAD_NAME) {
      return {
        ok: false,
        error: `Invalid subagent name '${params.name}'. Use kebab-case matching /^[a-z][a-z0-9-]{1,39}$/ and not '${LEAD_NAME}'.`,
      };
    }
    if (this.members.has(params.name)) {
      return {
        ok: false,
        error: `Subagent '${params.name}' already exists. Use message_subagent({ to: "${params.name}", message: "..." }) for follow-up work.`,
      };
    }

    const workingCount = Array.from(this.members.values()).filter(
      (m) => m.role === "subagent" && m.state === "working",
    ).length;
    if (workingCount >= this.maxConcurrentSubagents) {
      return {
        ok: false,
        error: `Concurrency limit (${this.maxConcurrentSubagents}) reached. End your turn to receive active reports before spawning more subagents.`,
      };
    }

    const modelSpec = this.opts.backend.subagent;
    const agentId = `sub_${params.name}_${Date.now()}_${this.runSeq++}`;
    const systemPrompt = this.opts.buildSubagentSystemPrompt(params.name);
    const generator = toLunaGeneratorConfig(modelSpec, systemPrompt);

    const baseControl: Control = {
      generator: generator as { $id: `generator:${string}`; $args: JsonObject },
      resolver: {
        $id: "resolver:bounded",
        $args: {
          maxSteps: this.maxSubagentSteps,
          maxTotalSteps: this.maxSubagentTotalSteps,
        },
      },
      toolProviders: this.enableBlackboard
        ? [
            { $id: "toolprovider:judgment-read", $args: {} },
            { $id: "toolprovider:swarm-blackboard-subagent", $args: {} },
          ]
        : [{ $id: "toolprovider:judgment-read", $args: {} }],
      execution: {
        retry: {
          maxAttempts: 8,
          initialDelayMs: 2_000,
          maxDelayMs: 30_000,
          backoffMultiplier: 2,
          jitterRatio: 0.25,
        },
      },
    };

    await this.opts.harness.create({
      agentId,
      secrets: this.opts.secrets,
      blocks: [{ items: [{ type: "control", data: baseControl }] }],
    });

    const member: SwarmMemberRecord = {
      name: params.name,
      agentId,
      role: "subagent",
      modelSpec,
      state: "idle",
      currentRunId: null,
      pendingMessages: [],
      turnsCompleted: 0,
      latestMessage: "",
      recentTools: [],
      usage: emptyUsage(),
      totalDurationMs: 0,
      startedAtMs: Date.now(),
      endedAtMs: Date.now(),
      blocks: [],
      baseControl,
      needsControlRestore: false,
    };
    this.members.set(params.name, member);
    this.agentIdToName.set(agentId, params.name);

    this.opts.log?.(
      `  [swarm] spawned '${params.name}' (${modelSpec.model}${modelSpec.serviceTier ? `@${modelSpec.serviceTier}` : ""})`,
    );

    const brief = clampMessage(params.brief);
    member.pendingMessages.push(brief);
    this.recordLog(LEAD_NAME, params.name, "assignment", brief);
    this.scheduleSubagent(member);

    return {
      ok: true,
      name: params.name,
      state: member.state,
      model: modelSpec.model,
      note: "Running in background. After spawning or messaging your batch, stop calling tools to end your turn and receive all subagent reports automatically.",
    };
  }

  async messageSubagent(params: {
    to: string;
    message: string;
  }): Promise<{ ok: true; delivered_to: string; state: SwarmMemberState } | { ok: false; error: string }> {
    const member = this.members.get(params.to);
    if (!member || member.role !== "subagent") {
      const names = Array.from(this.members.values())
        .filter((m) => m.role === "subagent")
        .map((m) => m.name);
      return {
        ok: false,
        error: `Unknown subagent '${params.to}'. Active subagents: ${names.join(", ") || "(none)"}.`,
      };
    }
    if (member.state === "failed") {
      return {
        ok: false,
        error: `Subagent '${member.name}' failed (${member.error ?? "unknown error"}). Spawn a new subagent instead.`,
      };
    }
    const usedSteps = Math.max(countGeneratedBlocks(member.blocks), member.usage.steps);
    if (usedSteps >= this.maxSubagentTotalSteps) {
      return {
        ok: false,
        error: `Subagent '${member.name}' reached its lifetime step budget (${usedSteps}/${this.maxSubagentTotalSteps}). Spawn a new subagent if more checks are needed.`,
      };
    }
    if (member.state === "stopped") {
      member.state = "idle";
    }

    const body = clampMessage(params.message);
    member.pendingMessages.push(body);
    this.recordLog(LEAD_NAME, member.name, "assignment", body);
    this.opts.log?.(
      `  [swarm] follow-up -> '${member.name}': ${body.replace(/\s+/g, " ").slice(0, 100)}`,
    );

    if (member.state === "idle") {
      this.scheduleSubagent(member);
    }
    return { ok: true, delivered_to: member.name, state: member.state };
  }

  async stopSubagent(name: string): Promise<{ ok: true; stopped: string } | { ok: false; error: string }> {
    const member = this.members.get(name);
    if (!member || member.role !== "subagent") {
      return { ok: false, error: `Unknown subagent '${name}'.` };
    }
    member.state = "stopped";
    member.pendingMessages = [];
    if (member.currentRunId) {
      try {
        await this.opts.harness.cancel({
          agentId: member.agentId,
          runId: member.currentRunId,
          idempotencyKey: `stop_${member.agentId}_${this.runSeq++}`,
          reason: "Stopped by lead agent",
        });
      } catch {
        // Already ended
      }
    }
    this.opts.log?.(`  [swarm] stopped '${member.name}'`);
    return { ok: true, stopped: member.name };
  }

  getStatus(agentName?: string): Record<string, unknown> {
    if (agentName) {
      const m = this.members.get(agentName);
      if (!m) return { error: `Unknown agent '${agentName}'.` };
      return {
        name: m.name,
        role: m.role,
        state: m.state,
        model: m.modelSpec.model,
        service_tier: m.modelSpec.serviceTier ?? "direct",
        turns_completed: m.turnsCompleted,
        steps: m.usage.steps,
        cost_usd: Number(m.usage.costUsd.toFixed(4)),
        recent_tools: m.recentTools,
        latest_report: m.latestMessage.slice(0, 2000),
      };
    }
    return {
      subagents: Array.from(this.members.values())
        .filter((m) => m.role === "subagent")
        .map((m) => ({
          name: m.name,
          state: m.state,
          model: m.modelSpec.model,
          service_tier: m.modelSpec.serviceTier ?? "direct",
          turns_completed: m.turnsCompleted,
          steps: m.usage.steps,
          cost_usd: Number(m.usage.costUsd.toFixed(4)),
        })),
    };
  }

  private scheduleSubagent(member: SwarmMemberRecord): void {
    if (member.state === "working" || member.state === "stopped") return;
    if (member.pendingMessages.length === 0) return;

    member.state = "working";
    const promise = this.runSubagentTurns(member).finally(() => {
      this.activeSubagents.delete(member.name);
    });
    this.activeSubagents.set(member.name, promise);
  }

  private async runSubagentTurns(member: SwarmMemberRecord): Promise<void> {
    while (member.state !== "stopped" && member.pendingMessages.length > 0) {
      const prompt = member.pendingMessages.splice(0, member.pendingMessages.length).join("\n\n");
      const started = Date.now();
      let failedMsg: string | undefined;
      let cancelled = false;

      try {
        const turnBlocks: Block[] = [];
        if (member.needsControlRestore && member.baseControl) {
          turnBlocks.push({ items: [{ type: "control", data: member.baseControl }] });
          member.needsControlRestore = false;
        }
        turnBlocks.push({
          items: [{ type: "message", data: { role: "user", content: prompt } }],
        });

        const { run } = await this.opts.harness.start({
          agentId: member.agentId,
          idempotencyKey: `sub_turn_${member.agentId}_${this.runSeq++}`,
          blocks: turnBlocks,
        });
        member.currentRunId = run.id;

        for await (const observed of this.opts.harness.observe({
          agentId: member.agentId,
          runId: run.id,
        })) {
          if (observed.durable && observed.event.type === "run-updated") {
            const r = observed.event.run;
            if (r.status === "failed") failedMsg = r.failure.message;
            else if (r.status === "cancelled") cancelled = true;
          }
        }
      } catch (err) {
        failedMsg = err instanceof Error ? err.message : String(err);
      } finally {
        member.currentRunId = null;
      }

      const elapsed = Date.now() - started;
      member.totalDurationMs += elapsed;

      let snapshot = await this.opts.harness.get({ agentId: member.agentId });
      member.blocks = snapshot.blocks;
      member.endedAtMs = Date.now();
      member.usage = aggregateBlocksUsage(snapshot.blocks, member.modelSpec);
      member.recentTools = extractRecentToolNames(snapshot.blocks);
      let replyText = extractAssistantText(snapshot.blocks);

      // If subagent hit its step cap mid-tool-loop, grant 1 no-tool wrap-up turn so
      // it always emits its findings, evidence, assumptions, and coverage report.
      let ranWrapUp = false;
      if (
        !failedMsg &&
        !cancelled &&
        (member.state as SwarmMemberState) !== "stopped" &&
        (!replyText || endedTurnOnToolCalls(snapshot.blocks))
      ) {
        try {
          const wrapStarted = Date.now();
          const baseControl = member.baseControl ?? projectControl(snapshot.blocks);
          const lifetimeSteps = countGeneratedBlocks(snapshot.blocks);
          const wrapBlocks: Block[] = [];
          if (baseControl) {
            // When Blackboard is enabled, keep toolProviders UNCHANGED (100% KV-cache warm!)
            // and grant 3 wrap-up steps so subagents that hit step budget can flush all
            // confirmed findings via `board_publish` before emitting their compact summary.
            wrapBlocks.push({
              items: [
                {
                  type: "control",
                  data: {
                    ...baseControl,
                    resolver: {
                      $id: "resolver:bounded",
                      $args: this.enableBlackboard
                        ? { maxSteps: 3, maxTotalSteps: lifetimeSteps + 4 }
                        : { maxSteps: 1, maxTotalSteps: lifetimeSteps + 2 },
                    },
                    ...(this.enableBlackboard ? {} : { toolProviders: [] }),
                  },
                },
              ],
            });
            member.needsControlRestore = true;
          }
          wrapBlocks.push({
            items: [
              {
                type: "message",
                data: {
                  role: "user",
                  content: this.enableBlackboard
                    ? "You reached your investigation step budget. Do NOT call any more SQL or trace read tools — immediately call `board_publish` to flush ALL confirmed findings (`kind: \"finding\"`), verified false alarms (`kind: \"ruled_out\"`), and `coverage` onto the shared Blackboard, then output your ultra-compact (<= 1,800 chars) summary listing those `[F#]`/`[T#]` IDs."
                    : "You reached your step budget. Do NOT call any more tools — immediately output your concise structured report: (1) confirmed/suspected root causes with exact trace_ids, span_ids, verbatim evidence, and assumptions, (2) ruled-out signals, and (3) Coverage (exact workflows/traces/queries you inspected).",
                },
              },
            ],
          });
          const { run: wrapRun } = await this.opts.harness.start({
            agentId: member.agentId,
            idempotencyKey: `sub_wrap_${member.agentId}_${this.runSeq++}`,
            blocks: wrapBlocks,
          });
          member.currentRunId = wrapRun.id;
          for await (const observed of this.opts.harness.observe({
            agentId: member.agentId,
            runId: wrapRun.id,
          })) {
            if (observed.durable && observed.event.type === "run-updated") {
              if (observed.event.run.status === "failed") {
                failedMsg = observed.event.run.failure.message;
              }
            }
          }
          ranWrapUp = true;
          member.totalDurationMs += Date.now() - wrapStarted;
          snapshot = await this.opts.harness.get({ agentId: member.agentId });
          member.blocks = snapshot.blocks;
          member.endedAtMs = Date.now();
          member.usage = aggregateBlocksUsage(snapshot.blocks, member.modelSpec);
          replyText = extractAssistantText(snapshot.blocks);
        } catch (err) {
          this.opts.log?.(
            `  [swarm] wrap-up error for '${member.name}': ${err instanceof Error ? err.message : String(err)}`,
          );
        } finally {
          member.currentRunId = null;
        }
      }

      member.latestMessage = replyText;
      member.turnsCompleted += 1;

      if ((member.state as SwarmMemberState) === "stopped" || cancelled) {
        break;
      }

      if (failedMsg) {
        member.error = failedMsg;
        member.state = "failed";
        const body = `Status: failed\nError: ${failedMsg}\nPartial report: ${replyText || "(none)"}`;
        this.leadInbox.push({ from: member.name, body });
        this.recordLog(member.name, LEAD_NAME, "report", body);
        this.opts.log?.(
          `  [swarm] '${member.name}' FAILED in ${(elapsed / 1000).toFixed(1)}s: ${failedMsg}`,
        );
        break;
      }

      // When the structured Blackboard is enabled and this subagent published entries to it,
      // clamp prose reports tightly (2,400 chars) so Lead reads structured `F1..FN` rows via
      // `board_read` without context rot. If a subagent still published 0 Blackboard entries,
      // allow up to 8,000 chars as a safety net so findings are never silently truncated away.
      const publishedCount = this.opts.blackboard?.countByAuthor(member.name) ?? 0;
      const reportLimit = this.enableBlackboard
        ? publishedCount > 0
          ? MAX_SUBAGENT_REPORT_CHARS
          : 8_000
        : MAX_MESSAGE_LENGTH;
      const fallbackMsg =
        publishedCount > 0
          ? `Published ${publishedCount} structured entry(ies) to the Blackboard (see board_read).`
          : "(Completed turn with no assistant message.)";
      const reportBody = clampMessage(replyText || fallbackMsg, reportLimit);
      this.leadInbox.push({ from: member.name, body: reportBody });
      this.recordLog(member.name, LEAD_NAME, "report", reportBody);
      this.opts.log?.(
        `  [swarm] '${member.name}' turn #${member.turnsCompleted} done in ${(elapsed / 1000).toFixed(1)}s | steps=${member.usage.steps} | cost=$${member.usage.costUsd.toFixed(4)}${ranWrapUp ? " (wrap-up)" : ""}`,
      );
    }

    if (member.state === "working") {
      member.state = "idle";
    }
  }

  private async runLeadWrapUp(
    lead: SwarmMemberRecord,
    snapshot: { blocks: readonly Block[] },
    trailingReports: Array<{ from: string; body: string }>,
  ): Promise<{
    runStatus: "completed" | "failed" | "cancelled";
    errorMessage?: string;
    leadBlocks: readonly Block[];
    finalReport: string;
  }> {
    let runStatus: "completed" | "failed" | "cancelled" = "completed";
    let errorMessage: string | undefined;

    const prevControl = projectControl(snapshot.blocks);
    const lifetimeSteps = countGeneratedBlocks(snapshot.blocks);
    const wrapSteps = this.maxLeadWrapUpSteps;

    const wrapBlocks: Block[] = [];
    if (prevControl) {
      // Keep toolProviders unchanged so OpenAI/Anthropic prefix KV-cache stays 100% warm!
      wrapBlocks.push({
        items: [
          {
            type: "control",
            data: {
              ...prevControl,
              resolver: {
                $id: "resolver:bounded",
                $args: {
                  maxSteps: wrapSteps,
                  maxTotalSteps: lifetimeSteps + wrapSteps + 2,
                },
              },
            },
          },
        ],
      });
    }

    const parts: string[] = [];
    if (trailingReports.length > 0) {
      parts.push(trailingReports.map((r) => wrapSubagentReport(r.from, r.body)).join("\n\n"));
    }
    parts.push(
      "You reached your turn/step budget. Do NOT spawn subagents or run new exploration queries — immediately call `batch_create_issues` / `update_issue` to persist all remaining confirmed issues (and update `memory/issues_notebook.md` if needed), then output your final Markdown summary starting with `## N issues detected` (or `## No issues detected`).",
    );
    wrapBlocks.push({
      items: [{ type: "message", data: { role: "user", content: parts.join("\n\n") } }],
    });

    this.opts.log?.(`  [swarm] lead wrap-up turn starting (max_steps=${wrapSteps})...`);
    lead.state = "working";
    const started = Date.now();
    try {
      const { run } = await this.opts.harness.start({
        agentId: lead.agentId,
        idempotencyKey: `lead_wrap_${this.runSeq++}`,
        blocks: wrapBlocks,
      });
      lead.currentRunId = run.id;
      for await (const observed of this.opts.harness.observe({
        agentId: lead.agentId,
        runId: run.id,
      })) {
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
    } catch (err) {
      runStatus = "failed";
      errorMessage = err instanceof Error ? err.message : String(err);
    } finally {
      lead.currentRunId = null;
      lead.totalDurationMs += Date.now() - started;
      lead.turnsCompleted += 1;
      lead.state = "idle";
    }

    const wrapSnapshot = await this.opts.harness.get({ agentId: lead.agentId });
    lead.blocks = wrapSnapshot.blocks;
    lead.endedAtMs = Date.now();
    lead.usage = aggregateBlocksUsage(wrapSnapshot.blocks, lead.modelSpec);
    lead.recentTools = extractRecentToolNames(wrapSnapshot.blocks);
    lead.latestMessage = extractAssistantText(wrapSnapshot.blocks);

    return {
      runStatus,
      ...(errorMessage ? { errorMessage } : {}),
      leadBlocks: wrapSnapshot.blocks,
      finalReport: lead.latestMessage,
    };
  }

  async runLeadLoop(initialUserPrompt: string): Promise<{
    runStatus: "completed" | "failed" | "cancelled";
    errorMessage?: string;
    leadBlocks: readonly Block[];
    finalReport: string;
  }> {
    const lead = this.members.get(LEAD_NAME)!;
    let nextMessage = initialUserPrompt;
    let runStatus: "completed" | "failed" | "cancelled" = "completed";
    let errorMessage: string | undefined;

    for (let turn = 1; turn <= this.maxLeadTurns; turn++) {
      lead.state = "working";
      const started = Date.now();
      this.opts.log?.(`  [swarm] lead turn #${turn} starting...`);

      try {
        const { run } = await this.opts.harness.start({
          agentId: lead.agentId,
          idempotencyKey: `lead_turn_${turn}_${this.runSeq++}`,
          blocks: [{ items: [{ type: "message", data: { role: "user", content: nextMessage } }] }],
        });
        lead.currentRunId = run.id;

        for await (const observed of this.opts.harness.observe({
          agentId: lead.agentId,
          runId: run.id,
        })) {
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
      } catch (err) {
        runStatus = "failed";
        errorMessage = err instanceof Error ? err.message : String(err);
      } finally {
        lead.currentRunId = null;
        lead.totalDurationMs += Date.now() - started;
        lead.turnsCompleted += 1;
        lead.state = "idle";
      }

      const snapshot = await this.opts.harness.get({ agentId: lead.agentId });
      lead.blocks = snapshot.blocks;
      lead.endedAtMs = Date.now();
      lead.usage = aggregateBlocksUsage(snapshot.blocks, lead.modelSpec);
      lead.recentTools = extractRecentToolNames(snapshot.blocks);
      lead.latestMessage = extractAssistantText(snapshot.blocks);

      if (runStatus !== "completed") {
        await this.stopAllWorkingSubagents();
        return {
          runStatus,
          ...(errorMessage ? { errorMessage } : {}),
          leadBlocks: snapshot.blocks,
          finalReport: lead.latestMessage,
        };
      }

      // Wait for all active background subagents to settle before waking Lead.
      while (this.activeSubagents.size > 0) {
        await Promise.allSettled(Array.from(this.activeSubagents.values()));
      }

      if (this.leadInbox.length > 0 && turn < this.maxLeadTurns) {
        const arrived = this.leadInbox.splice(0, this.leadInbox.length);
        this.opts.log?.(
          `  [swarm] waking lead with ${arrived.length} subagent report(s) from [${arrived.map((r) => r.from).join(", ")}]`,
        );
        nextMessage = arrived.map((r) => wrapSubagentReport(r.from, r.body)).join("\n\n");
        continue;
      }

      const trailingReports = this.leadInbox.splice(0, this.leadInbox.length);
      const needsWrapUp =
        endedTurnOnToolCalls(snapshot.blocks) ||
        !lead.latestMessage ||
        trailingReports.length > 0;

      if (needsWrapUp) {
        await this.stopAllWorkingSubagents();
        return await this.runLeadWrapUp(lead, snapshot, trailingReports);
      }

      return {
        runStatus: "completed",
        leadBlocks: snapshot.blocks,
        finalReport: lead.latestMessage,
      };
    }

    throw new Error("Lead loop exited unexpectedly.");
  }

  private async stopAllWorkingSubagents(): Promise<void> {
    for (const m of this.members.values()) {
      if (m.role === "subagent" && m.state === "working") {
        await this.stopSubagent(m.name);
      }
    }
    if (this.activeSubagents.size > 0) {
      await Promise.allSettled(Array.from(this.activeSubagents.values()));
    }
  }
}

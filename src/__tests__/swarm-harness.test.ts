import { describe, expect, it } from "vitest";
import { Generator, type Context, type GeneratorResult, type GeneratorRuntime } from "@luna/core";
import { LocalHarness } from "@luna/harness-local";
import { $R } from "@luna/result";
import { Registry } from "@luna/serializable";
import { z } from "zod";
import { buildProductionCorpus } from "../fixtures/production-corpus.js";
import { EXPERIMENT_ARMS } from "../generators/profiles.js";
import { BoundedResolver } from "../harness/bounded-resolver.js";
import { IssuesStore } from "../store/issues-store.js";
import { JudgmentTelemetryDB } from "../store/telemetry-db.js";
import { SwarmBlackboard } from "../swarm/blackboard.js";
import { LunaSwarmRuntime } from "../swarm/runtime.js";
import {
  createSubagentBlackboardToolProvider,
  createSwarmDelegationToolProvider,
} from "../swarm/tools.js";
import {
  createJudgmentReadToolProvider,
  createJudgmentWriteToolProvider,
} from "../tools/judgment-tools.js";

const corpus = buildProductionCorpus();
const GT1_TRACES = corpus.groundTruth.find((g) => g.id === "gt_shipping_intl_postal")!.traceIds;
const GT2_TRACES = corpus.groundTruth.find((g) => g.id === "gt_promo_stale_cart_lock")!.traceIds;

const MOCK_USAGE = {
  inputTokens: 500,
  inputTokenDetails: { noCacheTokens: 400, cacheReadTokens: 100, cacheWriteTokens: 0 },
  outputTokens: 120,
  outputTokenDetails: { textTokens: 100, reasoningTokens: 20 },
  totalTokens: 620,
};

describe("Clean 2-Role Luna Swarm Runtime (Lead Orchestrator/Verifier -> N SQL Subagents)", () => {
  it("runs >4 parallel subagents with read-only tools, delivers reports to Lead, supports follow-up messaging, and persists verified issues directly", async () => {
    let subagentToolNames: string[] = [];
    let leadSawAllSixReports = false;

    class SixSubagentSwarmGenerator
      extends Generator.define("sail", z.record(z.string(), z.unknown()))
      implements Generator
    {
      constructor(private readonly args: Record<string, unknown>) {
        super();
      }
      async $serialize() {
        return this.args;
      }
      static override async $parse(args: Record<string, unknown>) {
        return new SixSubagentSwarmGenerator(args);
      }

      async generate(context: Context, runtime: GeneratorRuntime): Promise<GeneratorResult> {
        const blocks = await context.blocks();
        const genSteps = blocks.filter(
          (b) => (b.metadata as { finishReason?: unknown })?.finishReason,
        ).length;
        const id = context.agentId;

        if (id.startsWith("sub_")) {
          subagentToolNames = Object.keys(runtime.tools).sort();
          if (id.includes("sub_worker-1_") && genSteps === 1) {
            return $R.Success({
              finishReason: "stop",
              usage: MOCK_USAGE,
              responseMessages: [
                { role: "assistant", content: `Follow-up confirmed all 5 GT1 traces: ${GT1_TRACES.join(", ")}.` },
              ],
            });
          }
          return $R.Success({
            finishReason: "stop",
            usage: MOCK_USAGE,
            responseMessages: [
              {
                role: "assistant",
                content: `Report from ${id}: inspected slice. Coverage: 20 traces checked.`,
              },
            ],
          });
        }

        // Lead Turn 1: spawn 6 parallel subagents in one shot (verifying no 4-worker cap!)
        if (genSteps === 0) {
          return $R.Success({
            finishReason: "tool-calls",
            usage: MOCK_USAGE,
            responseMessages: [
              {
                role: "assistant",
                content: [1, 2, 3, 4, 5, 6].map((n) => ({
                  type: "tool-call" as const,
                  toolCallId: `tc_spawn_${n}`,
                  toolName: "spawn_subagent",
                  input: { name: `worker-${n}`, brief: `Inspect slice #${n}.` },
                })),
              },
            ],
          });
        }
        if (genSteps === 1) {
          return $R.Success({
            finishReason: "stop",
            usage: MOCK_USAGE,
            responseMessages: [{ role: "assistant", content: "Spawned 6 subagents; awaiting reports." }],
          });
        }
        // Lead Turn 2 (woken with all 6 <subagent_report> envelopes): send follow-up to worker-1
        if (genSteps === 2) {
          const allUserText = blocks
            .flatMap((b) => b.items)
            .filter((it) => it.type === "message" && it.data.role === "user")
            .map((it) => (it.type === "message" ? String(it.data.content) : ""))
            .join("\n");
          leadSawAllSixReports = [1, 2, 3, 4, 5, 6].every((n) =>
            allUserText.includes(`<subagent_report from="worker-${n}">`),
          );
          return $R.Success({
            finishReason: "tool-calls",
            usage: MOCK_USAGE,
            responseMessages: [
              {
                role: "assistant",
                content: [
                  {
                    type: "tool-call",
                    toolCallId: "tc_followup",
                    toolName: "message_subagent",
                    input: { to: "worker-1", message: "Double-check all 5 GT1 trace IDs." },
                  },
                ],
              },
            ],
          });
        }
        if (genSteps === 3) {
          return $R.Success({
            finishReason: "stop",
            usage: MOCK_USAGE,
            responseMessages: [{ role: "assistant", content: "Waiting for worker-1 follow-up." }],
          });
        }
        // Lead Turn 3: verify directly & publish via create_issue (no separate verifier gate!)
        if (genSteps === 4) {
          return $R.Success({
            finishReason: "tool-calls",
            usage: MOCK_USAGE,
            responseMessages: [
              {
                role: "assistant",
                content: [
                  {
                    type: "tool-call",
                    toolCallId: "tc_create",
                    toolName: "create_issue",
                    input: {
                      title: "International shipping quotes time out on postal codes with spaces or hyphens",
                      diagnosis: "Unnormalized non-US postal codes stall quote_shipping.",
                      priority: "high",
                      production_activity: "new",
                      cited_items: GT1_TRACES.map((t) => ({
                        type: "trace",
                        trace_id: t,
                        label: "Shipping quote timed out.",
                      })),
                    },
                  },
                ],
              },
            ],
          });
        }
        return $R.Success({
          finishReason: "stop",
          usage: MOCK_USAGE,
          responseMessages: [{ role: "assistant", content: "## 1 issue detected" }],
        });
      }
    }

    const db = new JudgmentTelemetryDB(corpus.seed);
    const issuesStore = new IssuesStore({ db, initialIssues: corpus.initialIssues });
    let runtimeRef: LunaSwarmRuntime | null = null;
    const toolsCtx = { db, issuesStore };
    const registry = new Registry()
      .add(SixSubagentSwarmGenerator)
      .add(BoundedResolver)
      .add(createJudgmentReadToolProvider(toolsCtx))
      .add(createJudgmentWriteToolProvider(toolsCtx))
      .add(createSwarmDelegationToolProvider(() => runtimeRef!));
    const harness = new LocalHarness({ registry });

    try {
      await harness.create({
        agentId: "lead_6_test",
        blocks: [
          {
            items: [
              {
                type: "control",
                data: {
                  generator: { $id: "generator:sail", $args: { model: "mock" } },
                  resolver: { $id: "resolver:bounded", $args: { maxSteps: 10 } },
                  toolProviders: [
                    { $id: "toolprovider:judgment-read", $args: {} },
                    { $id: "toolprovider:swarm-delegation", $args: {} },
                    { $id: "toolprovider:judgment-write", $args: {} },
                  ],
                  execution: {
                    retry: { maxAttempts: 2, initialDelayMs: 10, maxDelayMs: 50, backoffMultiplier: 2, jitterRatio: 0 },
                  },
                },
              },
            ],
          },
        ],
      });

      const runtime = new LunaSwarmRuntime({
        harness,
        secrets: {},
        backend: EXPERIMENT_ARMS["astra-glm53-swarm"]!,
        leadAgentId: "lead_6_test",
        buildSubagentSystemPrompt: (name) => `Subagent ${name}`,
      });
      runtimeRef = runtime;

      const res = await runtime.runLeadLoop("Detect production issues.");
      expect(res.runStatus).toBe("completed");
      expect(res.finalReport).toContain("## 1 issue detected");
      expect(leadSawAllSixReports).toBe(true);
      expect(issuesStore.createdIssueIds).toHaveLength(1);

      // Subagents get ONLY read tools (including get_behavior_traces), ZERO swarm-chatter or write tools!
      expect(subagentToolNames).toContain("sql_query");
      expect(subagentToolNames).toContain("get_behavior_traces");
      expect(subagentToolNames).not.toContain("spawn_subagent");
      expect(subagentToolNames).not.toContain("create_issue");
      expect(subagentToolNames).not.toContain("swarm_board_post");

      const members = runtime.getMembersSnapshot();
      expect(members.filter((m) => m.role === "subagent")).toHaveLength(6);
      expect(members.find((m) => m.name === "worker-1")?.turnsCompleted).toBe(2);
    } finally {
      await harness.shutdown();
      db.close();
    }
  });

  it("runs bounded no-tool wrap-up when subagent hits maxSteps and restores tools on follow-up turn", async () => {
    let wrapUpTools: string[] = ["not-called"];
    let followUpTools: string[] = [];
    let leadReceivedWrapUpReport = false;

    class SubagentWrapUpGenerator
      extends Generator.define("sail", z.record(z.string(), z.unknown()))
      implements Generator
    {
      constructor(private readonly args: Record<string, unknown>) {
        super();
      }
      async $serialize() {
        return this.args;
      }
      static override async $parse(args: Record<string, unknown>) {
        return new SubagentWrapUpGenerator(args);
      }

      async generate(context: Context, runtime: GeneratorRuntime): Promise<GeneratorResult> {
        const blocks = await context.blocks();
        const genSteps = blocks.filter(
          (b) => (b.metadata as { finishReason?: unknown })?.finishReason,
        ).length;
        const id = context.agentId;

        if (id.includes("deep-inv")) {
          if (genSteps === 0 || genSteps === 1) {
            return $R.Success({
              finishReason: "tool-calls",
              usage: MOCK_USAGE,
              responseMessages: [
                {
                  role: "assistant",
                  content: [
                    {
                      type: "tool-call",
                      toolCallId: `tc_sql_${genSteps}`,
                      toolName: "sql_query",
                      input: { sql: "SELECT COUNT(*) AS n FROM telemetry.traces" },
                    },
                  ],
                },
              ],
            });
          }
          if (genSteps === 2) {
            wrapUpTools = Object.keys(runtime.tools);
            return $R.Success({
              finishReason: "stop",
              usage: MOCK_USAGE,
              responseMessages: [
                { role: "assistant", content: `WRAPUP_REPORT: confirmed ${GT2_TRACES.join(", ")}.` },
              ],
            });
          }
          followUpTools = Object.keys(runtime.tools);
          return $R.Success({
            finishReason: "stop",
            usage: MOCK_USAGE,
            responseMessages: [{ role: "assistant", content: "Follow-up complete with tools restored." }],
          });
        }

        // Lead
        if (genSteps === 0) {
          return $R.Success({
            finishReason: "tool-calls",
            usage: MOCK_USAGE,
            responseMessages: [
              {
                role: "assistant",
                content: [
                  {
                    type: "tool-call",
                    toolCallId: "tc_sp",
                    toolName: "spawn_subagent",
                    input: { name: "deep-inv", brief: "Scan checkout." },
                  },
                ],
              },
            ],
          });
        }
        if (genSteps === 1) {
          return $R.Success({
            finishReason: "stop",
            usage: MOCK_USAGE,
            responseMessages: [{ role: "assistant", content: "Awaiting deep-inv." }],
          });
        }
        if (genSteps === 2) {
          leadReceivedWrapUpReport = JSON.stringify(blocks).includes("WRAPUP_REPORT");
          return $R.Success({
            finishReason: "tool-calls",
            usage: MOCK_USAGE,
            responseMessages: [
              {
                role: "assistant",
                content: [
                  {
                    type: "tool-call",
                    toolCallId: "tc_msg",
                    toolName: "message_subagent",
                    input: { to: "deep-inv", message: "Verify baseline." },
                  },
                ],
              },
            ],
          });
        }
        return $R.Success({
          finishReason: "stop",
          usage: MOCK_USAGE,
          responseMessages: [{ role: "assistant", content: "## 0 issues detected" }],
        });
      }
    }

    const db = new JudgmentTelemetryDB(corpus.seed);
    const issuesStore = new IssuesStore({ db });
    let runtimeRef: LunaSwarmRuntime | null = null;
    const toolsCtx = { db, issuesStore };
    const registry = new Registry()
      .add(SubagentWrapUpGenerator)
      .add(BoundedResolver)
      .add(createJudgmentReadToolProvider(toolsCtx))
      .add(createJudgmentWriteToolProvider(toolsCtx))
      .add(createSwarmDelegationToolProvider(() => runtimeRef!));
    const harness = new LocalHarness({ registry });

    try {
      await harness.create({
        agentId: "lead_sub_wrap_test",
        blocks: [
          {
            items: [
              {
                type: "control",
                data: {
                  generator: { $id: "generator:sail", $args: { model: "mock" } },
                  resolver: { $id: "resolver:bounded", $args: { maxSteps: 6 } },
                  toolProviders: [
                    { $id: "toolprovider:judgment-read", $args: {} },
                    { $id: "toolprovider:swarm-delegation", $args: {} },
                    { $id: "toolprovider:judgment-write", $args: {} },
                  ],
                  execution: {
                    retry: { maxAttempts: 2, initialDelayMs: 10, maxDelayMs: 50, backoffMultiplier: 2, jitterRatio: 0 },
                  },
                },
              },
            ],
          },
        ],
      });

      const runtime = new LunaSwarmRuntime({
        harness,
        secrets: {},
        backend: EXPERIMENT_ARMS["astra-ds-flash-swarm"]!,
        leadAgentId: "lead_sub_wrap_test",
        buildSubagentSystemPrompt: (name) => `Subagent ${name}`,
        maxSubagentSteps: 2,
        maxSubagentTotalSteps: 10,
      });
      runtimeRef = runtime;

      const res = await runtime.runLeadLoop("Run detector.");
      expect(res.runStatus).toBe("completed");
      expect(wrapUpTools).toEqual([]);
      expect(leadReceivedWrapUpReport).toBe(true);
      expect(followUpTools).toContain("sql_query");
    } finally {
      await harness.shutdown();
      db.close();
    }
  });

  it("runs bounded write-only Lead wrap-up when Lead hits its step cap mid-tool-loop", async () => {
    let wrapUpToolNames: string[] = [];

    class LeadWrapUpGenerator
      extends Generator.define("sail", z.record(z.string(), z.unknown()))
      implements Generator
    {
      constructor(private readonly args: Record<string, unknown>) {
        super();
      }
      async $serialize() {
        return this.args;
      }
      static override async $parse(args: Record<string, unknown>) {
        return new LeadWrapUpGenerator(args);
      }

      async generate(context: Context, runtime: GeneratorRuntime): Promise<GeneratorResult> {
        const blocks = await context.blocks();
        const genSteps = blocks.filter(
          (b) => (b.metadata as { finishReason?: unknown })?.finishReason,
        ).length;

        // Steps 0 & 1 exhaust Lead's maxSteps=2 mid-tool-loop
        if (genSteps === 0 || genSteps === 1) {
          return $R.Success({
            finishReason: "tool-calls",
            usage: MOCK_USAGE,
            responseMessages: [
              {
                role: "assistant",
                content: [
                  {
                    type: "tool-call",
                    toolCallId: `tc_lead_${genSteps}`,
                    toolName: "list_issues",
                    input: {},
                  },
                ],
              },
            ],
          });
        }
        // Step 2: write-only wrap-up turn MUST expose only judgment-write tools
        if (genSteps === 2) {
          wrapUpToolNames = Object.keys(runtime.tools).sort();
          return $R.Success({
            finishReason: "tool-calls",
            usage: MOCK_USAGE,
            responseMessages: [
              {
                role: "assistant",
                content: [
                  {
                    type: "tool-call",
                    toolCallId: "tc_wrap_create",
                    toolName: "create_issue",
                    input: {
                      title: "Promo code timeout after cart mutation",
                      diagnosis: "apply_promo_code sends stale lock_version.",
                      priority: "high",
                      production_activity: "new",
                      cited_items: GT2_TRACES.map((t) => ({
                        type: "trace",
                        trace_id: t,
                        label: "Stale lock timeout.",
                      })),
                    },
                  },
                ],
              },
            ],
          });
        }
        return $R.Success({
          finishReason: "stop",
          usage: MOCK_USAGE,
          responseMessages: [{ role: "assistant", content: "## 1 issue detected" }],
        });
      }
    }

    const db = new JudgmentTelemetryDB(corpus.seed);
    const issuesStore = new IssuesStore({ db });
    let runtimeRef: LunaSwarmRuntime | null = null;
    const toolsCtx = { db, issuesStore };
    const registry = new Registry()
      .add(LeadWrapUpGenerator)
      .add(BoundedResolver)
      .add(createJudgmentReadToolProvider(toolsCtx))
      .add(createJudgmentWriteToolProvider(toolsCtx))
      .add(createSwarmDelegationToolProvider(() => runtimeRef!));
    const harness = new LocalHarness({ registry });

    try {
      await harness.create({
        agentId: "lead_wrap_test",
        blocks: [
          {
            items: [
              {
                type: "control",
                data: {
                  generator: { $id: "generator:sail", $args: { model: "mock" } },
                  resolver: { $id: "resolver:bounded", $args: { maxSteps: 2 } },
                  toolProviders: [
                    { $id: "toolprovider:judgment-read", $args: {} },
                    { $id: "toolprovider:swarm-delegation", $args: {} },
                    { $id: "toolprovider:judgment-write", $args: {} },
                  ],
                  execution: {
                    retry: { maxAttempts: 2, initialDelayMs: 10, maxDelayMs: 50, backoffMultiplier: 2, jitterRatio: 0 },
                  },
                },
              },
            ],
          },
        ],
      });

      const runtime = new LunaSwarmRuntime({
        harness,
        secrets: {},
        backend: EXPERIMENT_ARMS["astra-glm53-swarm"]!,
        leadAgentId: "lead_wrap_test",
        buildSubagentSystemPrompt: (name) => `Subagent ${name}`,
      });
      runtimeRef = runtime;

      const res = await runtime.runLeadLoop("Run detector.");
      expect(res.runStatus).toBe("completed");
      expect(res.finalReport).toContain("## 1 issue detected");
      // KV-cache preservation: wrap-up keeps toolProviders identical so prefix cache stays warm!
      expect(wrapUpToolNames).toContain("batch_create_issues");
      expect(wrapUpToolNames).toContain("create_issue");
      expect(wrapUpToolNames).toContain("sql_query");
      expect(issuesStore.createdIssueIds).toHaveLength(1);
    } finally {
      await harness.shutdown();
      db.close();
    }
  });

  it("enforces typed Blackboard SQLite provenance, pushes KV-safe _board_delta to siblings, and supports Lead promote + hard-delete curation", async () => {
    const db = new JudgmentTelemetryDB(corpus.seed);
    try {
      const board = new SwarmBlackboard(db);

      // 1. Finding without trace_ids or with hallucinated trace_id is rejected deterministically!
      const missingTrace = board.publishOne({
        author: "shopping",
        authorRole: "subagent",
        item: { kind: "finding", workflow: "checkout_agent", summary: "Ungrounded guess", trace_ids: [] },
      });
      expect(missingTrace.ok).toBe(false);

      const badTrace = board.publishOne({
        author: "shopping",
        authorRole: "subagent",
        item: {
          kind: "finding",
          workflow: "checkout_agent",
          summary: "Hallucinated ID",
          trace_ids: ["tr_doesnotexist99"],
        },
      });
      expect(badTrace.ok).toBe(false);
      expect(board.getSnapshot().rejectedWritesCount).toBe(2);

      // 2. Valid subagent writes create staged `proposed` finding + `open_lead` + `ruled_out`
      const f1 = board.publishOne({
        author: "shopping",
        authorRole: "subagent",
        item: {
          kind: "finding",
          workflow: "checkout_agent",
          summary: "Non-US postal codes stall quote_shipping",
          trace_ids: GT1_TRACES.slice(0, 3),
          assumptions: "Checked US passing runs.",
        },
      });
      expect(f1.ok).toBe(true);
      if (f1.ok) expect(f1.id).toBe("F1");

      const l1 = board.publishOne({
        author: "shopping",
        authorRole: "subagent",
        item: {
          kind: "open_lead",
          workflow: "global",
          summary: "Seeing timeout pattern across checkout and support",
          trace_ids: [GT1_TRACES[0]!],
        },
      });
      expect(l1.ok).toBe(true);

      // 3. Author does NOT get its own writes echoed in renderDeltaForAgent; sibling DOES!
      expect(board.renderDeltaForAgent("shopping")).toBeNull();
      const sibDelta = board.renderDeltaForAgent("finance");
      expect(sibDelta).not.toBeNull();
      expect(sibDelta!).toContain("<board_delta");
      expect(sibDelta!).toContain("[F1 finding]");
      expect(sibDelta!).toContain("[L1 open_lead]");
      // Second call with no new board writes returns null (zero wasted tokens!)
      expect(board.renderDeltaForAgent("finance")).toBeNull();

      // 4. Lead curates: promotes F1 to verified, adds verified ruled_out trap T1, and HARD-DELETES L1!
      const curated = board.curate("lead", {
        promote_ids: ["F1"],
        delete_ids: ["L1"],
        add_verified: [
          {
            kind: "ruled_out",
            workflow: "checkout_agent",
            summary: "Single transient retry on US postal code self-recovers cleanly",
            reason: "Healthy final outcome.",
          },
        ],
      });
      expect(curated.promoted).toEqual(["F1"]);
      expect(curated.deleted).toEqual(["L1"]);
      expect(curated.added[0]?.ok).toBe(true);

      // Hard-deleted L1 is completely absent from active board reads (LbMAS Cleaner!)
      const active = board.read();
      expect(active.entries.map((e) => e.id).sort()).toEqual(["F1", "T1"]);
      expect(active.entries.find((e) => e.id === "F1")?.status).toBe("verified");
      expect(board.getSnapshot().deletedCount).toBe(1);

      // Sibling's next delta prioritizes verified ruled_out trap T1 and verified finding F1!
      const sibDelta2 = board.renderDeltaForAgent("finance");
      expect(sibDelta2).not.toBeNull();
      expect(sibDelta2!).toContain("[T1 VERIFIED ruled_out]");
      expect(sibDelta2!).toContain("[F1 VERIFIED finding]");
      expect(sibDelta2!).not.toContain("L1");

      // 5. Verify tool surfaces: Lead has board_curate & NO list_subagents; Subagent has board_publish & board_read!
      const leadProvider = new (createSwarmDelegationToolProvider(
        () => {
          throw new Error("unused");
        },
        { blackboard: board },
      ))();
      const leadToolNames = Object.keys(leadProvider.tools());
      expect(leadToolNames).toContain("spawn_subagent");
      expect(leadToolNames).toContain("board_read");
      expect(leadToolNames).toContain("board_curate");
      expect(leadToolNames).not.toContain("list_subagents");

      const subProvider = new (createSubagentBlackboardToolProvider(board, () => "finance"))();
      expect(Object.keys(subProvider.tools()).sort()).toEqual(["board_publish", "board_read"]);
    } finally {
      db.close();
    }
  });
});

/**
 * @fileoverview Swarm delegation and typed Blackboard ToolProviders:
 *  - `toolprovider:swarm-delegation` (Lead only): `spawn_subagent`, `message_subagent`,
 *    `stop_subagent`, `board_read`, `board_curate`
 *  - `toolprovider:swarm-blackboard-subagent` (Subagents): `board_publish`, `board_read`
 *
 * Deliberately omits `list_subagents` polling so Lead spawns/messages its batch and yields
 * immediately, receiving all `<subagent_report>`s together in one wakeup.
 */

import type { JsonValue } from "@luna/core";
import { tool, type Tool } from "@luna/core/tool";
import { ToolProvider } from "@luna/core/tool-provider";
import { zodSchema } from "ai";
import { z } from "zod";
import type { BlackboardEntryKind, SwarmBlackboard } from "./blackboard.js";
import { MAX_MESSAGE_LENGTH } from "./envelope.js";
import type { LunaSwarmRuntime } from "./runtime.js";

function toJson(value: unknown): JsonValue {
  return JSON.parse(JSON.stringify(value)) as JsonValue;
}

const optString = z
  .string()
  .nullish()
  .transform((v) => (v == null || v === "" ? undefined : v));

const BlackboardEntryKindSchema = z.enum(["finding", "ruled_out", "open_lead", "coverage"]);

const BlackboardPublishItemSchema = z.object({
  kind: BlackboardEntryKindSchema.describe(
    "'finding' (ONLY genuine confirmed/suspected product, agent, or runtime defects; requires >=1 real trace_id — NEVER use 'finding' for benign runs or judge false positives!), 'ruled_out' (benign pattern, expected behavior, or verified judge false positive), 'open_lead' (cross-workflow signal for siblings/Lead), or 'coverage' (inspected workflow slice).",
  ),
  workflow: z.string().min(1).describe("Workflow (`trace_name`), domain, or 'global'."),
  summary: z.string().min(1).max(500).describe("Concise factual summary with exact recurrence count (<= 420 chars)."),
  reason: optString.describe("For finding: exact causal mechanism & verbatim telemetry. For ruled_out: why benign/expected."),
  assumptions: optString.describe("For finding: key assumptions or what could disprove it."),
  trace_ids: z
    .array(z.string().min(1))
    .nullish()
    .transform((v) => v ?? []),
  span_ids: z
    .array(z.string().min(1))
    .nullish()
    .transform((v) => v ?? []),
  traces_checked: z
    .number()
    .int()
    .min(0)
    .nullish()
    .transform((v) => v ?? undefined),
});

export function createSwarmDelegationToolProvider(
  getRuntime: () => LunaSwarmRuntime,
  opts?: {
    maxConcurrentSubagents?: number;
    blackboard?: SwarmBlackboard;
  },
) {
  const maxConcurrent = opts?.maxConcurrentSubagents ?? 12;
  const board = opts?.blackboard;

  return class SwarmDelegationToolProvider
    extends ToolProvider.define("swarm-delegation", z.strictObject({}))
    implements ToolProvider
  {
    async $serialize(): Promise<Record<string, never>> {
      return {};
    }

    static override async $parse(): Promise<SwarmDelegationToolProvider> {
      return new SwarmDelegationToolProvider();
    }

    tools(): Record<string, Tool> {
      const leadTools: Record<string, Tool> = {
        spawn_subagent: tool({
          description:
            "Spawn a named SQL investigation subagent asynchronously in the background (non-blocking). " +
            `Up to ${maxConcurrent} subagents may run concurrently in parallel. ` +
            "Each subagent has its own fresh context window, full read-only SQL/trace/behavior tools, and shared Blackboard access, " +
            "and returns its structured report automatically when finished. " +
            "After spawning a batch of subagents, STOP calling tools to end your turn so all reports arrive together.",
          inputSchema: zodSchema(
            z.object({
              name: z
                .string()
                .regex(/^[a-z][a-z0-9-]{1,39}$/)
                .describe("Short kebab-case subagent name, e.g. 'finance-workflows' or 'security-behaviors'."),
              brief: z
                .string()
                .min(1)
                .max(MAX_MESSAGE_LENGTH)
                .describe(
                  "Self-contained assignment: business & trace context for this slice, any relevant behavior-tagged trace IDs/explanations, and what to investigate.",
                ),
            }),
          ),
          async execute(input) {
            return toJson(await getRuntime().spawnSubagent({ name: input.name, brief: input.brief }));
          },
        }),

        message_subagent: tool({
          description:
            "Send a follow-up question or deeper check to an existing subagent, keeping its full prior conversation intact. " +
            "Stop calling tools after messaging subagents so their updated reports arrive together.",
          inputSchema: zodSchema(
            z.object({
              to: z.string().min(1).describe("Existing subagent name from spawn_subagent."),
              message: z.string().min(1).max(MAX_MESSAGE_LENGTH).describe("Follow-up instructions."),
            }),
          ),
          async execute(input) {
            return toJson(await getRuntime().messageSubagent({ to: input.to, message: input.message }));
          },
        }),

        stop_subagent: tool({
          description: "Cancel a currently running subagent and drop its pending work.",
          inputSchema: zodSchema(
            z.object({
              agent: z.string().min(1).describe("Name of the subagent to stop."),
            }),
          ),
          async execute(input) {
            return toJson(await getRuntime().stopSubagent(input.agent));
          },
        }),
      };

      if (board) {
        leadTools.board_read = tool({
          description:
            "Read active entries on the shared Swarm Blackboard (findings, ruled_out traps, open_leads, coverage) in ascending F1..FN creation order. Filter by id, kind, workflow, or status, and paginate with `offset` if `truncated` is true.",
          inputSchema: zodSchema(
            z.object({
              id: optString,
              kind: BlackboardEntryKindSchema.nullish().transform((v) => v ?? undefined),
              workflow: optString,
              status: z
                .enum(["proposed", "verified", "open", "resolved"])
                .nullish()
                .transform((v) => v ?? undefined),
              offset: z
                .number()
                .int()
                .min(0)
                .nullish()
                .transform((v) => v ?? undefined)
                .describe("Pagination offset (pass `next_offset` when `truncated: true`)."),
            }),
          ),
          execute(input) {
            return toJson(
              board.read({
                id: input.id,
                kind: input.kind as BlackboardEntryKind | undefined,
                workflow: input.workflow,
                status: input.status,
                offset: input.offset,
              }),
            );
          },
        });

        leadTools.board_curate = tool({
          description:
            "Curate the shared Blackboard between waves: promote verified findings/traps (`promote_ids`), HARD-DELETE rejected/duplicate entries (`delete_ids`) so dead noise never pollutes future waves, or add verified traps/leads directly (`add_verified`).",
          inputSchema: zodSchema(
            z.object({
              promote_ids: z
                .array(z.string().min(1))
                .nullish()
                .transform((v) => v ?? []),
              delete_ids: z
                .array(z.string().min(1))
                .nullish()
                .transform((v) => v ?? []),
              add_verified: z
                .array(BlackboardPublishItemSchema)
                .max(12)
                .nullish()
                .transform((v) => v ?? []),
            }),
          ),
          execute(input) {
            return toJson(
              board.curate("lead", {
                promote_ids: input.promote_ids,
                delete_ids: input.delete_ids,
                add_verified: input.add_verified,
              }),
            );
          },
        });
      }

      return leadTools;
    }
  };
}

export function createSubagentBlackboardToolProvider(
  board: SwarmBlackboard,
  resolveAgentName: (agentId: string) => string,
) {
  return class SubagentBlackboardToolProvider
    extends ToolProvider.define("swarm-blackboard-subagent", z.strictObject({}))
    implements ToolProvider
  {
    async $serialize(): Promise<Record<string, never>> {
      return {};
    }

    static override async $parse(): Promise<SubagentBlackboardToolProvider> {
      return new SubagentBlackboardToolProvider();
    }

    tools(): Record<string, Tool> {
      return {
        board_publish: tool({
          description:
            "Publish 1–8 structured entries (`finding`, `ruled_out`, `open_lead`, or `coverage`) to the shared Swarm Blackboard so sibling subagents and the Lead see confirmed discoveries, ruled-out traps, and cross-workflow leads live. Every cited trace_id/span_id is validated against SQLite.",
          inputSchema: zodSchema(
            z.object({
              entries: z.array(BlackboardPublishItemSchema).min(1).max(8),
            }),
          ),
          execute({ entries }, toolCtx) {
            const author = resolveAgentName(toolCtx.context.agentId);
            const results = entries.map((item, index) => ({
              index,
              ...board.publishOne({
                author,
                authorRole: "subagent",
                item,
              }),
            }));
            return toJson({
              published: results.filter((r) => r.ok).length,
              rejected: results.filter((r) => !r.ok).length,
              board_version: board.getVersion(),
              results,
            });
          },
        }),

        board_read: tool({
          description:
            "Read active entries on the shared Swarm Blackboard when a `_board_delta` note mentions something relevant to your slice. Supports `offset` pagination.",
          inputSchema: zodSchema(
            z.object({
              id: optString,
              kind: BlackboardEntryKindSchema.nullish().transform((v) => v ?? undefined),
              workflow: optString,
              status: z
                .enum(["proposed", "verified", "open", "resolved"])
                .nullish()
                .transform((v) => v ?? undefined),
              offset: z
                .number()
                .int()
                .min(0)
                .nullish()
                .transform((v) => v ?? undefined),
            }),
          ),
          execute(input) {
            return toJson(
              board.read({
                id: input.id,
                kind: input.kind as BlackboardEntryKind | undefined,
                workflow: input.workflow,
                status: input.status,
                offset: input.offset,
              }),
            );
          },
        }),
      };
    }
  };
}

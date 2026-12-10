/**
 * @fileoverview Luna ToolProviders for Judgment's Production Issue Detector.
 *
 * Read tools (`toolprovider:judgment-read`) are shared identically by Single-Agent,
 * Swarm Lead, and Swarm Subagents — including SQL, span search, trace/span detail,
 * behavior-tagged traces with explanations, existing issues, and project memory.
 *
 * Write tools (`toolprovider:judgment-write`) belong only to the Single Agent or
 * Swarm Lead (`create_issue`, `batch_create_issues`, `update_issue`, `write_memory_file`).
 */

import type { JsonValue } from "@luna/core";
import { tool, type Tool } from "@luna/core/tool";
import { ToolProvider } from "@luna/core/tool-provider";
import { zodSchema } from "ai";
import { z } from "zod";
import type { IssuesStore } from "../store/issues-store.js";
import {
  CreateIssueInputSchema,
  UpdateIssueInputSchema,
  type ProductionIssue,
} from "../store/schema.js";
import type { JudgmentTelemetryDB } from "../store/telemetry-db.js";
import type { SwarmBlackboard } from "../swarm/blackboard.js";

function toJson(value: unknown): JsonValue {
  return JSON.parse(JSON.stringify(value)) as JsonValue;
}

function toCompactIssueReceipt(status: "created" | "updated", issue: ProductionIssue) {
  return {
    status,
    issue_id: issue.id,
    issue_key: issue.issue_key,
    title: issue.title,
    priority: issue.priority,
    user_status: issue.user_status,
    production_activity: issue.production_activity,
    evidence_count: issue.evidence_count,
  };
}

const optString = z
  .string()
  .nullish()
  .transform((v) => (v == null || v === "" ? undefined : v));

const optBool = z
  .boolean()
  .nullish()
  .transform((v) => v ?? undefined);

export interface JudgmentToolsContext {
  readonly db: JudgmentTelemetryDB;
  readonly issuesStore: IssuesStore;
  readonly blackboard?: SwarmBlackboard;
  readonly resolveAgentName?: (agentId: string) => string;
  readonly log?: (msg: string) => void;
}

function withBoardDelta(
  ctx: JudgmentToolsContext,
  agentId: string | undefined,
  payload: Record<string, unknown>,
): JsonValue {
  if (ctx.blackboard && agentId) {
    const name = ctx.resolveAgentName ? ctx.resolveAgentName(agentId) : agentId;
    const delta = ctx.blackboard.renderDeltaForAgent(name);
    if (delta) {
      return toJson({ ...payload, _board_delta: delta });
    }
  }
  return toJson(payload);
}

export function createJudgmentReadToolProvider(
  ctx: JudgmentToolsContext,
  opts?: { providerName?: string },
) {
  const providerName = opts?.providerName ?? "judgment-read";
  return class JudgmentReadToolProvider
    extends ToolProvider.define(providerName, z.strictObject({}))
    implements ToolProvider
  {
    async $serialize(): Promise<Record<string, never>> {
      return {};
    }

    static override async $parse(): Promise<JudgmentReadToolProvider> {
      return new JudgmentReadToolProvider();
    }

    tools(): Record<string, Tool> {
      return {
        discover_schema: tool({
          description:
            "Return the available Judgment virtual SQL tables and columns (telemetry.traces, telemetry.spans, telemetry.scores, config.judges, config.behaviors, conversations.*).",
          inputSchema: zodSchema(z.object({})),
          execute() {
            return { schema: ctx.db.describeSchema() };
          },
        }),

        sql_query: tool({
          description:
            "Execute a read-only SQLite SELECT/WITH query over telemetry.traces, telemetry.spans, telemetry.scores, config.judges, config.behaviors, and conversations.* tables.",
          inputSchema: zodSchema(
            z.object({
              sql: z.string().min(1).describe("Read-only SQL SELECT or WITH query."),
              max_rows: z
                .number()
                .int()
                .min(1)
                .max(250)
                .nullish()
                .transform((v) => v ?? 100)
                .describe("Maximum rows to return (default 100, max 250)."),
            }),
          ),
          execute({ sql, max_rows }, toolCtx) {
            try {
              const res = ctx.db.query(sql, max_rows) as unknown as Record<string, unknown>;
              return withBoardDelta(ctx, toolCtx?.context?.agentId, res);
            } catch (err) {
              return { error: err instanceof Error ? err.message : String(err) };
            }
          },
        }),

        get_trace: tool({
          description:
            "Fetch a trace record with its spans and judge/behavior scores. For long traces (>25 spans), defaults to compact previews; pass offset/max_spans/only_errors/span_kind to paginate or filter, and call get_span for full untruncated span I/O.",
          inputSchema: zodSchema(
            z.object({
              trace_id: z.string().min(1).describe("The trace_id to inspect."),
              compact: optBool,
              offset: z.number().int().min(0).nullish().transform((v) => v ?? undefined),
              max_spans: z.number().int().min(1).max(150).nullish().transform((v) => v ?? undefined),
              only_errors: optBool,
              span_kind: optString.describe("Optional filter: 'tool', 'llm', or 'agent'."),
            }),
          ),
          execute({ trace_id, compact, offset, max_spans, only_errors, span_kind }, toolCtx) {
            const detail = ctx.db.getTraceWithDetails(trace_id, {
              compact,
              offset,
              maxSpans: max_spans,
              onlyErrors: only_errors,
              spanKind: span_kind,
            });
            if (!detail.trace) {
              return { error: `Trace '${trace_id}' not found.` };
            }
            return withBoardDelta(ctx, toolCtx?.context?.agentId, detail as unknown as Record<string, unknown>);
          },
        }),

        read_trace_batch: tool({
          description:
            "Read a paginated batch of 1–10 compact trace digests side-by-side (user request, ordered tool calls with I/O & errors, final assistant output, and behavior labels/reasons). Best tool for systematically reading traces across a workflow or verifying a batch of candidate trace_ids in one call.",
          inputSchema: zodSchema(
            z.object({
              trace_ids: z
                .array(z.string().min(1))
                .max(10)
                .nullish()
                .transform((v) => v ?? undefined)
                .describe("Explicit list of up to 10 trace_ids to inspect together."),
              trace_name: optString.describe("Filter by workflow (`trace_name`), e.g. 'finance-budget-shift'."),
              attr_key: optString.describe("Optional trace attributes_json key, e.g. 'app.domain'."),
              attr_value: optString.describe("Optional value matching attr_key."),
              model: optString.describe("Optional model filter."),
              only_with_tool_errors: optBool.describe("If true, only return traces with tool/span errors."),
              only_with_behavior_failures: optBool.describe("If true, only return traces flagged by a failure behavior."),
              offset: z.number().int().min(0).nullish().transform((v) => v ?? 0),
              limit: z.number().int().min(1).max(10).nullish().transform((v) => v ?? 6),
            }),
          ),
          execute(
            {
              trace_ids,
              trace_name,
              attr_key,
              attr_value,
              model,
              only_with_tool_errors,
              only_with_behavior_failures,
              offset,
              limit,
            },
            toolCtx,
          ) {
            return withBoardDelta(
              ctx,
              toolCtx?.context?.agentId,
              ctx.db.readTraceBatch({
                traceIds: trace_ids,
                traceName: trace_name,
                attrKey: attr_key,
                attrValue: attr_value,
                model,
                onlyWithToolErrors: only_with_tool_errors,
                onlyWithBehaviorFailures: only_with_behavior_failures,
                offset,
                limit,
              }),
            );
          },
        }),

        get_span: tool({
          description: "Fetch the full untruncated input, output, error, and attributes of one span by trace_id and span_id.",
          inputSchema: zodSchema(
            z.object({
              trace_id: z.string().min(1),
              span_id: z.string().min(1),
            }),
          ),
          execute({ trace_id, span_id }, toolCtx) {
            const span = ctx.db.getSpan(trace_id, span_id);
            return span
              ? withBoardDelta(ctx, toolCtx?.context?.agentId, { span })
              : { error: `Span (${trace_id}, ${span_id}) not found.` };
          },
        }),

        search_spans: tool({
          description:
            "Fast full-text / substring search across span inputs, outputs, error messages, and tool error codes.",
          inputSchema: zodSchema(
            z.object({
              query: z.string().min(1).describe("Keyword, phrase, or substring to search for."),
              span_kind: optString.describe("Optional filter: 'tool', 'agent', or 'llm'."),
              tool_status: optString.describe("Optional filter: 'ok' or 'failed'."),
              limit: z
                .number()
                .int()
                .min(1)
                .max(100)
                .nullish()
                .transform((v) => v ?? 40),
            }),
          ),
          execute({ query, span_kind, tool_status, limit }, toolCtx) {
            return withBoardDelta(ctx, toolCtx?.context?.agentId, {
              matches: ctx.db.searchSpans({
                query,
                spanKind: span_kind,
                toolStatus: tool_status,
                limit,
              }),
            });
          },
        }),

        list_judges: tool({
          description: "List all configured online judges and their behavior labels.",
          inputSchema: zodSchema(z.object({})),
          execute() {
            return toJson({ judges: ctx.db.listJudges() });
          },
        }),

        get_judge: tool({
          description: "Get one judge and its behavior labels by judge_id.",
          inputSchema: zodSchema(
            z.object({
              judge_id: z.string().min(1),
            }),
          ),
          execute({ judge_id }) {
            const j = ctx.db.getJudge(judge_id);
            return j ? toJson({ judge: j }) : { error: `Judge '${judge_id}' not found.` };
          },
        }),

        get_behavior_traces: tool({
          description:
            "List behavior-tagged traces together with failure rates, workflow breakdown, and each judge's explanation (`reason`). Defaults to failure labels (`only_failures: true`); pass filters by judge_name, behavior_id, value_text, or trace_name.",
          inputSchema: zodSchema(
            z.object({
              judge_name: optString.describe("Optional judge name filter, e.g. 'security_and_privacy'."),
              judge_id: optString.describe("Optional judge_id filter."),
              behavior_id: optString.describe("Optional behavior_id filter."),
              value_text: optString.describe("Optional behavior value filter, e.g. 'fail' or 'exposure'."),
              trace_name: optString.describe("Optional workflow (`trace_name`) filter."),
              only_failures: optBool.describe("Filter to failure behavior labels only (default true)."),
              limit: z
                .number()
                .int()
                .min(1)
                .max(120)
                .nullish()
                .transform((v) => v ?? 40),
            }),
          ),
          execute({ judge_name, judge_id, behavior_id, value_text, trace_name, only_failures, limit }, toolCtx) {
            return withBoardDelta(
              ctx,
              toolCtx?.context?.agentId,
              ctx.db.getBehaviorTraces({
                judgeName: judge_name,
                judgeId: judge_id,
                behaviorId: behavior_id,
                valueText: value_text,
                traceName: trace_name,
                onlyFailures: only_failures,
                limit,
              }),
            );
          },
        }),

        get_trace_health_summary: tool({
          description:
            "Return overall trace counts, error rates, latency stats by workflow (trace_name), tool error codes, and behavior label hit rates.",
          inputSchema: zodSchema(z.object({})),
          execute() {
            return toJson(ctx.db.getTraceHealthSummary());
          },
        }),

        list_trace_health_failures: tool({
          description:
            "List recent traces that either have status='error' or received a failure behavior label from an online judge.",
          inputSchema: zodSchema(
            z.object({
              limit: z
                .number()
                .int()
                .min(1)
                .max(100)
                .nullish()
                .transform((v) => v ?? 40),
            }),
          ),
          execute({ limit }) {
            return toJson({ failures: ctx.db.listTraceHealthFailures(limit) });
          },
        }),

        list_issues: tool({
          description:
            "List existing production issues in the project (including needs_review, resolved, ignored, and monitored issues). Call this before creating issues.",
          inputSchema: zodSchema(
            z.object({
              user_status: optString,
              priority: optString,
            }),
          ),
          execute({ user_status, priority }) {
            return toJson({ issues: ctx.issuesStore.listIssues({ user_status, priority }) });
          },
        }),

        get_issue: tool({
          description: "Get full details, citations, and event history for one issue by issue_id.",
          inputSchema: zodSchema(
            z.object({
              issue_id: z.string().min(1),
            }),
          ),
          execute({ issue_id }) {
            const issue = ctx.issuesStore.getIssue(issue_id);
            return issue ? toJson({ issue }) : { error: `Issue '${issue_id}' not found.` };
          },
        }),

        list_memory_entries: tool({
          description:
            "List files stored in Project Agent Memory (such as memory/project_context.md and memory/issues_notebook.md).",
          inputSchema: zodSchema(z.object({})),
          execute() {
            return toJson({ entries: ctx.issuesStore.listMemoryEntries() });
          },
        }),

        read_memory_files: tool({
          description: "Read one or more files from Project Agent Memory by path.",
          inputSchema: zodSchema(
            z.object({
              paths: z.array(z.string().min(1)).min(1),
            }),
          ),
          execute({ paths }) {
            return toJson({ files: ctx.issuesStore.readMemoryFiles(paths) });
          },
        }),
      };
    }
  };
}

export function createJudgmentWriteToolProvider(ctx: JudgmentToolsContext) {
  return class JudgmentWriteToolProvider
    extends ToolProvider.define("judgment-write", z.strictObject({}))
    implements ToolProvider
  {
    async $serialize(): Promise<Record<string, never>> {
      return {};
    }

    static override async $parse(): Promise<JudgmentWriteToolProvider> {
      return new JudgmentWriteToolProvider();
    }

    tools(): Record<string, Tool> {
      return {
        create_issue: tool({
          description:
            "Create one new evidence-backed Production Issue for a distinct recurring root cause. Returns a compact receipt.",
          inputSchema: zodSchema(CreateIssueInputSchema),
          execute(input) {
            try {
              const issue = ctx.issuesStore.createIssue(input);
              return toJson(toCompactIssueReceipt("created", issue));
            } catch (err) {
              return { error: err instanceof Error ? err.message : String(err) };
            }
          },
        }),

        batch_create_issues: tool({
          description:
            "Create multiple evidence-backed Production Issues in a single step (1–30 items). Each item is validated and persisted independently so one error never drops other valid issues.",
          inputSchema: zodSchema(
            z.object({
              issues: z.array(CreateIssueInputSchema).min(1).max(30),
            }),
          ),
          execute({ issues }) {
            let createdCount = 0;
            let errorCount = 0;
            const results = issues.map((item, index) => {
              try {
                const issue = ctx.issuesStore.createIssue(item);
                createdCount += 1;
                return { index, ...toCompactIssueReceipt("created", issue) };
              } catch (err) {
                errorCount += 1;
                return {
                  index,
                  status: "error",
                  title: item.title,
                  error: err instanceof Error ? err.message : String(err),
                };
              }
            });
            return toJson({
              created_count: createdCount,
              error_count: errorCount,
              results,
            });
          },
        }),

        update_issue: tool({
          description:
            "Update an existing Production Issue (e.g. resurfacing a `resolved` issue with fresh trace evidence, or adding evidence to an open `needs_review` issue). Rejects `ignored`, `monitored`, and `merged` issues.",
          inputSchema: zodSchema(UpdateIssueInputSchema),
          execute(input) {
            try {
              const issue = ctx.issuesStore.updateIssue(input);
              return toJson(toCompactIssueReceipt("updated", issue));
            } catch (err) {
              return { error: err instanceof Error ? err.message : String(err) };
            }
          },
        }),

        write_memory_file: tool({
          description:
            "Write the complete updated content of an Agent Memory file (such as memory/issues_notebook.md) to record below-bar watchlist candidates and promotion criteria.",
          inputSchema: zodSchema(
            z.object({
              path: z.string().min(1),
              content: z.string().min(1),
            }),
          ),
          execute({ path, content }) {
            const res = ctx.issuesStore.writeMemoryFile(path, content);
            return toJson({ status: "written", ...res });
          },
        }),
      };
    }
  };
}

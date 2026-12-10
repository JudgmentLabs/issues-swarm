/**
 * @fileoverview Judgment-compatible schemas for Issues and Citations.
 *
 * Uses `.nullish()` normalization on optional fields so open-weight models emitting
 * `null` for optional keys never hit gratuitous schema validation failures.
 */

import { z } from "zod";

const optString = z
  .string()
  .nullish()
  .transform((v) => (v == null || v === "" ? undefined : v))
  .optional();

export const TraceCitationSchema = z.object({
  type: z.literal("trace"),
  trace_id: z.string().min(1),
  label: z.string().min(1),
  quote: optString,
});

export const SpanCitationSchema = z.object({
  type: z.literal("span"),
  trace_id: z.string().min(1),
  span_id: z.string().min(1),
  label: z.string().min(1),
  quote: optString,
});

export const BehaviorCitationSchema = z.object({
  type: z.literal("behavior"),
  behavior_id: z.string().min(1),
  label: z.string().min(1),
});

export const JudgeCitationSchema = z.object({
  type: z.literal("judge"),
  judge_id: z.string().min(1),
  label: z.string().min(1),
});

export const TraceBehaviorCitationSchema = z.object({
  type: z.literal("trace-behavior"),
  trace_id: z.string().min(1),
  behavior_id: optString,
  judge_id: optString,
  judge_name: optString,
  value: z.string().min(1),
  label: z.string().min(1),
});

export const ConversationCitationSchema = z.object({
  type: z.literal("conversation"),
  conversation_id: z.string().min(1),
  label: optString,
  quote: optString,
});

export const ConversationItemCitationSchema = z.object({
  type: z.literal("conversation-item"),
  conversation_id: z.string().min(1),
  item_hash: z.string().min(1),
  label: optString,
  quote: optString,
});

export const ProductionIssueCitationSchema = z.object({
  type: z.literal("production-issue"),
  issue_id: z.string().min(1),
  label: optString,
});

export const AgentCitationSchema = z.discriminatedUnion("type", [
  TraceCitationSchema,
  SpanCitationSchema,
  BehaviorCitationSchema,
  JudgeCitationSchema,
  TraceBehaviorCitationSchema,
  ConversationCitationSchema,
  ConversationItemCitationSchema,
  ProductionIssueCitationSchema,
]);

export type AgentCitation = z.infer<typeof AgentCitationSchema>;

export const IssuePrioritySchema = z.enum(["low", "medium", "high", "critical"]);
export type IssuePriority = z.infer<typeof IssuePrioritySchema>;

export const IssueActivitySchema = z.enum(["new", "ongoing", "increasing", "recurring"]);
export type IssueActivity = z.infer<typeof IssueActivitySchema>;

export const IssueStatusSchema = z.enum([
  "needs_review",
  "fix_in_progress",
  "monitored",
  "ignored",
  "resolved",
  "merged",
]);
export type IssueStatus = z.infer<typeof IssueStatusSchema>;

export const CreateIssueInputSchema = z.object({
  issue_key: z
    .string()
    .min(1)
    .max(120)
    .nullish()
    .transform((v) => v ?? undefined),
  title: z.string().min(1),
  diagnosis: z.string().min(1),
  impact_summary: z.string().nullish().transform((v) => v ?? null),
  priority: IssuePrioritySchema.nullish().transform((v) => v ?? "medium"),
  production_activity: IssueActivitySchema.nullish().transform((v) => v ?? "new"),
  agent_reasoning: z.string().nullish().transform((v) => v ?? null),
  cited_items: z.array(AgentCitationSchema).min(1),
});
export type CreateIssueInput = z.input<typeof CreateIssueInputSchema>;

export const UpdateIssueInputSchema = z.object({
  issue_id: z.string().min(1),
  title: optString,
  diagnosis: optString,
  impact_summary: z.string().nullish(),
  priority: IssuePrioritySchema.nullish().transform((v) => v ?? undefined),
  production_activity: IssueActivitySchema.nullish().transform((v) => v ?? undefined),
  agent_reasoning: z.string().nullish(),
  cited_items: z
    .array(AgentCitationSchema)
    .nullish()
    .transform((v) => v ?? undefined),
  message: optString,
});
export type UpdateIssueInput = z.input<typeof UpdateIssueInputSchema>;

export interface ProductionIssue {
  id: string;
  issue_key: string;
  evidence_source: "traces" | "conversations";
  title: string;
  diagnosis: string;
  impact_summary: string | null;
  priority: IssuePriority;
  user_status: IssueStatus;
  production_activity: IssueActivity;
  agent_reasoning: string | null;
  cited_items: AgentCitation[];
  evidence_count: number;
  first_seen_at: string;
  last_seen_at: string;
  created_at: string;
  updated_at: string;
  events: Array<{
    event_type: "created" | "updated" | "recurring" | "seeded";
    timestamp: string;
    message?: string;
    added_evidence_count?: number;
  }>;
}

export function normalizeIssueKey(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/[^a-z0-9:-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 120);
}

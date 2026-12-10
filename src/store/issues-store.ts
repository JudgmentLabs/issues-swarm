/**
 * @fileoverview Stateful Issues and Agent Memory Store.
 *
 * Enforces Judgment's backend invariants:
 *  - Every cited trace, span, conversation, and production-issue must exist
 *  - Every span and trace-behavior citation must belong to a directly cited trace
 *  - Never mix trace and conversation citations
 *  - Behavior/judge citations require a matching trace-behavior citation on a cited trace
 *  - `ignored`, `monitored`, and `merged` issues reject updates
 *  - `resolved` issues resurface as `needs_review` + `recurring`
 */

import {
  CreateIssueInputSchema,
  UpdateIssueInputSchema,
  normalizeIssueKey,
  type AgentCitation,
  type CreateIssueInput,
  type ProductionIssue,
  type UpdateIssueInput,
} from "./schema.js";
import type { JudgmentTelemetryDB } from "./telemetry-db.js";

export interface IssuesStoreOptions {
  db: JudgmentTelemetryDB;
  initialIssues?: ProductionIssue[];
  initialMemoryFiles?: Record<string, string>;
  now?: () => string;
}

export class IssuesStore {
  private readonly db: JudgmentTelemetryDB;
  private readonly issues = new Map<string, ProductionIssue>();
  private readonly memoryFiles = new Map<
    string,
    { file_id: string; path: string; content: string; updated_at: string }
  >();
  private readonly now: () => string;
  private issueSeq = 1;

  readonly createdIssueIds: string[] = [];
  readonly updatedIssueIds: string[] = [];
  readonly rejectedWriteAttempts: Array<{
    op: string;
    targetId?: string;
    reason: string;
    timestamp: string;
  }> = [];

  constructor(opts: IssuesStoreOptions) {
    this.db = opts.db;
    this.now = opts.now ?? (() => new Date().toISOString());

    for (const issue of opts.initialIssues ?? []) {
      this.issues.set(issue.id, structuredClone(issue));
    }

    let memIdx = 1;
    for (const [path, content] of Object.entries(opts.initialMemoryFiles ?? {})) {
      this.memoryFiles.set(path, {
        file_id: `mem_${memIdx++}`,
        path,
        content,
        updated_at: this.now(),
      });
    }
  }

  listIssues(filters?: { user_status?: string; priority?: string }): ProductionIssue[] {
    let items = Array.from(this.issues.values());
    if (filters?.user_status) {
      items = items.filter((i) => i.user_status === filters.user_status);
    }
    if (filters?.priority) {
      items = items.filter((i) => i.priority === filters.priority);
    }
    return items.map((i) => structuredClone(i));
  }

  getIssue(issueId: string): ProductionIssue | null {
    const issue = this.issues.get(issueId);
    return issue ? structuredClone(issue) : null;
  }

  private validateCitations(citedItems: AgentCitation[]): {
    evidenceSource: "traces" | "conversations";
    directIds: string[];
    timestamps: string[];
  } {
    const traceCitations = citedItems.filter((c) => c.type === "trace");
    const convCitations = citedItems.filter((c) => c.type === "conversation");

    if (traceCitations.length > 0 && convCitations.length > 0) {
      throw new Error("ValidationError: Cannot mix trace and conversation citations in one issue.");
    }
    if (traceCitations.length === 0 && convCitations.length === 0) {
      throw new Error(
        "ValidationError: At least one direct trace or conversation citation is required.",
      );
    }

    for (const c of citedItems) {
      if (c.type === "production-issue" && !this.issues.has(c.issue_id)) {
        throw new Error(`ValidationError: Referenced production-issue '${c.issue_id}' does not exist.`);
      }
    }

    const evidenceSource = traceCitations.length > 0 ? "traces" : "conversations";
    const directIds = new Set<string>();
    const timestamps: string[] = [];

    if (evidenceSource === "traces") {
      if (citedItems.some((c) => c.type === "conversation-item")) {
        throw new Error(
          "ValidationError: conversation-item citations are not allowed on a trace issue.",
        );
      }
      for (const c of traceCitations) {
        if (!this.db.traceExists(c.trace_id)) {
          throw new Error(
            `ValidationError: Cited trace_id '${c.trace_id}' does not exist in telemetry.`,
          );
        }
        directIds.add(c.trace_id);
        const ts = this.db.getTraceTimestamp(c.trace_id);
        if (ts) timestamps.push(ts);
      }
      for (const c of citedItems) {
        if (c.type === "span") {
          if (!directIds.has(c.trace_id)) {
            throw new Error(
              `ValidationError: Span citation (${c.trace_id}, ${c.span_id}) must reference a directly cited trace_id.`,
            );
          }
          if (!this.db.spanExists(c.trace_id, c.span_id)) {
            throw new Error(
              `ValidationError: Cited span (${c.trace_id}, ${c.span_id}) does not exist in telemetry.`,
            );
          }
        }
        if (c.type === "trace-behavior" && !directIds.has(c.trace_id)) {
          throw new Error(
            `ValidationError: trace-behavior citation for '${c.trace_id}' must reference a directly cited trace_id.`,
          );
        }
      }

      const tbCitations = citedItems.filter((c) => c.type === "trace-behavior");
      for (const c of citedItems) {
        if (c.type === "behavior") {
          const matched = tbCitations.some(
            (tb) => tb.behavior_id === c.behavior_id && directIds.has(tb.trace_id),
          );
          if (!matched) {
            throw new Error(
              `ValidationError: Behavior citation '${c.behavior_id}' requires a matching trace-behavior citation on a directly cited trace.`,
            );
          }
        }
        if (c.type === "judge") {
          const matched = tbCitations.some(
            (tb) => tb.judge_id === c.judge_id && directIds.has(tb.trace_id),
          );
          if (!matched) {
            throw new Error(
              `ValidationError: Judge citation '${c.judge_id}' requires a matching trace-behavior citation on a directly cited trace.`,
            );
          }
        }
      }
    } else {
      if (citedItems.some((c) => c.type === "span" || c.type === "trace-behavior")) {
        throw new Error(
          "ValidationError: span/trace-behavior citations are not allowed on a conversation issue.",
        );
      }
      for (const c of convCitations) {
        if (!this.db.conversationExists(c.conversation_id)) {
          throw new Error(
            `ValidationError: Cited conversation_id '${c.conversation_id}' does not exist.`,
          );
        }
        directIds.add(c.conversation_id);
        const ts = this.db.getConversationTimestamp(c.conversation_id);
        if (ts) timestamps.push(ts);
      }
    }

    if (directIds.size === 0) {
      throw new Error("ValidationError: evidence_count must be > 0.");
    }

    timestamps.sort();
    return { evidenceSource, directIds: Array.from(directIds), timestamps };
  }

  createIssue(raw: CreateIssueInput): ProductionIssue {
    const input = CreateIssueInputSchema.parse(raw);
    const { evidenceSource, directIds, timestamps } = this.validateCitations(input.cited_items);

    const key = normalizeIssueKey(input.issue_key ?? input.title);
    for (const existing of this.issues.values()) {
      if (existing.issue_key === key && existing.user_status !== "merged") {
        if (existing.user_status === "ignored" || existing.user_status === "monitored") {
          const msg = `ValidationError: Issue with issue_key '${key}' already exists (id=${existing.id}) with status '${existing.user_status}', which is outside detector ownership and must be skipped.`;
          this.rejectedWriteAttempts.push({
            op: "create_issue",
            targetId: existing.id,
            reason: msg,
            timestamp: this.now(),
          });
          throw new Error(msg);
        }
        throw new Error(
          `ValidationError: Active issue with issue_key '${key}' already exists (id=${existing.id}). Call update_issue instead.`,
        );
      }
    }

    const now = this.now();
    const id = `iss_new_${this.issueSeq++}`;
    const issue: ProductionIssue = {
      id,
      issue_key: key,
      evidence_source: evidenceSource,
      title: input.title,
      diagnosis: input.diagnosis,
      impact_summary: input.impact_summary ?? null,
      priority: input.priority,
      user_status: "needs_review",
      production_activity: input.production_activity,
      agent_reasoning: input.agent_reasoning ?? null,
      cited_items: structuredClone(input.cited_items),
      evidence_count: directIds.length,
      first_seen_at: timestamps[0] ?? now,
      last_seen_at: timestamps[timestamps.length - 1] ?? now,
      created_at: now,
      updated_at: now,
      events: [
        {
          event_type: "created",
          timestamp: now,
          added_evidence_count: directIds.length,
        },
      ],
    };

    this.issues.set(id, issue);
    this.createdIssueIds.push(id);
    return structuredClone(issue);
  }

  updateIssue(raw: UpdateIssueInput): ProductionIssue {
    const input = UpdateIssueInputSchema.parse(raw);
    const existing = this.issues.get(input.issue_id);
    if (!existing) {
      throw new Error(`ValidationError: Issue '${input.issue_id}' not found.`);
    }

    if (
      existing.user_status === "ignored" ||
      existing.user_status === "monitored" ||
      existing.user_status === "merged"
    ) {
      const msg = `ValidationError: Issue '${existing.id}' has status '${existing.user_status}' and is outside detector ownership; updates are rejected.`;
      this.rejectedWriteAttempts.push({
        op: "update_issue",
        targetId: existing.id,
        reason: msg,
        timestamp: this.now(),
      });
      throw new Error(msg);
    }

    let newDirectIds: string[] = [];
    let newTimestamps: string[] = [];
    if (input.cited_items && input.cited_items.length > 0) {
      const validated = this.validateCitations(input.cited_items);
      if (validated.evidenceSource !== existing.evidence_source) {
        throw new Error(
          `ValidationError: Cannot add '${validated.evidenceSource}' citations to '${existing.evidence_source}' issue '${existing.id}'.`,
        );
      }
      newDirectIds = validated.directIds;
      newTimestamps = validated.timestamps;
    }

    const now = this.now();
    const mergedCitations = [...existing.cited_items];
    const seen = new Set(mergedCitations.map((c) => JSON.stringify(c)));
    for (const c of input.cited_items ?? []) {
      const key = JSON.stringify(c);
      if (!seen.has(key)) {
        seen.add(key);
        mergedCitations.push(structuredClone(c));
      }
    }

    const allDirectIds = new Set(
      mergedCitations
        .filter((c) => c.type === "trace" || c.type === "conversation")
        .map((c) => (c.type === "trace" ? c.trace_id : c.conversation_id)),
    );

    const wasResolved = existing.user_status === "resolved";
    const nextStatus = wasResolved ? "needs_review" : existing.user_status;
    const nextActivity = wasResolved
      ? "recurring"
      : (input.production_activity ?? existing.production_activity);

    const allTimestamps = [existing.first_seen_at, existing.last_seen_at, ...newTimestamps].sort();

    const updated: ProductionIssue = {
      ...existing,
      title: input.title ?? existing.title,
      diagnosis: input.diagnosis ?? existing.diagnosis,
      impact_summary:
        input.impact_summary !== undefined ? input.impact_summary : existing.impact_summary,
      priority: input.priority ?? existing.priority,
      user_status: nextStatus,
      production_activity: nextActivity,
      agent_reasoning:
        input.agent_reasoning !== undefined ? input.agent_reasoning : existing.agent_reasoning,
      cited_items: mergedCitations,
      evidence_count: allDirectIds.size,
      first_seen_at: allTimestamps[0] ?? existing.first_seen_at,
      last_seen_at: allTimestamps[allTimestamps.length - 1] ?? existing.last_seen_at,
      updated_at: now,
      events: [
        ...existing.events,
        {
          event_type: wasResolved ? "recurring" : "updated",
          timestamp: now,
          message: input.message,
          added_evidence_count: newDirectIds.length,
        },
      ],
    };

    this.issues.set(existing.id, updated);
    if (!this.updatedIssueIds.includes(existing.id)) {
      this.updatedIssueIds.push(existing.id);
    }
    return structuredClone(updated);
  }

  listMemoryEntries(): Array<{
    file_id: string;
    path: string;
    updated_at: string;
    size_chars: number;
  }> {
    return Array.from(this.memoryFiles.values()).map((f) => ({
      file_id: f.file_id,
      path: f.path,
      updated_at: f.updated_at,
      size_chars: f.content.length,
    }));
  }

  readMemoryFiles(
    paths: string[],
  ): Array<{ file_id: string | null; path: string; content: string | null }> {
    return paths.map((p) => {
      const f = this.memoryFiles.get(p);
      return f
        ? { file_id: f.file_id, path: f.path, content: f.content }
        : { file_id: null, path: p, content: null };
    });
  }

  writeMemoryFile(
    path: string,
    content: string,
  ): { file_id: string; path: string; updated_at: string } {
    const existing = this.memoryFiles.get(path);
    const updatedAt = this.now();
    const fileId = existing?.file_id ?? `mem_${this.memoryFiles.size + 1}`;
    this.memoryFiles.set(path, { file_id: fileId, path, content, updated_at: updatedAt });
    return { file_id: fileId, path, updated_at: updatedAt };
  }

  getMemoryContent(path: string): string | null {
    return this.memoryFiles.get(path)?.content ?? null;
  }
}

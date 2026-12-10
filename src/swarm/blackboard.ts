/**
 * @fileoverview Typed, Two-Tier Trust Blackboard for the Luna SQL Issues Swarm.
 *
 * Implements the proven LLM blackboard mechanics from recent literature & production teams:
 *  - Typed sections (`finding`, `ruled_out`, `open_lead`, `coverage`) instead of a noisy chat log
 *  - Two-tier trust: subagents post `proposed` entries; ONLY Lead promotes to `verified`
 *  - Write-time SQLite provenance validation: rejects hallucinated trace_ids/span_ids before
 *    they can poison sibling subagents (Terrarium / Claude Code hook pattern)
 *  - Hard-delete Cleaner (`delete_ids`): Lead removes rejected/superseded entries between waves
 *    rather than leaving dead rows that pollute attention (LbMAS ablation)
 *  - KV-cache-safe tail-delta digests (`renderDeltaForAgent`): keeps system prompts immutable
 *    and appends a compact <=1,100-char `<board_delta v="N">` footer to tool returns ONLY when
 *    new entries appear since that agent's last seen version (Manus pattern).
 */

import type { JudgmentTelemetryDB } from "../store/telemetry-db.js";

export type BlackboardEntryKind = "finding" | "ruled_out" | "open_lead" | "coverage";
export type BlackboardTrustStatus = "proposed" | "verified" | "open" | "resolved";

export interface BlackboardEntry {
  readonly id: string;
  readonly kind: BlackboardEntryKind;
  status: BlackboardTrustStatus;
  readonly author: string;
  readonly workflow: string;
  summary: string;
  reason?: string;
  assumptions?: string;
  trace_ids: string[];
  span_ids: string[];
  traces_checked?: number;
  readonly createdAtVersion: number;
  updatedAtVersion: number;
  readonly timestamp: string;
}

export interface BlackboardPublishItem {
  readonly kind: BlackboardEntryKind;
  readonly workflow: string;
  readonly summary: string;
  readonly reason?: string;
  readonly assumptions?: string;
  readonly trace_ids?: string[];
  readonly span_ids?: string[];
  readonly traces_checked?: number;
}

export interface BlackboardCurateInput {
  readonly promote_ids?: string[];
  readonly delete_ids?: string[];
  readonly add_verified?: BlackboardPublishItem[];
}

export interface BlackboardSnapshot {
  readonly version: number;
  readonly entries: BlackboardEntry[];
  readonly deletedCount: number;
  readonly rejectedWritesCount: number;
}

const MAX_SUMMARY_CHARS = 420;
const MAX_REASON_CHARS = 340;
const MAX_DELTA_CHARS = 1_100;
const MAX_READ_CHARS = 60_000;

function clamp(text: string, max: number): string {
  const clean = text.replace(/\s+/g, " ").trim();
  return clean.length <= max ? clean : `${clean.slice(0, max - 3)}...`;
}

function normKey(kind: string, workflow: string, summary: string): string {
  return `${kind}::${workflow.toLowerCase().trim()}::${summary.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim().slice(0, 80)}`;
}

export class SwarmBlackboard {
  private version = 0;
  private readonly entries = new Map<string, BlackboardEntry>();
  private readonly agentCursor = new Map<string, number>();
  private readonly seqByKind: Record<BlackboardEntryKind, number> = {
    finding: 0,
    ruled_out: 0,
    open_lead: 0,
    coverage: 0,
  };
  private deletedCount = 0;
  private rejectedWritesCount = 0;

  constructor(
    private readonly db: JudgmentTelemetryDB,
    private readonly log?: (msg: string) => void,
  ) {}

  getVersion(): number {
    return this.version;
  }

  countByAuthor(author: string): number {
    let n = 0;
    for (const e of this.entries.values()) {
      if (e.author === author) n += 1;
    }
    return n;
  }

  private nextId(kind: BlackboardEntryKind): string {
    const prefix: Record<BlackboardEntryKind, string> = {
      finding: "F",
      ruled_out: "T",
      open_lead: "L",
      coverage: "C",
    };
    this.seqByKind[kind] += 1;
    return `${prefix[kind]}${this.seqByKind[kind]}`;
  }

  /**
   * Publishes one item with deterministic SQLite trace/span provenance validation
   * and automatic merge-deduplication for identical `(kind, workflow, summary)` keys.
   */
  publishOne(params: {
    author: string;
    authorRole: "lead" | "subagent";
    item: BlackboardPublishItem;
    forceVerified?: boolean;
  }): { ok: true; id: string; merged: boolean; version: number } | { ok: false; error: string } {
    const { author, authorRole, item } = params;
    const workflow = clamp(item.workflow || "global", 80);
    const summary = clamp(item.summary || "", MAX_SUMMARY_CHARS);
    if (!summary) {
      this.rejectedWritesCount += 1;
      return { ok: false, error: "Blackboard entry requires a non-empty summary." };
    }

    const traceIds = Array.from(new Set((item.trace_ids ?? []).map((t) => t.trim()).filter(Boolean)));
    const spanIds = Array.from(new Set((item.span_ids ?? []).map((s) => s.trim()).filter(Boolean)));

    if (item.kind === "finding" && traceIds.length === 0) {
      this.rejectedWritesCount += 1;
      return {
        ok: false,
        error: "Blackboard 'finding' entries require at least 1 real trace_id verified from SQLite.",
      };
    }

    // Deterministic provenance check: reject non-existent trace_ids immediately.
    const invalidTraces = traceIds.filter((tid) => !this.db.traceExists(tid));
    if (invalidTraces.length > 0) {
      this.rejectedWritesCount += 1;
      return {
        ok: false,
        error: `Rejected blackboard write: non-existent trace_id(s) [${invalidTraces.slice(0, 5).join(", ")}]. Cite only exact IDs returned by SQL/tools.`,
      };
    }

    // When span_ids are provided alongside trace_ids, verify each span exists on at least one cited trace.
    if (spanIds.length > 0 && traceIds.length > 0) {
      const invalidSpans = spanIds.filter((sid) => !traceIds.some((tid) => this.db.spanExists(tid, sid)));
      if (invalidSpans.length > 0) {
        this.rejectedWritesCount += 1;
        return {
          ok: false,
          error: `Rejected blackboard write: span_id(s) [${invalidSpans.slice(0, 5).join(", ")}] do not exist on the cited trace_ids.`,
        };
      }
    }

    // Deduplicate identical (kind, workflow, summary) by merging trace/span evidence.
    const key = normKey(item.kind, workflow, summary);
    for (const existing of this.entries.values()) {
      if (normKey(existing.kind, existing.workflow, existing.summary) === key) {
        existing.trace_ids = Array.from(new Set([...existing.trace_ids, ...traceIds])).slice(0, 15);
        existing.span_ids = Array.from(new Set([...existing.span_ids, ...spanIds])).slice(0, 15);
        if (item.reason && !existing.reason) existing.reason = clamp(item.reason, MAX_REASON_CHARS);
        if (item.assumptions && !existing.assumptions) {
          existing.assumptions = clamp(item.assumptions, MAX_REASON_CHARS);
        }
        if (params.forceVerified && authorRole === "lead") {
          existing.status = existing.kind === "open_lead" ? "resolved" : "verified";
        }
        this.version += 1;
        existing.updatedAtVersion = this.version;
        return { ok: true, id: existing.id, merged: true, version: this.version };
      }
    }

    this.version += 1;
    const isVerified = authorRole === "lead" && (params.forceVerified ?? true);
    const status: BlackboardTrustStatus =
      item.kind === "open_lead"
        ? "open"
        : item.kind === "coverage"
          ? "verified"
          : isVerified
            ? "verified"
            : "proposed";

    const id = this.nextId(item.kind);
    const entry: BlackboardEntry = {
      id,
      kind: item.kind,
      status,
      author,
      workflow,
      summary,
      ...(item.reason ? { reason: clamp(item.reason, MAX_REASON_CHARS) } : {}),
      ...(item.assumptions ? { assumptions: clamp(item.assumptions, MAX_REASON_CHARS) } : {}),
      trace_ids: traceIds.slice(0, 15),
      span_ids: spanIds.slice(0, 15),
      ...(item.traces_checked !== undefined ? { traces_checked: item.traces_checked } : {}),
      createdAtVersion: this.version,
      updatedAtVersion: this.version,
      timestamp: new Date().toISOString(),
    };
    this.entries.set(id, entry);
    this.log?.(
      `  [board v${this.version}] ${author} +${id} (${entry.kind}/${entry.status} @ ${workflow}): ${summary.slice(0, 90)}`,
    );
    return { ok: true, id, merged: false, version: this.version };
  }

  /**
   * Lead-only curation: promote verified findings/traps, resolve leads, add verified entries,
   * and HARD-DELETE rejected/superseded entries (LbMAS Cleaner pattern).
   */
  curate(author: string, input: BlackboardCurateInput): {
    version: number;
    promoted: string[];
    deleted: string[];
    added: Array<{ id?: string; ok: boolean; error?: string }>;
  } {
    const promoted: string[] = [];
    const deleted: string[] = [];
    const added: Array<{ id?: string; ok: boolean; error?: string }> = [];

    for (const id of input.promote_ids ?? []) {
      const entry = this.entries.get(id);
      if (!entry) continue;
      entry.status = entry.kind === "open_lead" ? "resolved" : "verified";
      this.version += 1;
      entry.updatedAtVersion = this.version;
      promoted.push(id);
    }

    for (const id of input.delete_ids ?? []) {
      if (this.entries.delete(id)) {
        this.deletedCount += 1;
        this.version += 1;
        deleted.push(id);
      }
    }

    for (const item of input.add_verified ?? []) {
      const res = this.publishOne({
        author,
        authorRole: "lead",
        item,
        forceVerified: true,
      });
      added.push(res.ok ? { ok: true, id: res.id } : { ok: false, error: res.error });
    }

    if (promoted.length > 0 || deleted.length > 0) {
      this.log?.(
        `  [board v${this.version}] ${author} curated: promoted=[${promoted.join(",")}] deleted=[${deleted.join(",")}]`,
      );
    }
    return { version: this.version, promoted, deleted, added };
  }

  /**
   * Returns a compact `<board_delta v="N">` string containing ONLY entries updated since
   * this agent's last tool response (excluding the agent's own writes). Returns null when
   * nothing new is relevant, keeping KV-cache 100% intact and token overhead near zero.
   */
  renderDeltaForAgent(agentName: string): string | null {
    const lastSeen = this.agentCursor.get(agentName) ?? 0;
    if (this.version <= lastSeen) return null;

    const fresh = Array.from(this.entries.values()).filter(
      (e) => e.updatedAtVersion > lastSeen && e.author !== agentName,
    );
    this.agentCursor.set(agentName, this.version);
    if (fresh.length === 0) return null;

    // Prioritize verified traps & findings first, then open leads, then sibling proposals/coverage.
    const rank = (e: BlackboardEntry): number => {
      if (e.kind === "ruled_out" && e.status === "verified") return 0;
      if (e.kind === "finding" && e.status === "verified") return 1;
      if (e.kind === "open_lead" && e.status === "open") return 2;
      if (e.kind === "ruled_out") return 3;
      if (e.kind === "finding") return 4;
      return 5;
    };
    fresh.sort((a, b) => rank(a) - rank(b) || b.updatedAtVersion - a.updatedAtVersion);

    const lines: string[] = [`<board_delta v="${this.version}">`];
    let chars = lines[0]!.length;
    let included = 0;
    for (const e of fresh) {
      const badge = e.status === "verified" ? `${e.id} VERIFIED` : e.id;
      const traceNote =
        e.trace_ids.length > 0
          ? ` [${e.trace_ids.length} trace(s): ${e.trace_ids.slice(0, 3).join(", ")}]`
          : "";
      const line = `[${badge} ${e.kind}] ${e.workflow} (by ${e.author}): ${e.summary}${traceNote}`;
      if (included > 0 && chars + line.length + 70 > MAX_DELTA_CHARS) {
        lines.push(`...(+${fresh.length - included} more; call board_read for details)`);
        break;
      }
      lines.push(line);
      chars += line.length + 1;
      included += 1;
    }
    lines.push("Use board_read if relevant to your slice.", "</board_delta>");
    return lines.join("\n");
  }

  /**
   * Explicit filtered read of active blackboard entries (hard-deleted entries are absent).
   * Supports `offset` pagination so large finding registers can always be walked completely.
   */
  read(filters?: {
    id?: string;
    kind?: BlackboardEntryKind;
    workflow?: string;
    status?: BlackboardTrustStatus;
    offset?: number;
  }): {
    version: number;
    total_active: number;
    counts_by_kind: Record<BlackboardEntryKind, number>;
    total_matching: number;
    offset: number;
    returned: number;
    truncated: boolean;
    next_offset: number | null;
    entries: BlackboardEntry[];
  } {
    const countsByKind: Record<BlackboardEntryKind, number> = {
      finding: 0,
      ruled_out: 0,
      open_lead: 0,
      coverage: 0,
    };
    for (const e of this.entries.values()) {
      countsByKind[e.kind] += 1;
    }

    if (filters?.id) {
      const e = this.entries.get(filters.id);
      return {
        version: this.version,
        total_active: this.entries.size,
        counts_by_kind: countsByKind,
        total_matching: e ? 1 : 0,
        offset: 0,
        returned: e ? 1 : 0,
        truncated: false,
        next_offset: null,
        entries: e ? [structuredClone(e)] : [],
      };
    }

    let items = Array.from(this.entries.values());
    if (filters?.kind) items = items.filter((e) => e.kind === filters.kind);
    if (filters?.workflow) {
      const wf = filters.workflow.toLowerCase();
      items = items.filter((e) => e.workflow.toLowerCase().includes(wf));
    }
    if (filters?.status) items = items.filter((e) => e.status === filters.status);

    // Deterministic ascending creation order (F1, F2, ..., FN) so pagination never shifts or drops early findings.
    items.sort((a, b) => a.createdAtVersion - b.createdAtVersion);

    const startOffset = Math.max(0, Math.floor(filters?.offset ?? 0));
    const slice = items.slice(startOffset);

    const out: BlackboardEntry[] = [];
    let used = 0;
    let truncated = false;
    for (const item of slice) {
      const copy = structuredClone(item);
      const sz = JSON.stringify(copy).length;
      if (out.length > 0 && used + sz > MAX_READ_CHARS) {
        truncated = true;
        break;
      }
      out.push(copy);
      used += sz;
    }
    const nextOffset = truncated ? startOffset + out.length : null;
    return {
      version: this.version,
      total_active: this.entries.size,
      counts_by_kind: countsByKind,
      total_matching: items.length,
      offset: startOffset,
      returned: out.length,
      truncated,
      next_offset: nextOffset,
      entries: out,
    };
  }

  getSnapshot(): BlackboardSnapshot {
    return {
      version: this.version,
      entries: Array.from(this.entries.values()).map((e) => structuredClone(e)),
      deletedCount: this.deletedCount,
      rejectedWritesCount: this.rejectedWritesCount,
    };
  }
}

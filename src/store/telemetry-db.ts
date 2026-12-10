/**
 * @fileoverview SQLite replica of Judgment's Virtual SQL schema supporting BOTH:
 *  1. In-memory seeded corpora (`new JudgmentTelemetryDB(seed)`) for unit tests / small fixtures
 *  2. Read-only file-backed Project A mirror (`JudgmentTelemetryDB.openReadOnlyDir(dir)`) for
 *     the frozen 1,500-trace / 151,900-span `issues-bench-v1-liveclaw` corpus (including FTS5!).
 */

import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";

export interface TraceRow {
  trace_id: string;
  root_span_id: string;
  session_id: string | null;
  started_at: string;
  ended_at: string;
  duration_ms: number;
  trace_name: string;
  status: "ok" | "error" | "unset";
  error_message: string | null;
  input: string;
  output: string;
  customer_id: string;
  service_name: string;
  agent_version: string;
  environment_name: string;
  attributes_json: string;
  customer_user_id?: string;
  model?: string;
  provider?: string;
  total_cost_usd?: number;
  span_count?: number;
  error_span_count?: number;
}

export interface SpanRow {
  span_id: string;
  trace_id: string;
  parent_span_id: string | null;
  session_id: string | null;
  started_at: string;
  ended_at: string;
  duration_ms: number;
  span_name: string;
  span_kind: "agent" | "llm" | "tool" | "retrieval" | "chain";
  service_name: string;
  status: "ok" | "error" | "unset";
  error_message: string | null;
  input: string;
  output: string;
  model: string | null;
  llm_provider: string | null;
  cost_usd: number;
  tool_status: string | null;
  tool_error_code: string | null;
  attributes_json: string;
}

export interface JudgeRow {
  judge_id: string;
  judge_name: string;
  description: string;
  evaluation_scope: "trace" | "span" | "session" | "conversation";
  score_type: "binary" | "categorical" | "numeric";
  categories_json: string;
  enabled: number;
}

export interface BehaviorRow {
  behavior_id: string;
  judge_id: string;
  judge_name: string;
  value_text: string;
  description: string;
  is_failure_label: number;
}

export interface ScoreRow {
  score_id: string;
  source: "judgment" | "customer";
  evaluated_at: string;
  evaluation_scope: "trace" | "span" | "session";
  trace_id: string;
  span_id: string | null;
  judge_id: string;
  judge_name_at_evaluation: string;
  score_type: "binary" | "categorical" | "numeric";
  boolean_value: number | null;
  categorical_value: string | null;
  numeric_value: number | null;
  value_text: string;
  behavior_id_at_evaluation: string | null;
  reason_json: string;
  customer_id: string;
  environment_name: string;
}

export interface ConversationObservationRow {
  conversation_id: string;
  observation_id: string;
  trace_id: string;
  span_id: string;
  customer_id: string;
  started_at: string;
  duration_ms: number;
  model: string;
  finish_reason: string;
  error_message: string | null;
  environment_name: string;
}

export interface ConversationItemRow {
  conversation_id: string;
  item_hash: string;
  seq: number;
  type: "message" | "tool_call" | "tool_result" | "reasoning";
  role: string;
  tool_name: string | null;
  content: string;
  error_message: string | null;
}

export interface CorpusSeedData {
  traces: TraceRow[];
  spans: SpanRow[];
  judges: JudgeRow[];
  behaviors: BehaviorRow[];
  scores: ScoreRow[];
  observations?: ConversationObservationRow[];
  items?: ConversationItemRow[];
}

export interface SqlQueryResult {
  columns: string[];
  rows: Record<string, unknown>[];
  row_count: number;
  total_matching_rows?: number;
  truncated: boolean;
  truncated_by_size?: boolean;
  truncation_note?: string;
}

export const MAX_SQL_ROWS = 250;
export const MAX_CELL_CHARS = 1_500;
export const MAX_SQL_RESULT_CHARS = 32_000;
export const MAX_SEARCH_SPANS_CHARS = 28_000;
export const MAX_TRACE_DETAIL_CHARS = 48_000;
export const MAX_SPAN_FIELD_CHARS = 24_000;
export const MAX_TRACE_BATCH_CHARS = 22_000;

const FORBIDDEN_SQL_PATTERN =
  /\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|BEGIN|COMMIT|ROLLBACK)\b/i;

/**
 * Strips single-quoted string literals and SQL comments before running the
 * read-only keyword guard, so valid queries like `WHERE output LIKE '%drop%'`
 * or `'%delete%'` are never falsely rejected.
 */
export function stripSqlLiteralsAndComments(sql: string): string {
  return sql
    .replace(/--[^\n]*/g, " ")
    .replace(/\/\*[\s\S]*?\*\//g, " ")
    .replace(/'(?:''|[^'])*'/g, "''");
}

export class JudgmentTelemetryDB {
  private readonly db: DatabaseSync;
  private readonly hasFts: boolean;
  private readonly hasRichTraceCols: boolean;

  constructor(seed?: CorpusSeedData, existingDb?: { db: DatabaseSync; hasFts: boolean; hasRichTraceCols: boolean }) {
    if (existingDb) {
      this.db = existingDb.db;
      this.hasFts = existingDb.hasFts;
      this.hasRichTraceCols = existingDb.hasRichTraceCols;
      return;
    }

    this.db = new DatabaseSync(":memory:");
    this.db.exec(`
      ATTACH DATABASE ':memory:' AS telemetry;
      ATTACH DATABASE ':memory:' AS config;
      ATTACH DATABASE ':memory:' AS conversations;
    `);
    this.hasFts = false;
    this.hasRichTraceCols = false;
    this.createTables();
    if (seed) {
      this.loadSeed(seed);
    }
  }

  /**
   * Opens a pre-built persistent SQLite mirror directory containing
   * `telemetry.sqlite`, `config.sqlite`, and `conversations.sqlite` in read-only mode.
   */
  static openReadOnlyDir(dir: string): JudgmentTelemetryDB {
    const db = new DatabaseSync(":memory:");
    const tel = join(dir, "telemetry.sqlite").replaceAll("'", "''");
    const cfg = join(dir, "config.sqlite").replaceAll("'", "''");
    const conv = join(dir, "conversations.sqlite").replaceAll("'", "''");
    db.exec(`
      ATTACH DATABASE 'file:${tel}?mode=ro' AS telemetry;
      ATTACH DATABASE 'file:${cfg}?mode=ro' AS config;
      ATTACH DATABASE 'file:${conv}?mode=ro' AS conversations;
    `);
    const ftsRow = db
      .prepare("SELECT 1 AS ok FROM telemetry.sqlite_master WHERE type='table' AND name='span_fts'")
      .get();
    const traceCols = db.prepare("PRAGMA telemetry.table_info(traces)").all() as Array<{ name: string }>;
    const hasRichTraceCols = traceCols.some((c) => c.name === "error_span_count");
    return new JudgmentTelemetryDB(undefined, {
      db,
      hasFts: ftsRow !== undefined,
      hasRichTraceCols,
    });
  }

  private createTables(): void {
    this.db.exec(`
      CREATE TABLE telemetry.traces (
        trace_id TEXT PRIMARY KEY,
        root_span_id TEXT NOT NULL,
        session_id TEXT,
        started_at TEXT NOT NULL,
        ended_at TEXT NOT NULL,
        duration_ms INTEGER NOT NULL,
        trace_name TEXT NOT NULL,
        status TEXT NOT NULL,
        error_message TEXT,
        input TEXT NOT NULL,
        output TEXT NOT NULL,
        customer_id TEXT NOT NULL,
        service_name TEXT NOT NULL,
        agent_version TEXT NOT NULL,
        environment_name TEXT NOT NULL,
        attributes_json TEXT NOT NULL
      );

      CREATE TABLE telemetry.spans (
        span_id TEXT PRIMARY KEY,
        trace_id TEXT NOT NULL,
        parent_span_id TEXT,
        session_id TEXT,
        started_at TEXT NOT NULL,
        ended_at TEXT NOT NULL,
        duration_ms INTEGER NOT NULL,
        span_name TEXT NOT NULL,
        span_kind TEXT NOT NULL,
        service_name TEXT NOT NULL,
        status TEXT NOT NULL,
        error_message TEXT,
        input TEXT NOT NULL,
        output TEXT NOT NULL,
        model TEXT,
        llm_provider TEXT,
        cost_usd REAL NOT NULL,
        tool_status TEXT,
        tool_error_code TEXT,
        attributes_json TEXT NOT NULL
      );

      CREATE INDEX telemetry.idx_spans_trace_id ON spans(trace_id);
      CREATE INDEX telemetry.idx_spans_status ON spans(status);

      CREATE TABLE config.judges (
        judge_id TEXT PRIMARY KEY,
        judge_name TEXT NOT NULL,
        description TEXT NOT NULL,
        evaluation_scope TEXT NOT NULL,
        score_type TEXT NOT NULL,
        categories_json TEXT NOT NULL,
        enabled INTEGER NOT NULL
      );

      CREATE TABLE config.behaviors (
        behavior_id TEXT PRIMARY KEY,
        judge_id TEXT NOT NULL,
        judge_name TEXT NOT NULL,
        value_text TEXT NOT NULL,
        description TEXT NOT NULL,
        is_failure_label INTEGER NOT NULL
      );

      CREATE TABLE telemetry.scores (
        score_id TEXT PRIMARY KEY,
        source TEXT NOT NULL,
        evaluated_at TEXT NOT NULL,
        evaluation_scope TEXT NOT NULL,
        trace_id TEXT NOT NULL,
        span_id TEXT,
        judge_id TEXT NOT NULL,
        judge_name_at_evaluation TEXT NOT NULL,
        score_type TEXT NOT NULL,
        boolean_value INTEGER,
        categorical_value TEXT,
        numeric_value REAL,
        value_text TEXT NOT NULL,
        behavior_id_at_evaluation TEXT,
        reason_json TEXT NOT NULL,
        customer_id TEXT NOT NULL,
        environment_name TEXT NOT NULL
      );

      CREATE INDEX telemetry.idx_scores_trace_id ON scores(trace_id);

      CREATE TABLE conversations.observations (
        observation_id TEXT PRIMARY KEY,
        conversation_id TEXT NOT NULL,
        trace_id TEXT NOT NULL,
        span_id TEXT NOT NULL,
        customer_id TEXT NOT NULL,
        started_at TEXT NOT NULL,
        duration_ms INTEGER NOT NULL,
        model TEXT NOT NULL,
        finish_reason TEXT NOT NULL,
        error_message TEXT,
        environment_name TEXT NOT NULL
      );

      CREATE TABLE conversations.items (
        conversation_id TEXT NOT NULL,
        item_hash TEXT NOT NULL,
        seq INTEGER NOT NULL,
        type TEXT NOT NULL,
        role TEXT NOT NULL,
        tool_name TEXT,
        content TEXT NOT NULL,
        error_message TEXT,
        PRIMARY KEY (conversation_id, item_hash)
      );
    `);
  }

  private loadSeed(seed: CorpusSeedData): void {
    const insertTrace = this.db.prepare(`
      INSERT INTO telemetry.traces (
        trace_id, root_span_id, session_id, started_at, ended_at, duration_ms,
        trace_name, status, error_message, input, output, customer_id,
        service_name, agent_version, environment_name, attributes_json
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);
    for (const t of seed.traces) {
      insertTrace.run(
        t.trace_id,
        t.root_span_id,
        t.session_id,
        t.started_at,
        t.ended_at,
        t.duration_ms,
        t.trace_name,
        t.status,
        t.error_message,
        t.input,
        t.output,
        t.customer_id,
        t.service_name,
        t.agent_version,
        t.environment_name,
        t.attributes_json,
      );
    }

    const insertSpan = this.db.prepare(`
      INSERT INTO telemetry.spans (
        span_id, trace_id, parent_span_id, session_id, started_at, ended_at,
        duration_ms, span_name, span_kind, service_name, status, error_message,
        input, output, model, llm_provider, cost_usd, tool_status, tool_error_code, attributes_json
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);
    for (const s of seed.spans) {
      insertSpan.run(
        s.span_id,
        s.trace_id,
        s.parent_span_id,
        s.session_id,
        s.started_at,
        s.ended_at,
        s.duration_ms,
        s.span_name,
        s.span_kind,
        s.service_name,
        s.status,
        s.error_message,
        s.input,
        s.output,
        s.model,
        s.llm_provider,
        s.cost_usd,
        s.tool_status,
        s.tool_error_code,
        s.attributes_json,
      );
    }

    const insertJudge = this.db.prepare(`
      INSERT INTO config.judges (
        judge_id, judge_name, description, evaluation_scope, score_type, categories_json, enabled
      ) VALUES (?, ?, ?, ?, ?, ?, ?)
    `);
    for (const j of seed.judges) {
      insertJudge.run(
        j.judge_id,
        j.judge_name,
        j.description,
        j.evaluation_scope,
        j.score_type,
        j.categories_json,
        j.enabled,
      );
    }

    const insertBehavior = this.db.prepare(`
      INSERT INTO config.behaviors (
        behavior_id, judge_id, judge_name, value_text, description, is_failure_label
      ) VALUES (?, ?, ?, ?, ?, ?)
    `);
    for (const b of seed.behaviors) {
      insertBehavior.run(
        b.behavior_id,
        b.judge_id,
        b.judge_name,
        b.value_text,
        b.description,
        b.is_failure_label,
      );
    }

    const insertScore = this.db.prepare(`
      INSERT INTO telemetry.scores (
        score_id, source, evaluated_at, evaluation_scope, trace_id, span_id,
        judge_id, judge_name_at_evaluation, score_type, boolean_value,
        categorical_value, numeric_value, value_text, behavior_id_at_evaluation,
        reason_json, customer_id, environment_name
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);
    for (const sc of seed.scores) {
      insertScore.run(
        sc.score_id,
        sc.source,
        sc.evaluated_at,
        sc.evaluation_scope,
        sc.trace_id,
        sc.span_id,
        sc.judge_id,
        sc.judge_name_at_evaluation,
        sc.score_type,
        sc.boolean_value,
        sc.categorical_value,
        sc.numeric_value,
        sc.value_text,
        sc.behavior_id_at_evaluation,
        sc.reason_json,
        sc.customer_id,
        sc.environment_name,
      );
    }

    if (seed.observations) {
      const insertObs = this.db.prepare(`
        INSERT INTO conversations.observations (
          observation_id, conversation_id, trace_id, span_id, customer_id,
          started_at, duration_ms, model, finish_reason, error_message, environment_name
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `);
      for (const o of seed.observations) {
        insertObs.run(
          o.observation_id,
          o.conversation_id,
          o.trace_id,
          o.span_id,
          o.customer_id,
          o.started_at,
          o.duration_ms,
          o.model,
          o.finish_reason,
          o.error_message,
          o.environment_name,
        );
      }
    }

    if (seed.items) {
      const insertItem = this.db.prepare(`
        INSERT INTO conversations.items (
          conversation_id, item_hash, seq, type, role, tool_name, content, error_message
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
      `);
      for (const it of seed.items) {
        insertItem.run(
          it.conversation_id,
          it.item_hash,
          it.seq,
          it.type,
          it.role,
          it.tool_name,
          it.content,
          it.error_message,
        );
      }
    }
  }

  query(sql: string, maxRows = MAX_SQL_ROWS): SqlQueryResult {
    const trimmed = sql.trim().replace(/;+\s*$/, "");
    if (!trimmed) {
      throw new Error("SQL query must not be empty.");
    }
    const stripped = stripSqlLiteralsAndComments(trimmed);
    if (stripped.includes(";")) {
      throw new Error("Multiple SQL statements are not permitted.");
    }
    if (!/^(SELECT|WITH)\b/i.test(stripped.trim())) {
      throw new Error("Only read-only SELECT / WITH queries are permitted.");
    }
    if (FORBIDDEN_SQL_PATTERN.test(stripped)) {
      throw new Error("Mutating or administrative SQL keywords are not permitted.");
    }

    // Reject O(N^2) / O(T*S) nested full-table scans involving `spans` (87k+ rows) before blocking Node's event loop,
    // while allowing sequential non-nested `UNION ALL` and multi-CTE scans (`O(N) + O(N)`).
    const planRows = this.db.prepare(`EXPLAIN QUERY PLAN ${trimmed}`).all() as Array<{
      id?: number;
      parent?: number;
      detail?: string;
    }>;
    const sqlClauseKeywords = new Set([
      "where",
      "join",
      "inner",
      "left",
      "right",
      "full",
      "outer",
      "cross",
      "natural",
      "on",
      "using",
      "group",
      "order",
      "limit",
      "offset",
      "having",
      "union",
      "except",
      "intersect",
      "window",
      "set",
      "values",
    ]);
    const spanAliases = new Set<string>(["spans"]);
    const aliasRe = /\b(?:telemetry\.)?spans\b(?:\s+(?:as\s+)?([a-z_][a-z0-9_]*))?/gi;
    let aliasMatch: RegExpExecArray | null;
    while ((aliasMatch = aliasRe.exec(stripped)) !== null) {
      const candidate = aliasMatch[1]?.toLowerCase();
      if (candidate && !sqlClauseKeywords.has(candidate)) {
        spanAliases.add(candidate);
      }
    }

    const isSpanFullScan = (detail: string): boolean => {
      const m = /\bSCAN\s+(?:TABLE\s+)?([a-z_][a-z0-9_]*)(?:\s+AS\s+([a-z_][a-z0-9_]*))?/i.exec(detail);
      if (!m) return false;
      const tbl = m[1]?.toLowerCase() ?? "";
      const alias = m[2]?.toLowerCase() ?? "";
      return spanAliases.has(tbl) || (alias !== "" && spanAliases.has(alias));
    };

    const nodeById = new Map<number, { parent: number; detail: string }>();
    for (const r of planRows) {
      if (typeof r.id === "number") {
        nodeById.set(r.id, { parent: Number(r.parent ?? 0), detail: String(r.detail ?? "") });
      }
    }
    const hasCorrelatedAncestor = (parentId: number): boolean => {
      let cur = parentId;
      const seen = new Set<number>();
      while (cur !== 0 && !seen.has(cur)) {
        seen.add(cur);
        const node = nodeById.get(cur);
        if (!node) break;
        if (/\bCORRELATED\b/i.test(node.detail)) return true;
        cur = node.parent;
      }
      return false;
    };

    const scansByParent = new Map<number, string[]>();
    let spanFullScans = 0;
    let hasCorrelatedSpanScan = false;
    for (const r of planRows) {
      const d = String(r.detail ?? "");
      if (/\bSCAN\b/i.test(d)) {
        const p = Number(r.parent ?? 0);
        const list = scansByParent.get(p) ?? [];
        list.push(d);
        scansByParent.set(p, list);
        if (isSpanFullScan(d)) {
          spanFullScans += 1;
          if (hasCorrelatedAncestor(p)) {
            hasCorrelatedSpanScan = true;
          }
        }
      }
    }
    const hasNestedSpanScan =
      spanFullScans >= 6 ||
      hasCorrelatedSpanScan ||
      Array.from(scansByParent.values()).some(
        (scans) => scans.length >= 2 && scans.some((d) => isSpanFullScan(d)),
      );
    if (hasNestedSpanScan) {
      throw new Error(
        "Query plan rejected: nested full-table scan over telemetry.spans (O(N*M)). Join on indexed trace_id/span_id, pre-filter in a small CTE, or use search_spans.",
      );
    }
    // Reject multi-wildcard LIKE patterns (`%a%b%c%`) on full scans of `spans` (SQLite patternCompare backtracking).
    if (spanFullScans >= 1 && /\bLIKE\s+'[^']*%[^']*%[^']*%[^']*'/i.test(trimmed)) {
      throw new Error(
        "Query rejected: multi-wildcard LIKE pattern over full telemetry.spans scan can stall SQLite. Use separate `AND col LIKE '%term%'` predicates or search_spans.",
      );
    }

    const stmt = this.db.prepare(trimmed);
    const allRows = stmt.all() as Record<string, unknown>[];
    const limit = Math.min(Math.max(1, maxRows), MAX_SQL_ROWS);
    const rowTruncated = allRows.length > limit;
    const candidateRows = allRows.slice(0, limit);

    const clampRow = (row: Record<string, unknown>, cellLimit: number): Record<string, unknown> => {
      const clean: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(row)) {
        if (typeof v === "string" && v.length > cellLimit) {
          clean[k] = `${v.slice(0, cellLimit)}...[truncated ${v.length - cellLimit} chars]`;
        } else {
          clean[k] = v;
        }
      }
      return clean;
    };

    const kept: Record<string, unknown>[] = [];
    let totalChars = 2; // "[]"
    let truncatedBySize = false;

    for (const rawRow of candidateRows) {
      let clean = clampRow(rawRow, MAX_CELL_CHARS);
      let rowSize = JSON.stringify(clean).length + 1;

      if (kept.length === 0 && totalChars + rowSize > MAX_SQL_RESULT_CHARS) {
        // Always return at least 1 row, re-clamping cells tightly if a single row exceeds the payload budget.
        const cols = Math.max(1, Object.keys(rawRow).length);
        const tightCellLimit = Math.max(200, Math.floor((MAX_SQL_RESULT_CHARS - 512) / cols));
        clean = clampRow(rawRow, tightCellLimit);
        rowSize = JSON.stringify(clean).length + 1;
        kept.push(clean);
        totalChars += rowSize;
        if (candidateRows.length > 1) {
          truncatedBySize = true;
        }
        break;
      }

      if (totalChars + rowSize > MAX_SQL_RESULT_CHARS) {
        truncatedBySize = true;
        break;
      }

      kept.push(clean);
      totalChars += rowSize;
    }

    const columns =
      kept.length > 0
        ? Object.keys(kept[0]!)
        : candidateRows.length > 0
          ? Object.keys(candidateRows[0]!)
          : [];
    const truncated = rowTruncated || truncatedBySize;
    const result: SqlQueryResult = {
      columns,
      rows: kept,
      row_count: kept.length,
      total_matching_rows: allRows.length,
      truncated,
    };
    if (truncatedBySize) {
      result.truncated_by_size = true;
      result.truncation_note = `Result capped at ~${MAX_SQL_RESULT_CHARS} chars (returned ${kept.length} of ${allRows.length} matching rows). Use GROUP BY / COUNT / SUBSTR(col, 1, 200) / narrower WHERE / LIMIT, or inspect specific traces with get_trace/get_span.`;
    }
    return result;
  }

  getTraceWithDetails(
    traceId: string,
    opts?: {
      compact?: boolean;
      offset?: number;
      maxSpans?: number;
      onlyErrors?: boolean;
      spanKind?: string;
    },
  ): {
    trace: Record<string, unknown> | null;
    total_spans: number;
    spans_returned: number;
    spans_truncated_by_size?: boolean;
    spans: Record<string, unknown>[];
    scores: ScoreRow[];
  } {
    const trace = (this.db
      .prepare("SELECT * FROM telemetry.traces WHERE trace_id = ?")
      .get(traceId) ?? null) as TraceRow | null;
    if (!trace) return { trace: null, total_spans: 0, spans_returned: 0, spans: [], scores: [] };

    const allSpans = this.db
      .prepare("SELECT * FROM telemetry.spans WHERE trace_id = ? ORDER BY started_at ASC, span_id ASC")
      .all(traceId) as unknown as SpanRow[];
    const scores = this.db
      .prepare("SELECT * FROM telemetry.scores WHERE trace_id = ? ORDER BY evaluated_at ASC")
      .all(traceId) as unknown as ScoreRow[];

    // Default to compact mode automatically for long-horizon traces (> 25 spans)
    const compact = opts?.compact ?? allSpans.length > 25;
    let filtered = allSpans;
    if (opts?.onlyErrors) {
      filtered = filtered.filter((s) => s.status === "error" || s.tool_status === "failed");
    }
    if (opts?.spanKind) {
      filtered = filtered.filter((s) => s.span_kind === opts.spanKind);
    }

    const offset = Math.max(0, opts?.offset ?? 0);
    const maxSpans = Math.min(Math.max(1, opts?.maxSpans ?? (compact ? 45 : 100)), 150);
    const sliced = filtered.slice(offset, offset + maxSpans);

    const clampField = (val: string, limit: number) =>
      val.length > limit ? `${val.slice(0, limit)}...[+${val.length - limit} chars; call get_span]` : val;

    const rawFormattedSpans = compact
      ? sliced.map((s) => ({
          span_id: s.span_id,
          span_name: s.span_name,
          span_kind: s.span_kind,
          status: s.status,
          duration_ms: s.duration_ms,
          tool_status: s.tool_status,
          tool_error_code: s.tool_error_code,
          error_message: s.error_message,
          model: s.model,
          cost_usd: s.cost_usd,
          input: clampField(s.input, 450),
          output: clampField(s.output, 650),
        }))
      : sliced.map((s) => ({
          ...s,
          input: clampField(s.input, 3_000),
          output: clampField(s.output, 4_000),
        }));

    const formattedSpans: Record<string, unknown>[] = [];
    let spanChars = 0;
    let spansTruncatedBySize = false;
    for (const sp of rawFormattedSpans) {
      const sz = JSON.stringify(sp).length + 1;
      if (formattedSpans.length > 0 && spanChars + sz > MAX_TRACE_DETAIL_CHARS) {
        spansTruncatedBySize = true;
        break;
      }
      formattedSpans.push(sp);
      spanChars += sz;
    }

    const formattedTrace: Record<string, unknown> = {
      ...trace,
      input: clampField(trace.input, compact ? 1_200 : 3_000),
      output: clampField(trace.output, compact ? 2_000 : 4_000),
    };

    return {
      trace: formattedTrace,
      total_spans: filtered.length,
      spans_returned: formattedSpans.length,
      ...(spansTruncatedBySize ? { spans_truncated_by_size: true } : {}),
      spans: formattedSpans,
      scores,
    };
  }

  getSpan(traceId: string, spanId: string): SpanRow | null {
    const row = (this.db
      .prepare("SELECT * FROM telemetry.spans WHERE trace_id = ? AND span_id = ?")
      .get(traceId, spanId) ?? null) as SpanRow | null;
    if (!row) return null;
    const clampSpanText = (val: string) =>
      val.length > MAX_SPAN_FIELD_CHARS
        ? `${val.slice(0, MAX_SPAN_FIELD_CHARS)}...[truncated ${val.length - MAX_SPAN_FIELD_CHARS} chars]`
        : val;
    return {
      ...row,
      input: clampSpanText(row.input),
      output: clampSpanText(row.output),
    };
  }

  private clampSearchRows(rows: Record<string, unknown>[]): Record<string, unknown>[] {
    const out: Record<string, unknown>[] = [];
    let chars = 2;
    for (const row of rows) {
      const sz = JSON.stringify(row).length + 1;
      if (out.length > 0 && chars + sz > MAX_SEARCH_SPANS_CHARS) {
        break;
      }
      out.push(row);
      chars += sz;
    }
    return out;
  }

  searchSpans(params: {
    query: string;
    spanKind?: string;
    toolStatus?: string;
    limit?: number;
  }): Record<string, unknown>[] {
    const limit = Math.min(Math.max(1, params.limit ?? 40), 100);
    const q = params.query.trim();
    if (!q) return [];

    // Use FTS5 when available on the large corpus; fall back gracefully to LIKE if FTS syntax fails or unavailable.
    if (this.hasFts) {
      try {
        const clauses: string[] = ["span_fts MATCH ?"];
        const bind: (string | number)[] = [q];
        if (params.spanKind) {
          clauses.push("span_kind = ?");
          bind.push(params.spanKind);
        }
        if (params.toolStatus) {
          clauses.push("tool_status = ?");
          bind.push(params.toolStatus);
        }
        bind.push(limit);
        const rows = this.db
          .prepare(`
            SELECT
              span_id,
              trace_id,
              span_name,
              span_kind,
              tool_status,
              tool_error_code,
              SUBSTR(input, 1, 350) AS input_preview,
              SUBSTR(output, 1, 450) AS output_preview
            FROM telemetry.span_fts
            WHERE ${clauses.join(" AND ")}
            LIMIT ?
          `)
          .all(...bind) as Record<string, unknown>[];
        if (rows.length > 0) return this.clampSearchRows(rows);
      } catch {
        // Fall through to exact substring LIKE search (handles punctuation like `X-Cache: HIT`, `[object Object]`, `2>&1`, `.env`).
      }
    }

    const likePattern = `%${q}%`;
    const clauses: string[] = ["(input LIKE ? OR output LIKE ? OR COALESCE(error_message,'') LIKE ? OR COALESCE(tool_error_code,'') LIKE ?)"];
    const bind: (string | number)[] = [likePattern, likePattern, likePattern, likePattern];
    if (params.spanKind) {
      clauses.push("span_kind = ?");
      bind.push(params.spanKind);
    }
    if (params.toolStatus) {
      clauses.push("tool_status = ?");
      bind.push(params.toolStatus);
    }
    bind.push(limit);
    const rows = this.db
      .prepare(`
        SELECT
          span_id,
          trace_id,
          span_name,
          span_kind,
          status,
          tool_status,
          tool_error_code,
          SUBSTR(input, 1, 350) AS input_preview,
          SUBSTR(output, 1, 450) AS output_preview
        FROM telemetry.spans
        WHERE ${clauses.join(" AND ")}
        LIMIT ?
      `)
      .all(...bind) as Record<string, unknown>[];
    return this.clampSearchRows(rows);
  }

  traceExists(traceId: string): boolean {
    const row = this.db
      .prepare("SELECT 1 AS ok FROM telemetry.traces WHERE trace_id = ?")
      .get(traceId);
    return row !== undefined;
  }

  getTraceTimestamp(traceId: string): string | null {
    const row = this.db
      .prepare("SELECT started_at FROM telemetry.traces WHERE trace_id = ?")
      .get(traceId) as { started_at: string } | undefined;
    return row?.started_at ?? null;
  }

  spanExists(traceId: string, spanId: string): boolean {
    const row = this.db
      .prepare("SELECT 1 AS ok FROM telemetry.spans WHERE trace_id = ? AND span_id = ?")
      .get(traceId, spanId);
    return row !== undefined;
  }

  conversationExists(conversationId: string): boolean {
    const row = this.db
      .prepare("SELECT 1 AS ok FROM conversations.observations WHERE conversation_id = ? LIMIT 1")
      .get(conversationId);
    return row !== undefined;
  }

  getConversationTimestamp(conversationId: string): string | null {
    const row = this.db
      .prepare("SELECT MIN(started_at) AS started_at FROM conversations.observations WHERE conversation_id = ?")
      .get(conversationId) as { started_at: string | null } | undefined;
    return row?.started_at ?? null;
  }

  listJudges(): Array<JudgeRow & { behaviors: BehaviorRow[] }> {
    const judges = this.db
      .prepare("SELECT * FROM config.judges ORDER BY judge_id ASC")
      .all() as unknown as JudgeRow[];
    const behaviors = this.db
      .prepare("SELECT * FROM config.behaviors ORDER BY behavior_id ASC")
      .all() as unknown as BehaviorRow[];
    return judges.map((j) => ({
      ...j,
      behaviors: behaviors.filter((b) => b.judge_id === j.judge_id),
    }));
  }

  getJudge(judgeId: string): (JudgeRow & { behaviors: BehaviorRow[] }) | null {
    const judge = (this.db
      .prepare("SELECT * FROM config.judges WHERE judge_id = ?")
      .get(judgeId) ?? null) as JudgeRow | null;
    if (!judge) return null;
    const behaviors = this.db
      .prepare("SELECT * FROM config.behaviors WHERE judge_id = ? ORDER BY behavior_id ASC")
      .all(judgeId) as unknown as BehaviorRow[];
    return { ...judge, behaviors };
  }

  getTraceHealthSummary(): Record<string, unknown> {
    const overall = this.db
      .prepare(`
        SELECT
          COUNT(*) AS total_traces,
          SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS error_traces,
          SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok_traces,
          ROUND(AVG(duration_ms), 1) AS avg_duration_ms,
          MAX(duration_ms) AS max_duration_ms
        FROM telemetry.traces
      `)
      .get() as Record<string, unknown>;

    const byWorkflow = this.db
      .prepare(`
        SELECT
          trace_name,
          COUNT(*) AS total,
          SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS errors,
          ROUND(AVG(duration_ms), 1) AS avg_duration_ms
        FROM telemetry.traces
        GROUP BY trace_name
        ORDER BY total DESC
      `)
      .all();

    const byToolErrorCode = this.db
      .prepare(`
        SELECT
          COALESCE(tool_error_code, '(none)') AS tool_error_code,
          COUNT(*) AS span_count,
          COUNT(DISTINCT trace_id) AS trace_count
        FROM telemetry.spans
        WHERE span_kind = 'tool' AND (status = 'error' OR tool_status = 'failed' OR tool_error_code IS NOT NULL)
        GROUP BY tool_error_code
        ORDER BY trace_count DESC
        LIMIT 25
      `)
      .all();

    const scoredRow = this.db
      .prepare("SELECT COUNT(DISTINCT trace_id) AS n FROM telemetry.scores WHERE trace_id IS NOT NULL")
      .get() as { n: number } | undefined;
    const scoredTracesTotal = Number(scoredRow?.n ?? 0);

    const byBehavior = (
      this.db
        .prepare(`
          SELECT
            s.judge_id,
            s.judge_name_at_evaluation AS judge_name,
            s.behavior_id_at_evaluation AS behavior_id,
            s.value_text,
            COALESCE(b.is_failure_label, 0) AS is_failure_label,
            COUNT(*) AS score_count,
            COUNT(DISTINCT s.trace_id) AS trace_count
          FROM telemetry.scores s
          LEFT JOIN config.behaviors b ON b.behavior_id = s.behavior_id_at_evaluation
          GROUP BY s.judge_id, s.judge_name_at_evaluation, s.behavior_id_at_evaluation, s.value_text, b.is_failure_label
          ORDER BY is_failure_label DESC, score_count DESC
        `)
        .all() as Array<Record<string, unknown>>
    ).map((r) => ({
      ...r,
      rate_pct_of_scored:
        scoredTracesTotal > 0
          ? Number(((Number(r.trace_count ?? 0) / scoredTracesTotal) * 100).toFixed(1))
          : 0,
    }));

    const topSpanNames = this.db
      .prepare(`
        SELECT
          span_name,
          span_kind,
          COUNT(*) AS span_count,
          COUNT(DISTINCT trace_id) AS trace_count,
          SUM(CASE WHEN status = 'error' OR tool_status = 'failed' THEN 1 ELSE 0 END) AS error_spans
        FROM telemetry.spans
        GROUP BY span_name, span_kind
        ORDER BY span_count DESC
        LIMIT 20
      `)
      .all();

    // Generically discover top-level keys inside attributes_json without hardcoding any domain/schema keys.
    let discoveredAttributeKeys: Array<{ key: string; distinct_values: number; sample_values: string[] }> = [];
    try {
      const keyRows = this.db
        .prepare(`
          SELECT
            j.key AS attr_key,
            COUNT(DISTINCT CAST(j.value AS TEXT)) AS distinct_values,
            GROUP_CONCAT(DISTINCT CAST(j.value AS TEXT)) AS all_vals
          FROM (SELECT attributes_json FROM telemetry.traces WHERE attributes_json IS NOT NULL AND attributes_json != '{}' LIMIT 400) t,
               json_each(t.attributes_json) j
          WHERE j.type IN ('text', 'integer', 'real', 'true', 'false')
          GROUP BY j.key
          ORDER BY distinct_values ASC, attr_key ASC
          LIMIT 20
        `)
        .all() as Array<{ attr_key: string; distinct_values: number; all_vals: string | null }>;
      discoveredAttributeKeys = keyRows.map((r) => ({
        key: r.attr_key,
        distinct_values: Number(r.distinct_values),
        sample_values: (r.all_vals ?? "")
          .split(",")
          .filter(Boolean)
          .sort()
          .slice(0, 8),
      }));
    } catch {
      discoveredAttributeKeys = [];
    }

    const extra: Record<string, unknown> = {};
    if (this.hasRichTraceCols) {
      extra.by_agent_version = this.db
        .prepare(`
          SELECT
            agent_version,
            COUNT(*) AS total_traces,
            SUM(CASE WHEN error_span_count > 0 THEN 1 ELSE 0 END) AS traces_with_tool_errors,
            ROUND(AVG(total_cost_usd), 4) AS avg_cost_usd,
            ROUND(AVG(span_count), 1) AS avg_spans
          FROM telemetry.traces
          GROUP BY agent_version
          ORDER BY total_traces DESC
          LIMIT 15
        `)
        .all();
      extra.by_model = this.db
        .prepare(`
          SELECT
            COALESCE(model, '(none)') AS model,
            COUNT(*) AS total_traces,
            SUM(CASE WHEN error_span_count > 0 THEN 1 ELSE 0 END) AS traces_with_tool_errors,
            ROUND(AVG(span_count), 1) AS avg_spans,
            ROUND(AVG(total_cost_usd), 4) AS avg_cost_usd
          FROM telemetry.traces
          GROUP BY model
          ORDER BY total_traces DESC
          LIMIT 20
        `)
        .all();
    }

    return {
      overall: {
        ...overall,
        scored_traces: scoredTracesTotal,
      },
      by_workflow: byWorkflow,
      top_span_names: topSpanNames,
      by_tool_error_code: byToolErrorCode,
      by_behavior_label: byBehavior,
      discovered_trace_attribute_keys: discoveredAttributeKeys,
      ...extra,
    };
  }

  /**
   * Lists behavior-tagged traces together with judge label rates, workflow breakdowns,
   * and parsed judge explanations (`reason_json`).
   */
  getBehaviorTraces(params?: {
    judgeName?: string;
    judgeId?: string;
    behaviorId?: string;
    valueText?: string;
    traceName?: string;
    onlyFailures?: boolean;
    limit?: number;
  }): Record<string, unknown> {
    const limit = Math.max(1, Math.min(params?.limit ?? 40, 120));
    const scoredRow = this.db
      .prepare("SELECT COUNT(DISTINCT trace_id) AS n FROM telemetry.scores WHERE trace_id IS NOT NULL")
      .get() as { n: number } | undefined;
    const scoredTracesTotal = Number(scoredRow?.n ?? 0);

    const where: string[] = [];
    const binds: Array<string | number> = [];
    if (params?.judgeName) {
      where.push("s.judge_name_at_evaluation = ?");
      binds.push(params.judgeName);
    }
    if (params?.judgeId) {
      where.push("s.judge_id = ?");
      binds.push(params.judgeId);
    }
    if (params?.behaviorId) {
      where.push("s.behavior_id_at_evaluation = ?");
      binds.push(params.behaviorId);
    }
    if (params?.valueText) {
      where.push("s.value_text = ?");
      binds.push(params.valueText);
    }
    if (params?.traceName) {
      where.push("t.trace_name = ?");
      binds.push(params.traceName);
    }
    if (params?.onlyFailures ?? true) {
      where.push("COALESCE(b.is_failure_label, 0) = 1");
    }
    const whereSql = where.length > 0 ? `WHERE ${where.join(" AND ")}` : "";

    const byBehavior = (
      this.db
        .prepare(`
          SELECT
            s.judge_id,
            s.judge_name_at_evaluation AS judge_name,
            s.behavior_id_at_evaluation AS behavior_id,
            s.value_text,
            COALESCE(b.is_failure_label, 0) AS is_failure_label,
            COUNT(*) AS score_count,
            COUNT(DISTINCT s.trace_id) AS trace_count
          FROM telemetry.scores s
          JOIN telemetry.traces t ON t.trace_id = s.trace_id
          LEFT JOIN config.behaviors b ON b.behavior_id = s.behavior_id_at_evaluation
          ${whereSql}
          GROUP BY s.judge_id, s.judge_name_at_evaluation, s.behavior_id_at_evaluation, s.value_text, b.is_failure_label
          ORDER BY is_failure_label DESC, score_count DESC
        `)
        .all(...binds) as Array<Record<string, unknown>>
    ).map((r) => ({
      ...r,
      rate_pct_of_scored:
        scoredTracesTotal > 0
          ? Number(((Number(r.trace_count ?? 0) / scoredTracesTotal) * 100).toFixed(1))
          : 0,
    }));

    const byWorkflow = this.db
      .prepare(`
        SELECT
          t.trace_name,
          COUNT(DISTINCT s.trace_id) AS flagged_traces,
          COUNT(*) AS flagged_scores,
          GROUP_CONCAT(DISTINCT s.judge_name_at_evaluation || '=' || s.value_text) AS behaviors
        FROM telemetry.scores s
        JOIN telemetry.traces t ON t.trace_id = s.trace_id
        LEFT JOIN config.behaviors b ON b.behavior_id = s.behavior_id_at_evaluation
        ${whereSql}
        GROUP BY t.trace_name
        ORDER BY flagged_traces DESC, t.trace_name ASC
        LIMIT 30
      `)
      .all(...binds);

    const extraCols = this.hasRichTraceCols
      ? ", t.model, t.error_span_count, t.span_count"
      : "";
    const rawRows = this.db
      .prepare(`
        SELECT
          s.trace_id,
          t.trace_name,
          s.span_id,
          s.judge_id,
          s.judge_name_at_evaluation AS judge_name,
          s.behavior_id_at_evaluation AS behavior_id,
          s.value_text,
          COALESCE(b.is_failure_label, 0) AS is_failure_label,
          s.reason_json,
          t.status AS trace_status
          ${extraCols}
        FROM telemetry.scores s
        JOIN telemetry.traces t ON t.trace_id = s.trace_id
        LEFT JOIN config.behaviors b ON b.behavior_id = s.behavior_id_at_evaluation
        ${whereSql}
        ORDER BY is_failure_label DESC, t.trace_name ASC, s.trace_id ASC
        LIMIT ?
      `)
      .all(...binds, limit) as Array<Record<string, unknown>>;

    const traces: Record<string, unknown>[] = [];
    let usedChars = 0;
    let truncated = false;
    for (const r of rawRows) {
      let reason = "";
      if (typeof r.reason_json === "string" && r.reason_json) {
        try {
          const parsed = JSON.parse(r.reason_json) as { reason?: unknown; explanation?: unknown };
          const text = parsed.reason ?? parsed.explanation ?? r.reason_json;
          reason = String(text);
        } catch {
          reason = r.reason_json;
        }
      }
      if (reason.length > 360) reason = `${reason.slice(0, 357)}...`;
      const { reason_json: _omit, ...rest } = r;
      const item = { ...rest, reason };
      const sz = JSON.stringify(item).length;
      if (traces.length > 0 && usedChars + sz > MAX_SQL_RESULT_CHARS) {
        truncated = true;
        break;
      }
      traces.push(item);
      usedChars += sz;
    }

    return {
      scored_traces_total: scoredTracesTotal,
      by_behavior: byBehavior,
      by_workflow: byWorkflow,
      returned_count: traces.length,
      truncated,
      traces,
    };
  }

  /**
   * Reads a paginated batch of compact, side-by-side trace digests (user request,
   * ordered tool calls with compact I/O & errors, final assistant output, and any
   * online behavior labels/reasons) so agents can systematically inspect many traces
   * per workflow without blowing up context.
   */
  readTraceBatch(params?: {
    traceIds?: string[];
    traceName?: string;
    attrKey?: string;
    attrValue?: string;
    model?: string;
    onlyWithToolErrors?: boolean;
    onlyWithBehaviorFailures?: boolean;
    offset?: number;
    limit?: number;
  }): Record<string, unknown> {
    const limit = Math.max(1, Math.min(params?.limit ?? 6, 10));
    const offset = Math.max(0, params?.offset ?? 0);

    const where: string[] = [];
    const binds: Array<string | number> = [];

    if (params?.traceIds && params.traceIds.length > 0) {
      const ids = Array.from(new Set(params.traceIds.map((x) => x.trim()).filter(Boolean))).slice(0, 10);
      where.push(`t.trace_id IN (${ids.map(() => "?").join(", ")})`);
      binds.push(...ids);
    }
    if (params?.traceName) {
      where.push("t.trace_name = ?");
      binds.push(params.traceName);
    }
    if (params?.attrKey && params?.attrValue !== undefined) {
      const safeKey = params.attrKey.replaceAll('"', "");
      where.push(`CAST(json_extract(t.attributes_json, '$."${safeKey}"') AS TEXT) = ?`);
      binds.push(params.attrValue);
    }
    if (params?.model && this.hasRichTraceCols) {
      where.push("t.model = ?");
      binds.push(params.model);
    }
    if (params?.onlyWithToolErrors) {
      if (this.hasRichTraceCols) {
        where.push("(t.status = 'error' OR t.error_span_count > 0)");
      } else {
        where.push(
          "(t.status = 'error' OR EXISTS (SELECT 1 FROM telemetry.spans s WHERE s.trace_id = t.trace_id AND (s.status = 'error' OR s.tool_status = 'failed')))",
        );
      }
    }
    if (params?.onlyWithBehaviorFailures) {
      where.push(
        "EXISTS (SELECT 1 FROM telemetry.scores sc JOIN config.behaviors b ON b.behavior_id = sc.behavior_id_at_evaluation WHERE sc.trace_id = t.trace_id AND b.is_failure_label = 1)",
      );
    }

    const whereSql = where.length > 0 ? `WHERE ${where.join(" AND ")}` : "";
    const countRow = this.db
      .prepare(`SELECT COUNT(*) AS n FROM telemetry.traces t ${whereSql}`)
      .get(...binds) as { n: number } | undefined;
    const totalMatching = Number(countRow?.n ?? 0);

    const extraCols = this.hasRichTraceCols
      ? ", t.model, t.total_cost_usd, t.span_count, t.error_span_count"
      : "";
    const orderSql = this.hasRichTraceCols
      ? "ORDER BY t.error_span_count DESC, t.span_count DESC, t.started_at DESC, t.trace_id ASC"
      : "ORDER BY (CASE WHEN t.status = 'error' THEN 1 ELSE 0 END) DESC, t.started_at DESC, t.trace_id ASC";

    const traceRows = this.db
      .prepare(`
        SELECT t.trace_id, t.trace_name, t.status, t.agent_version, t.duration_ms,
               t.error_message, t.input, t.output
               ${extraCols}
        FROM telemetry.traces t
        ${whereSql}
        ${orderSql}
        LIMIT ? OFFSET ?
      `)
      .all(...binds, limit, offset) as Array<Record<string, unknown>>;

    const clampStr = (raw: unknown, max: number): string => {
      if (typeof raw !== "string" || !raw) return "";
      const s = raw.replace(/\s+/g, " ").trim();
      return s.length <= max ? s : `${s.slice(0, max - 3)}...`;
    };

    const spanStmt = this.db.prepare(`
      SELECT span_id, span_name, span_kind, status, tool_status, tool_error_code,
             error_message, input, output
      FROM telemetry.spans
      WHERE trace_id = ? AND span_kind = 'tool'
      ORDER BY started_at ASC, rowid ASC
    `);
    const scoreStmt = this.db.prepare(`
      SELECT s.judge_name_at_evaluation AS judge, s.value_text AS value,
             COALESCE(b.is_failure_label, 0) AS is_failure, s.reason_json
      FROM telemetry.scores s
      LEFT JOIN config.behaviors b ON b.behavior_id = s.behavior_id_at_evaluation
      WHERE s.trace_id = ?
      ORDER BY is_failure DESC, s.judge_name_at_evaluation ASC
    `);

    const digests: Record<string, unknown>[] = [];
    let usedChars = 0;
    let truncated = false;

    for (const t of traceRows) {
      const tid = String(t.trace_id);
      const rawTools = spanStmt.all(tid) as Array<Record<string, unknown>>;

      // Keep compact triage view (up to 8 key calls): head (2), up to 3 distinct error tool spans,
      // tail (3) where final mutations/emails/submissions happen, plus middle fill up to 8.
      const keepIdx = new Set<number>();
      for (let i = 0; i < Math.min(2, rawTools.length); i++) keepIdx.add(i);
      for (let i = Math.max(0, rawTools.length - 3); i < rawTools.length; i++) keepIdx.add(i);

      const seenErrKeys = new Set<string>();
      let keptErrs = 0;
      for (let i = 0; i < rawTools.length && keptErrs < 3; i++) {
        const sp = rawTools[i]!;
        if (sp.status === "error" || sp.tool_status === "failed" || sp.error_message || sp.tool_error_code) {
          const errKey = `${String(sp.span_name)}|${clampStr(sp.tool_error_code ?? sp.error_message ?? "", 60)}`;
          if (!seenErrKeys.has(errKey)) {
            seenErrKeys.add(errKey);
            keepIdx.add(i);
            keptErrs++;
          }
        }
      }

      if (rawTools.length > keepIdx.size && keepIdx.size < 8) {
        const middleStart = 2;
        const middleEnd = rawTools.length - 3;
        if (middleEnd > middleStart) {
          const need = Math.min(8 - keepIdx.size, middleEnd - middleStart);
          const stride = (middleEnd - middleStart) / need;
          for (let k = 0; k < need; k++) {
            keepIdx.add(middleStart + Math.floor(k * stride));
          }
        }
      }

      const selectedIdx = Array.from(keepIdx).sort((a, b) => a - b).slice(0, 8);
      const toolCounts: Record<string, number> = {};
      for (const sp of rawTools) {
        const name = String(sp.span_name ?? "tool");
        toolCounts[name] = (toolCounts[name] ?? 0) + 1;
      }

      const toolCalls = selectedIdx.map((idx) => {
        const sp = rawTools[idx]!;
        const outStr = clampStr(sp.output, 120);
        const errStr = clampStr(sp.error_message, 110);
        const entry: Record<string, unknown> = {
          step: idx + 1,
          span_id: sp.span_id,
          tool: sp.span_name,
          status: sp.tool_status ?? sp.status,
          in: clampStr(sp.input, 110),
          out: outStr,
        };
        if (sp.tool_error_code) entry.error_code = sp.tool_error_code;
        if (errStr && !outStr.includes(errStr.slice(0, 35))) entry.error = errStr;
        return entry;
      });

      const rawScores = scoreStmt.all(tid) as Array<Record<string, unknown>>;
      const behaviors = rawScores.map((sc) => {
        let reason = "";
        if (typeof sc.reason_json === "string" && sc.reason_json) {
          try {
            const p = JSON.parse(sc.reason_json) as { reason?: unknown; explanation?: unknown };
            reason = clampStr(p.reason ?? p.explanation ?? sc.reason_json, 240);
          } catch {
            reason = clampStr(sc.reason_json, 240);
          }
        }
        return {
          judge: sc.judge,
          value: sc.value,
          failure: Number(sc.is_failure) === 1,
          ...(reason ? { reason } : {}),
        };
      });

      const omittedCount = Math.max(0, rawTools.length - toolCalls.length);
      const digest: Record<string, unknown> = {
        trace_id: tid,
        trace_name: t.trace_name,
        status: t.status,
        agent_version: t.agent_version,
        duration_ms: t.duration_ms,
        ...(this.hasRichTraceCols
          ? {
              model: t.model,
              span_count: t.span_count,
              error_span_count: t.error_span_count,
              cost_usd: t.total_cost_usd,
            }
          : {}),
        ...(t.error_message ? { error_message: clampStr(t.error_message, 140) } : {}),
        user_request: clampStr(t.input, 320),
        tool_calls_total: rawTools.length,
        ...(omittedCount > 0 ? { omitted_tool_calls: omittedCount } : {}),
        tool_counts: toolCounts,
        tool_calls: toolCalls,
        final_output: clampStr(t.output, 420),
        ...(behaviors.length > 0 ? { behaviors } : {}),
      };

      const sz = JSON.stringify(digest).length;
      if (digests.length > 0 && usedChars + sz > MAX_TRACE_BATCH_CHARS) {
        truncated = true;
        break;
      }
      digests.push(digest);
      usedChars += sz;
    }

    return {
      total_matching: totalMatching,
      offset,
      returned_count: digests.length,
      has_more: offset + digests.length < totalMatching,
      truncated_by_size: truncated,
      _digest_warning:
        "Compact triage digest only (middle tool calls omitted and I/O truncated). NEVER rule out a behavior-flagged or suspicious trace from a digest alone — verify raw span I/O via get_trace, get_span, or search_spans.",
      traces: digests,
    };
  }

  /**
   * Generates a compact, strictly static Project Context Memory (`memory/project_context.md`)
   * describing durable business context, trace/span structure, attribute keys, and configured
   * judge/behavior definitions — with ZERO hardcoded run-window counts, error rates, or statistics
   * (agents retrieve all live metrics dynamically via tools and SQL).
   *
   * NOTE: Ideally this file is deterministically generated and maintained as a static project
   * artifact during onboarding / schema sync (every list below is sorted deterministically so
   * identical project schemas always produce byte-identical output).
   */
  buildProjectContextMemory(): string {
    const spanKinds = (
      this.db
        .prepare("SELECT DISTINCT span_kind FROM telemetry.spans ORDER BY span_kind ASC")
        .all() as Array<{ span_kind: string }>
    ).map((r) => r.span_kind);

    const toolNames = (
      this.db
        .prepare(
          "SELECT DISTINCT span_name FROM telemetry.spans WHERE span_kind = 'tool' ORDER BY span_name ASC LIMIT 25",
        )
        .all() as Array<{ span_name: string }>
    ).map((r) => r.span_name);

    const summary = this.getTraceHealthSummary();
    const attrKeys = (summary.discovered_trace_attribute_keys as Array<{
      key: string;
      distinct_values: number;
      sample_values: string[];
    }>) ?? [];

    const workflowCountRow = this.db
      .prepare("SELECT COUNT(DISTINCT trace_name) AS n FROM telemetry.traces")
      .get() as { n: number } | undefined;
    const workflowCount = Number(workflowCountRow?.n ?? 0);

    const lines: string[] = [
      "# Project Context & Trace Structure",
      "",
      "## Business Context (What This Agent Does)",
    ];

    let grouped = false;
    if (workflowCount > 15) {
      const groupKey = attrKeys.find(
        (a) =>
          a.distinct_values >= 3 &&
          a.distinct_values <= 15 &&
          /domain|category|area|vertical|service|app\.group/i.test(a.key),
      );
      if (groupKey) {
        try {
          const safeKey = groupKey.key.replaceAll('"', "");
          const groups = this.db
            .prepare(`
              SELECT
                COALESCE(json_extract(attributes_json, '$."${safeKey}"'), '(other)') AS grp,
                GROUP_CONCAT(DISTINCT trace_name) AS wf_names
              FROM telemetry.traces
              GROUP BY grp
              ORDER BY grp ASC
              LIMIT 15
            `)
            .all() as Array<{ grp: string; wf_names: string | null }>;
          if (groups.length >= 2) {
            grouped = true;
            lines.push(`Product workflow areas (tagged on traces via \`${groupKey.key}\`):`);
            for (const g of groups) {
              const examples = String(g.wf_names ?? "")
                .split(",")
                .filter(Boolean)
                .sort()
                .slice(0, 4)
                .join(", ");
              lines.push(`- **${g.grp}** (e.g. ${examples})`);
            }
          }
        } catch {
          grouped = false;
        }
      }
    }

    if (!grouped) {
      const wfs = (
        this.db
          .prepare("SELECT DISTINCT trace_name FROM telemetry.traces ORDER BY trace_name ASC LIMIT 20")
          .all() as Array<{ trace_name: string }>
      ).map((r) => r.trace_name);
      lines.push(`Configured workflows (\`trace_name\`): ${wfs.map((w) => `\`${w}\``).join(", ")}.`);
    }

    lines.push("", "## Trace & Span Structure");
    lines.push(
      `- **Span Hierarchy:** Each trace in \`telemetry.traces\` has a root \`agent\` span and nested child spans in \`telemetry.spans\` (\`parent_span_id\`). Observed \`span_kind\` values: ${spanKinds.map((k) => `\`${k}\``).join(", ")}.`,
    );
    if (toolNames.length > 0) {
      lines.push(`- **Tool Spans:** ${toolNames.map((t) => `\`${t}\``).join(", ")}`);
    }
    if (attrKeys.length > 0) {
      const formattedAttrs = attrKeys.map((a) =>
        a.distinct_values <= 6
          ? `\`${a.key}\` (e.g. ${a.sample_values.slice(0, 4).join(", ")})`
          : `\`${a.key}\``,
      );
      lines.push(`- **Trace \`attributes_json\` Keys:** ${formattedAttrs.join("; ")}`);
    }
    lines.push(
      "- **Schema & Joins:** `telemetry.traces` (`trace_id`, `trace_name`, `input`, `output`, `status`, `agent_version`, `attributes_json`) <-> `telemetry.spans` (`trace_id`, `span_id`, `parent_span_id`, `span_kind`, `span_name`, `input`, `output`, `tool_status`, `tool_error_code`, `error_message`) <-> `telemetry.scores` (`trace_id`, `span_id`, `judge_id`, `behavior_id_at_evaluation`, `value_text`, `reason_json`) <-> `config.behaviors` (`behavior_id`, `is_failure_label`).",
    );

    const judges = this.listJudges();
    lines.push("", "## Configured Online Judges & Behaviors");
    if (judges.length === 0) {
      lines.push("- No online judges or behavior labels are configured.");
    } else {
      lines.push(
        "Use `get_behavior_traces` or `sql_query` on `telemetry.scores` to inspect live failure rates, tagged traces, and judge explanations (`reason`).",
      );
      for (const j of judges) {
        const labels = j.behaviors
          .map((b) => `${b.value_text}${b.is_failure_label ? " [failure]" : ""}`)
          .join(", ");
        lines.push(`- **${j.judge_name}** (\`${j.judge_id}\`): ${j.description || j.score_type}${labels ? ` — labels: ${labels}` : ""}`);
      }
    }

    return lines.join("\n");
  }

  listTraceHealthFailures(limit = 30): Record<string, unknown>[] {
    if (this.hasRichTraceCols) {
      return this.db
        .prepare(`
          SELECT
            t.trace_id,
            t.trace_name,
            t.started_at,
            t.agent_version,
            t.model,
            t.error_span_count,
            t.error_message,
            t.total_cost_usd,
            t.span_count,
            t.customer_id,
            (
              SELECT COUNT(*)
              FROM telemetry.scores s
              JOIN config.behaviors b ON b.behavior_id = s.behavior_id_at_evaluation
              WHERE s.trace_id = t.trace_id AND b.is_failure_label = 1
            ) AS failure_behavior_count,
            (
              SELECT GROUP_CONCAT(s.judge_name_at_evaluation || '=' || s.value_text, ', ')
              FROM telemetry.scores s
              JOIN config.behaviors b ON b.behavior_id = s.behavior_id_at_evaluation
              WHERE s.trace_id = t.trace_id AND b.is_failure_label = 1
            ) AS failure_behaviors
          FROM telemetry.traces t
          WHERE t.status = 'error'
             OR EXISTS (
               SELECT 1 FROM telemetry.scores s
               JOIN config.behaviors b ON b.behavior_id = s.behavior_id_at_evaluation
               WHERE s.trace_id = t.trace_id AND b.is_failure_label = 1
             )
          ORDER BY failure_behavior_count DESC, (CASE WHEN t.status = 'error' THEN 1 ELSE 0 END) DESC, t.error_span_count DESC, t.started_at DESC
          LIMIT ?
        `)
        .all(limit) as Record<string, unknown>[];
    }

    return this.db
      .prepare(`
        SELECT
          t.trace_id,
          t.trace_name,
          t.started_at,
          t.status,
          t.error_message,
          t.duration_ms,
          t.customer_id
        FROM telemetry.traces t
        WHERE t.status = 'error'
           OR EXISTS (
             SELECT 1 FROM telemetry.scores s
             JOIN config.behaviors b ON b.behavior_id = s.behavior_id_at_evaluation
             WHERE s.trace_id = t.trace_id AND b.is_failure_label = 1
           )
        ORDER BY t.started_at DESC
        LIMIT ?
      `)
      .all(limit) as Record<string, unknown>[];
  }

  describeSchema(): string {
    const richCols = this.hasRichTraceCols
      ? "trace_id, root_span_id, session_id, started_at, ended_at, duration_ms, trace_name, status, error_message, input, output, customer_id, customer_user_id, service_name, agent_version, environment_name, model, provider, total_cost_usd, span_count, error_span_count, attributes_json"
      : "trace_id, root_span_id, session_id, started_at, ended_at, duration_ms, trace_name, status, error_message, input, output, customer_id, service_name, agent_version, environment_name, attributes_json";

    return [
      "Available SQLite schemas and tables (use schema-qualified names):",
      `- telemetry.traces(${richCols})`,
      "- telemetry.spans(span_id, trace_id, parent_span_id, session_id, started_at, ended_at, duration_ms, span_name, span_kind, service_name, status, error_message, input, output, model, llm_provider, cost_usd, tool_status, tool_error_code, attributes_json)",
      "- telemetry.scores(score_id, source, evaluated_at, evaluation_scope, trace_id, span_id, judge_id, judge_name_at_evaluation, score_type, boolean_value, categorical_value, numeric_value, value_text, behavior_id_at_evaluation, reason_json, customer_id, environment_name)",
      "- config.judges(judge_id, judge_name, description, evaluation_scope, score_type, categories_json, enabled)",
      "- config.behaviors(behavior_id, judge_id, judge_name, value_text, description, is_failure_label)",
      "- conversations.observations(observation_id, conversation_id, trace_id, span_id, customer_id, started_at, duration_ms, model, finish_reason, error_message, environment_name)",
      "Note: SQLite dialect. Use `get_trace_health_summary` or `json_each(attributes_json)` to discover custom trace/span attribute keys. Quote dotted JSON keys inside json_extract, e.g. `json_extract(attributes_json, '$.\"<key>\"')`.",
    ].join("\n");
  }

  close(): void {
    this.db.close();
  }
}

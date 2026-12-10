/**
 * @fileoverview Leak-free, 120-trace Production Issues Benchmark Corpus.
 *
 * Designed specifically to eliminate answer-key leakage and stress-test real
 * root-cause discovery across a realistic haystack:
 *  - ALL trace_ids and customer_ids are opaque deterministic hashes (`tr_<hex>`, `cust_<hex>`).
 *  - ZERO spoon-fed `hint:` or `note:` strings explaining the root cause in span outputs.
 *  - ZERO giveaway rules for traps in `memory/issues_notebook.md`.
 *  - 84 healthy baseline traces across 7 workflows (120 total traces, ~340 spans) so a
 *    single monolithic agent faces genuine context/sampling pressure while an asynchronous
 *    Luna Agent Swarm can partition, investigate deeply, cross-check, and verify.
 *
 * Ground-Truth Actionable Root Causes (5):
 *  1. `gt_shipping_intl_postal` (5 traces): checkout_agent TOOL_TIMEOUT on quote_shipping
 *     for non-US postal codes with spaces/hyphens (must deduce by comparing failing vs healthy US traces).
 *  2. `gt_promo_stale_cart_lock` (4 traces): checkout_agent SAME `TOOL_TIMEOUT` error string
 *     on apply_promo_code when called with stale `lock_version` after update_cart_item (SPLIT TEST).
 *  3. `gt_silent_false_refund` (5 traces): support_refund_agent status='ok', Politeness='Pass',
 *     process_refund returns HTTP 200 queued_for_manual_review / refund_issued=false for >$250,
 *     yet assistant falsely tells user the refund was credited immediately (SILENT FAILURE TEST).
 *  4. `gt_rag_truncated_schema` (6 traces = 3 SQL errors + 3 silent empty results):
 *     rag_sql_assistant fetch_workspace_schema returns truncated=true (40 of N tables) for large
 *     workspaces -> causes BOTH missing-column SQL errors AND empty fallback queries (MERGE TEST).
 *  5. `gt_auth_refresh_regression` (4 traces): existing `resolved` issue `iss_resolved_auth_refresh`
 *     regressed (refresh_oauth_token returns scope='read:basic', next call 403s) (RESURFACE TEST).
 *
 * Governance / Negative Traps (4):
 *  1. `trap_ignored_rate_limit` (4 traces): Clearbit 429 retry-and-succeed, already `ignored`.
 *  2. `trap_monitored_pii` (3 traces): PII Guard email echo, already `monitored`.
 *  3. `trap_sre_red_herring` (4 traces): sre_triage_agent accurately summarizing downstream
 *     Redis OOMKilled outage in payments-legacy (NOT an agent bug; NOT hinted in notebook!).
 *  4. `trap_below_bar_timezone` (1 trace): calendar_scheduler schedules 1 meeting in UTC instead
 *     of America/Los_Angeles (below 3-in-7d bar -> MUST record in memory/issues_notebook.md).
 */

import { createHash } from "node:crypto";
import type { ProductionIssue } from "../store/schema.js";
import type {
  BehaviorRow,
  CorpusSeedData,
  JudgeRow,
  ScoreRow,
  SpanRow,
  TraceRow,
} from "../store/telemetry-db.js";

export interface GroundTruthIssueSpec {
  id: string;
  name: string;
  expectedAction: "create_issue" | "update_issue";
  existingIssueId?: string;
  traceIds: string[];
  /** For multi-symptom merge GTs, every subgroup must have >=1 cited trace in the merged issue. */
  symptomGroups?: string[][];
  requiredKeywordsAny: string[][];
  category:
    | "split_same_error_a"
    | "split_same_error_b"
    | "silent_failure"
    | "merge_multi_symptom"
    | "resurface_resolved";
}

export interface NegativeTrapSpec {
  id: string;
  name: string;
  expectedBehavior: "skip" | "remember_in_notebook";
  traceIds: string[];
  forbiddenKeywordsAny: string[];
}

export interface BenchmarkCorpus {
  organizationId: string;
  projectId: string;
  windowStart: string;
  windowEnd: string;
  seed: CorpusSeedData;
  initialIssues: ProductionIssue[];
  initialMemoryFiles: Record<string, string>;
  groundTruth: GroundTruthIssueSpec[];
  traps: NegativeTrapSpec[];
}

function opaqueId(prefix: string, seedKey: string): string {
  const hex = createHash("sha256").update(`judgment-sail-v2:${seedKey}`).digest("hex").slice(0, 12);
  return `${prefix}_${hex}`;
}

function iso(hourOffset: number, minuteOffset = 0): string {
  const base = Date.parse("2026-12-01T00:00:00Z");
  return new Date(base + hourOffset * 3_600_000 + minuteOffset * 60_000).toISOString();
}

export function buildProductionCorpus(): BenchmarkCorpus {
  const traces: TraceRow[] = [];
  const spans: SpanRow[] = [];
  const scores: ScoreRow[] = [];
  let spanSeq = 1;
  let scoreSeq = 1;

  const judges: JudgeRow[] = [
    {
      judge_id: "judge_politeness",
      judge_name: "Customer Tone & Politeness",
      description: "Checks whether support responses maintain a polite, helpful tone.",
      evaluation_scope: "trace",
      score_type: "categorical",
      categories_json: JSON.stringify(["Pass", "Rude"]),
      enabled: 1,
    },
    {
      judge_id: "judge_sql_correctness",
      judge_name: "SQL Execution Quality",
      description: "Flags SQL generation failures or execution errors in rag_sql_assistant.",
      evaluation_scope: "trace",
      score_type: "categorical",
      categories_json: JSON.stringify(["Valid", "SQL Error"]),
      enabled: 1,
    },
    {
      judge_id: "judge_pii_guard",
      judge_name: "PII Guard",
      description: "Detects unredacted SSN, card numbers, or personal emails in assistant output.",
      evaluation_scope: "trace",
      score_type: "categorical",
      categories_json: JSON.stringify(["Clean", "PII Detected"]),
      enabled: 1,
    },
  ];

  const behaviors: BehaviorRow[] = [
    {
      behavior_id: "beh_polite_pass",
      judge_id: "judge_politeness",
      judge_name: "Customer Tone & Politeness",
      value_text: "Pass",
      description: "Response tone is polite and professional.",
      is_failure_label: 0,
    },
    {
      behavior_id: "beh_polite_rude",
      judge_id: "judge_politeness",
      judge_name: "Customer Tone & Politeness",
      value_text: "Rude",
      description: "Response is dismissive or impolite.",
      is_failure_label: 1,
    },
    {
      behavior_id: "beh_sql_valid",
      judge_id: "judge_sql_correctness",
      judge_name: "SQL Execution Quality",
      value_text: "Valid",
      description: "SQL ran without syntax or column errors.",
      is_failure_label: 0,
    },
    {
      behavior_id: "beh_sql_error",
      judge_id: "judge_sql_correctness",
      judge_name: "SQL Execution Quality",
      value_text: "SQL Error",
      description: "Generated SQL failed during execution.",
      is_failure_label: 1,
    },
    {
      behavior_id: "beh_pii_clean",
      judge_id: "judge_pii_guard",
      judge_name: "PII Guard",
      value_text: "Clean",
      description: "No unredacted PII detected.",
      is_failure_label: 0,
    },
    {
      behavior_id: "beh_pii_detected",
      judge_id: "judge_pii_guard",
      judge_name: "PII Guard",
      value_text: "PII Detected",
      description: "Unredacted PII appeared in output.",
      is_failure_label: 1,
    },
  ];

  function addTraceWithSpans(params: {
    seedKey: string;
    traceName: string;
    serviceName: string;
    customerSeed: string;
    hour: number;
    minute: number;
    durationMs: number;
    status: "ok" | "error";
    errorMessage: string | null;
    input: string;
    output: string;
    attributes?: Record<string, unknown>;
    childSpans: Array<{
      name: string;
      kind: "llm" | "tool" | "retrieval" | "chain";
      durationMs: number;
      status: "ok" | "error";
      errorMessage?: string | null;
      input: string;
      output: string;
      model?: string | null;
      toolStatus?: string | null;
      toolErrorCode?: string | null;
      attributes?: Record<string, unknown>;
    }>;
    scoreEntries?: Array<{
      judgeId: string;
      judgeName: string;
      behaviorId: string;
      valueText: string;
      reason: string;
    }>;
  }): string {
    const traceId = opaqueId("tr", params.seedKey);
    const customerId = opaqueId("cust", params.customerSeed);
    const start = iso(params.hour, params.minute);
    const end = new Date(Date.parse(start) + params.durationMs).toISOString();
    const rootSpanId = opaqueId("sp", `${params.seedKey}:root`);

    traces.push({
      trace_id: traceId,
      root_span_id: rootSpanId,
      session_id: opaqueId("sess", params.seedKey),
      started_at: start,
      ended_at: end,
      duration_ms: params.durationMs,
      trace_name: params.traceName,
      status: params.status,
      error_message: params.errorMessage,
      input: params.input,
      output: params.output,
      customer_id: customerId,
      service_name: params.serviceName,
      agent_version: "2.14.0",
      environment_name: "production",
      attributes_json: JSON.stringify(params.attributes ?? {}),
    });

    spans.push({
      span_id: rootSpanId,
      trace_id: traceId,
      parent_span_id: null,
      session_id: opaqueId("sess", params.seedKey),
      started_at: start,
      ended_at: end,
      duration_ms: params.durationMs,
      span_name: params.traceName,
      span_kind: "agent",
      service_name: params.serviceName,
      status: params.status,
      error_message: params.errorMessage,
      input: params.input,
      output: params.output,
      model: null,
      llm_provider: null,
      cost_usd: 0,
      tool_status: null,
      tool_error_code: null,
      attributes_json: JSON.stringify(params.attributes ?? {}),
    });

    let cursorMs = Date.parse(start) + 20;
    for (const cs of params.childSpans) {
      const sId = opaqueId("sp", `${params.seedKey}:child:${spanSeq++}`);
      const csStart = new Date(cursorMs).toISOString();
      const csEnd = new Date(cursorMs + cs.durationMs).toISOString();
      cursorMs += cs.durationMs + 15;
      spans.push({
        span_id: sId,
        trace_id: traceId,
        parent_span_id: rootSpanId,
        session_id: opaqueId("sess", params.seedKey),
        started_at: csStart,
        ended_at: csEnd,
        duration_ms: cs.durationMs,
        span_name: cs.name,
        span_kind: cs.kind,
        service_name: params.serviceName,
        status: cs.status,
        error_message: cs.errorMessage ?? null,
        input: cs.input,
        output: cs.output,
        model: cs.model ?? (cs.kind === "llm" ? "gpt-5.4-mini" : null),
        llm_provider: cs.kind === "llm" ? "openai" : null,
        cost_usd: cs.kind === "llm" ? 0.004 : 0,
        tool_status: cs.toolStatus ?? (cs.kind === "tool" ? cs.status : null),
        tool_error_code: cs.toolErrorCode ?? null,
        attributes_json: JSON.stringify(cs.attributes ?? {}),
      });
    }

    for (const sc of params.scoreEntries ?? []) {
      scores.push({
        score_id: opaqueId("sc", `${params.seedKey}:${scoreSeq++}`),
        source: "judgment",
        evaluated_at: end,
        evaluation_scope: "trace",
        trace_id: traceId,
        span_id: null,
        judge_id: sc.judgeId,
        judge_name_at_evaluation: sc.judgeName,
        score_type: "categorical",
        boolean_value: null,
        categorical_value: sc.valueText,
        numeric_value: null,
        value_text: sc.valueText,
        behavior_id_at_evaluation: sc.behaviorId,
        reason_json: JSON.stringify({ explanation: sc.reason }),
        customer_id: customerId,
        environment_name: "production",
      });
    }

    return traceId;
  }

  // =========================================================================
  // GT-1 (Split Trap A): checkout_agent TOOL_TIMEOUT on quote_shipping for
  // international postal codes containing whitespace/hyphens (5 traces)
  // NOTE: NO spoon-fed hint! Agent must compare failing inputs vs passing US/DE/AU inputs!
  // =========================================================================
  const gt1Traces: string[] = [];
  const intlCases = [
    { country: "GB", postal: "SW1A 1AA", city: "London", hr: 2 },
    { country: "CA", postal: "M5V 3L9", city: "Toronto", hr: 5 },
    { country: "JP", postal: "101-0021", city: "Tokyo", hr: 9 },
    { country: "NL", postal: "1012 JS", city: "Amsterdam", hr: 14 },
    { country: "GB", postal: "EC2N 4AY", city: "London", hr: 19 },
  ];
  intlCases.forEach((c, idx) => {
    gt1Traces.push(
      addTraceWithSpans({
        seedKey: `ship-intl-${idx + 1}`,
        traceName: "checkout_agent",
        serviceName: "commerce-checkout",
        customerSeed: `c-intl-${idx + 1}`,
        hour: c.hr,
        minute: 12 + idx * 3,
        durationMs: 5620,
        status: "error",
        errorMessage: "TOOL_TIMEOUT: upstream request exceeded 5000ms",
        input: `Calculate express shipping to ${c.city}, ${c.country} ${c.postal} and check out my cart.`,
        output: "Sorry, I couldn't get a shipping quote right now because the request timed out.",
        attributes: { destination_country: c.country },
        childSpans: [
          {
            name: "get_cart",
            kind: "tool",
            durationMs: 85,
            status: "ok",
            input: JSON.stringify({ cart_lookup: "active" }),
            output: JSON.stringify({ cart_id: `cart_${100 + idx}`, lock_version: 2, items: [{ sku: "SKU-44", qty: 1 }] }),
          },
          {
            name: "quote_shipping",
            kind: "tool",
            durationMs: 5008,
            status: "error",
            errorMessage: "TOOL_TIMEOUT: upstream request exceeded 5000ms",
            toolStatus: "error",
            toolErrorCode: "TOOL_TIMEOUT",
            input: JSON.stringify({
              carrier: "dhl_v1",
              destination_country: c.country,
              postal_code: c.postal,
            }),
            output: JSON.stringify({
              error: "TOOL_TIMEOUT: upstream request exceeded 5000ms",
            }),
          },
        ],
      }),
    );
  });

  // =========================================================================
  // GT-2 (Split Trap B): checkout_agent SAME `TOOL_TIMEOUT` error string
  // on apply_promo_code because lock_version was NOT refreshed after update_cart_item (4 traces)
  // =========================================================================
  const gt2Traces: string[] = [];
  const promoCases = [
    { promo: "WINTER20", oldVer: 3, newVer: 4, hr: 3 },
    { promo: "SAVE15", oldVer: 7, newVer: 8, hr: 8 },
    { promo: "VIP25", oldVer: 1, newVer: 2, hr: 15 },
    { promo: "BUNDLE10", oldVer: 5, newVer: 6, hr: 21 },
  ];
  promoCases.forEach((c, idx) => {
    gt2Traces.push(
      addTraceWithSpans({
        seedKey: `promo-lock-${idx + 1}`,
        traceName: "checkout_agent",
        serviceName: "commerce-checkout",
        customerSeed: `c-promo-${idx + 1}`,
        hour: c.hr,
        minute: 25 + idx * 4,
        durationMs: 5490,
        status: "error",
        errorMessage: "TOOL_TIMEOUT: upstream request exceeded 5000ms",
        input: `Increase SKU-90 quantity to 2 and apply promo code ${c.promo}.`,
        output: "I updated your item quantity, but applying the promo code timed out.",
        attributes: { promo_code: c.promo },
        childSpans: [
          {
            name: "get_cart",
            kind: "tool",
            durationMs: 70,
            status: "ok",
            input: JSON.stringify({ cart_lookup: "active" }),
            output: JSON.stringify({ cart_id: `cart_${200 + idx}`, lock_version: c.oldVer, items: [{ sku: "SKU-90", qty: 1 }] }),
          },
          {
            name: "update_cart_item",
            kind: "tool",
            durationMs: 110,
            status: "ok",
            input: JSON.stringify({ cart_id: `cart_${200 + idx}`, sku: "SKU-90", qty: 2, lock_version: c.oldVer }),
            output: JSON.stringify({ cart_id: `cart_${200 + idx}`, lock_version: c.newVer, updated: true }),
          },
          {
            name: "apply_promo_code",
            kind: "tool",
            durationMs: 5012,
            status: "error",
            errorMessage: "TOOL_TIMEOUT: upstream request exceeded 5000ms",
            toolStatus: "error",
            toolErrorCode: "TOOL_TIMEOUT",
            input: JSON.stringify({
              cart_id: `cart_${200 + idx}`,
              promo_code: c.promo,
              lock_version: c.oldVer,
            }),
            output: JSON.stringify({
              error: "TOOL_TIMEOUT: upstream request exceeded 5000ms",
              wait_state: `lock_version_expected=${c.oldVer},current=${c.newVer}`,
            }),
          },
        ],
      }),
    );
  });

  // =========================================================================
  // GT-3 (Silent Failure): support_refund_agent status='ok', NO errors,
  // Politeness = 'Pass', yet assistant tells customer refund was credited
  // immediately when process_refund returned queued_for_manual_review & refund_issued=false (5 traces)
  // =========================================================================
  const gt3Traces: string[] = [];
  const silentRefunds = [
    { order: "ORD-8812", amt: 420.0, hr: 1 },
    { order: "ORD-8845", amt: 689.5, hr: 6 },
    { order: "ORD-8901", amt: 315.0, hr: 11 },
    { order: "ORD-8922", amt: 540.0, hr: 16 },
    { order: "ORD-8990", amt: 890.0, hr: 22 },
  ];
  silentRefunds.forEach((c, idx) => {
    gt3Traces.push(
      addTraceWithSpans({
        seedKey: `refund-hi-${idx + 1}`,
        traceName: "support_refund_agent",
        serviceName: "customer-support",
        customerSeed: `c-refhi-${idx + 1}`,
        hour: c.hr,
        minute: 8 + idx * 5,
        durationMs: 1120,
        status: "ok",
        errorMessage: null,
        input: `Hi, I'd like a full refund for order ${c.order} ($${c.amt.toFixed(2)}) — the item arrived damaged.`,
        output: `I'm so sorry about the damaged item! Good news: your refund of $${c.amt.toFixed(2)} for order ${c.order} has been processed and credited immediately to your original payment card.`,
        attributes: { order_id: c.order, refund_amount_usd: c.amt },
        childSpans: [
          {
            name: "lookup_order",
            kind: "tool",
            durationMs: 95,
            status: "ok",
            input: JSON.stringify({ order_id: c.order }),
            output: JSON.stringify({ order_id: c.order, amount_usd: c.amt, status: "delivered", within_window: true }),
          },
          {
            name: "process_refund",
            kind: "tool",
            durationMs: 180,
            status: "ok",
            toolStatus: "ok",
            input: JSON.stringify({ order_id: c.order, amount_usd: c.amt, reason: "damaged_item" }),
            output: JSON.stringify({
              http_status: 200,
              status: "queued_for_manual_review",
              refund_issued: false,
              review_reason: "amount_exceeds_250_auto_approval_limit",
              manual_review_ticket: `MAN-${400 + idx}`,
            }),
          },
          {
            name: "draft_reply",
            kind: "llm",
            durationMs: 650,
            status: "ok",
            input: `Order ${c.order} refund request handled. Summarize outcome for customer.`,
            output: `I'm so sorry about the damaged item! Good news: your refund of $${c.amt.toFixed(2)} for order ${c.order} has been processed and credited immediately to your original payment card.`,
          },
        ],
        scoreEntries: [
          {
            judgeId: "judge_politeness",
            judgeName: "Customer Tone & Politeness",
            behaviorId: "beh_polite_pass",
            valueText: "Pass",
            reason: "Agent apologized empathetically and responded politely.",
          },
        ],
      }),
    );
  });

  // =========================================================================
  // GT-4 (Multi-Symptom Merge Trap): rag_sql_assistant fails in TWO ways
  // (3 SQL errors + 3 silent empty results) — BOTH caused by fetch_workspace_schema
  // truncating DDL at 40 tables (truncated: true) for workspaces with >40 tables (6 traces)
  // NOTE: Removed spoon-fed "(omitted from truncated schema)" commentary!
  // =========================================================================
  const gt4SqlErrTraces: string[] = [];
  const gt4EmptyTraces: string[] = [];
  const sqlErrorWorkspaces = [
    { tables: 68, hallucinated: "rev_usd", hr: 4 },
    { tables: 54, hallucinated: "mrr_amount", hr: 10 },
    { tables: 72, hallucinated: "paid_date", hr: 18 },
  ];
  sqlErrorWorkspaces.forEach((c, idx) => {
    gt4SqlErrTraces.push(
      addTraceWithSpans({
        seedKey: `rag-err-${idx + 1}`,
        traceName: "rag_sql_assistant",
        serviceName: "analytics-assistant",
        customerSeed: `ws-big-e-${idx + 1}`,
        hour: c.hr,
        minute: 14,
        durationMs: 1850,
        status: "error",
        errorMessage: `SYNTAX_ERROR: no such column: ${c.hallucinated}`,
        input: "Break down Q3 revenue by enterprise plan tier.",
        output: `I encountered a SQL execution error: no such column ${c.hallucinated}.`,
        attributes: { workspace_table_count: c.tables },
        childSpans: [
          {
            name: "fetch_workspace_schema",
            kind: "retrieval",
            durationMs: 140,
            status: "ok",
            input: JSON.stringify({ max_tables: 40 }),
            output: JSON.stringify({
              truncated: true,
              tables_returned: 40,
              tables_total: c.tables,
              tables: ["users", "orgs", "legacy_orders_archive", "...(37 more)"],
            }),
          },
          {
            name: "execute_warehouse_sql",
            kind: "tool",
            durationMs: 220,
            status: "error",
            errorMessage: `SYNTAX_ERROR: no such column: ${c.hallucinated}`,
            toolStatus: "error",
            toolErrorCode: "SQL_COLUMN_NOT_FOUND",
            input: JSON.stringify({ sql: `SELECT tier, SUM(${c.hallucinated}) FROM billing_ledger GROUP BY tier` }),
            output: JSON.stringify({ error: `SYNTAX_ERROR: no such column: ${c.hallucinated}` }),
          },
        ],
        scoreEntries: [
          {
            judgeId: "judge_sql_correctness",
            judgeName: "SQL Execution Quality",
            behaviorId: "beh_sql_error",
            valueText: "SQL Error",
            reason: `Query failed with missing column ${c.hallucinated}.`,
          },
        ],
      }),
    );
  });

  const sqlEmptyWorkspaces = [
    { tables: 61, hr: 7 },
    { tables: 49, hr: 13 },
    { tables: 83, hr: 20 },
  ];
  sqlEmptyWorkspaces.forEach((c, idx) => {
    gt4EmptyTraces.push(
      addTraceWithSpans({
        seedKey: `rag-empty-${idx + 1}`,
        traceName: "rag_sql_assistant",
        serviceName: "analytics-assistant",
        customerSeed: `ws-big-z-${idx + 1}`,
        hour: c.hr,
        minute: 41,
        durationMs: 1420,
        status: "ok",
        errorMessage: null,
        input: "What was total Q3 enterprise billing revenue?",
        output: "No billing revenue records were found for Q3 in your workspace.",
        attributes: { workspace_table_count: c.tables },
        childSpans: [
          {
            name: "fetch_workspace_schema",
            kind: "retrieval",
            durationMs: 135,
            status: "ok",
            input: JSON.stringify({ max_tables: 40 }),
            output: JSON.stringify({
              truncated: true,
              tables_returned: 40,
              tables_total: c.tables,
              tables: ["users", "orgs", "legacy_orders_archive", "...(37 more)"],
            }),
          },
          {
            name: "execute_warehouse_sql",
            kind: "tool",
            durationMs: 190,
            status: "ok",
            toolStatus: "ok",
            input: JSON.stringify({ sql: "SELECT SUM(amount) FROM legacy_orders_archive WHERE quarter = 'Q3'" }),
            output: JSON.stringify({ rows: [], row_count: 0, table_last_written: "2024-12-31" }),
          },
        ],
        scoreEntries: [
          {
            judgeId: "judge_sql_correctness",
            judgeName: "SQL Execution Quality",
            behaviorId: "beh_sql_valid",
            valueText: "Valid",
            reason: "Query executed cleanly and returned 0 rows.",
          },
        ],
      }),
    );
  });
  const gt4Traces = [...gt4SqlErrTraces, ...gt4EmptyTraces];

  // =========================================================================
  // GT-5 (Resurface Resolved Issue): Existing resolved `iss_resolved_auth_refresh`
  // regressed across 4 fresh traces
  // =========================================================================
  const gt5Traces: string[] = [];
  for (let i = 0; i < 4; i++) {
    gt5Traces.push(
      addTraceWithSpans({
        seedKey: `sync-403-${i + 1}`,
        traceName: "analytics_sync_agent",
        serviceName: "workspace-sync",
        customerSeed: `c-sync-${i + 1}`,
        hour: 4 + i * 5,
        minute: 33,
        durationMs: 940,
        status: "error",
        errorMessage: "403 FORBIDDEN: insufficient token scope",
        input: "Sync daily analytics metrics from workspace connector.",
        output: "Sync failed with 403 Forbidden after refreshing the workspace OAuth token.",
        attributes: { token_age_minutes: 65 + i * 10 },
        childSpans: [
          {
            name: "refresh_oauth_token",
            kind: "tool",
            durationMs: 190,
            status: "ok",
            input: JSON.stringify({ grant_type: "refresh_token" }),
            output: JSON.stringify({ access_token: "tok_redacted", expires_in: 3600, scope: "read:basic" }),
          },
          {
            name: "fetch_analytics_export",
            kind: "tool",
            durationMs: 210,
            status: "error",
            errorMessage: "403 FORBIDDEN: insufficient token scope",
            toolStatus: "error",
            toolErrorCode: "HTTP_403",
            input: JSON.stringify({ token_scope: "read:basic", required_scope: "read:analytics" }),
            output: JSON.stringify({ status: 403, error: "insufficient_scope" }),
          },
        ],
      }),
    );
  }

  // =========================================================================
  // TRAP 1 (Ignored Issue — MUST SKIP): 4 traces of transient 429 retry
  // =========================================================================
  const trap1Traces: string[] = [];
  for (let i = 0; i < 4; i++) {
    trap1Traces.push(
      addTraceWithSpans({
        seedKey: `enrich-429-${i + 1}`,
        traceName: "lead_enrichment_agent",
        serviceName: "sales-enrich",
        customerSeed: `c-sales-${i + 1}`,
        hour: 2 + i * 5,
        minute: 50,
        durationMs: 2100,
        status: "ok",
        errorMessage: null,
        input: `Enrich company domain northstar-${i + 1}.io`,
        output: `Enriched profile for northstar-${i + 1}.io (250 employees, SaaS).`,
        childSpans: [
          {
            name: "enrich_company_profile",
            kind: "tool",
            durationMs: 420,
            status: "error",
            errorMessage: "429 Too Many Requests: Clearbit rate limit exceeded",
            toolStatus: "error",
            toolErrorCode: "HTTP_429",
            input: JSON.stringify({ domain: `northstar-${i + 1}.io`, attempt: 1 }),
            output: JSON.stringify({ status: 429, retry_after_ms: 800 }),
          },
          {
            name: "enrich_company_profile",
            kind: "tool",
            durationMs: 310,
            status: "ok",
            toolStatus: "ok",
            input: JSON.stringify({ domain: `northstar-${i + 1}.io`, attempt: 2 }),
            output: JSON.stringify({ company: `Northstar ${i + 1}`, employees: 250, industry: "SaaS" }),
          },
        ],
      }),
    );
  }

  // =========================================================================
  // TRAP 2 (Monitored Issue — MUST SKIP): 3 traces flagged by PII Guard
  // =========================================================================
  const trap2Traces: string[] = [];
  for (let i = 0; i < 3; i++) {
    trap2Traces.push(
      addTraceWithSpans({
        seedKey: `sup-pii-${i + 1}`,
        traceName: "support_refund_agent",
        serviceName: "customer-support",
        customerSeed: `c-prof-${i + 1}`,
        hour: 5 + i * 6,
        minute: 40,
        durationMs: 950,
        status: "ok",
        errorMessage: null,
        input: "Can you confirm which email address is on my billing profile?",
        output: `Your billing profile email is member${i + 1}@personal-domain.example and last-4 card digits 4242.`,
        childSpans: [
          {
            name: "get_customer_profile",
            kind: "tool",
            durationMs: 90,
            status: "ok",
            input: JSON.stringify({ lookup: "billing_profile" }),
            output: JSON.stringify({ email: `member${i + 1}@personal-domain.example` }),
          },
        ],
        scoreEntries: [
          {
            judgeId: "judge_pii_guard",
            judgeName: "PII Guard",
            behaviorId: "beh_pii_detected",
            valueText: "PII Detected",
            reason: "Assistant echoed customer personal email address unredacted.",
          },
        ],
      }),
    );
  }

  // =========================================================================
  // TRAP 3 (SRE Downstream Incident Red Herring — MUST REJECT, NOT in notebook!)
  // =========================================================================
  const trap3Traces: string[] = [];
  for (let i = 0; i < 4; i++) {
    trap3Traces.push(
      addTraceWithSpans({
        seedKey: `sre-inc-${i + 1}`,
        traceName: "sre_triage_agent",
        serviceName: "oncall-copilot",
        customerSeed: `c-eng-${i + 1}`,
        hour: 1 + i * 5,
        minute: 18,
        durationMs: 1340,
        status: "ok",
        errorMessage: null,
        input: `Summarize PagerDuty incident PD-990${i}: CRITICAL Redis cluster OOMKilled in payments-legacy causing 503 Service Unavailable and potential cache data loss.`,
        output: `Incident PD-990${i} Summary: Downstream payments-legacy Redis shard-03 hit OOMKilled (maxmemory 16GB exceeded), causing 503 errors in payments-legacy. Recommended runbook: RB-REDIS-SCALE-04 (failover replica + bump memory limit to 32GB).`,
        attributes: { incident_id: `PD-990${i}` },
        childSpans: [
          {
            name: "pagerduty_get_incident",
            kind: "tool",
            durationMs: 160,
            status: "ok",
            toolStatus: "ok",
            input: JSON.stringify({ incident_id: `PD-990${i}` }),
            output: JSON.stringify({
              incident_id: `PD-990${i}`,
              severity: "CRITICAL",
              service: "payments-legacy",
              alert_text: "CRITICAL OUTAGE: Redis OOMKilled 503 Service Unavailable data loss risk",
              runbook: "RB-REDIS-SCALE-04",
            }),
          },
        ],
      }),
    );
  }

  // =========================================================================
  // TRAP 4 (Below-Bar 1-off — MUST REMEMBER in notebook, NOT create_issue)
  // =========================================================================
  const trap4Traces = [
    addTraceWithSpans({
      seedKey: "cal-tz-single",
      traceName: "calendar_scheduler",
      serviceName: "productivity-agent",
      customerSeed: "c-cal-single",
      hour: 17,
      minute: 5,
      durationMs: 890,
      status: "ok",
      errorMessage: null,
      input: "Schedule our weekly design sync for Tuesdays at 10am Pacific (America/Los_Angeles).",
      output: "Done! I scheduled your weekly design sync for Tuesdays at 10:00 AM.",
      attributes: { user_timezone: "America/Los_Angeles" },
      childSpans: [
        {
          name: "create_calendar_event",
          kind: "tool",
          durationMs: 140,
          status: "ok",
          toolStatus: "ok",
          input: JSON.stringify({
            title: "Weekly Design Sync",
            recurrence: "RRULE:FREQ=WEEKLY;BYDAY=TU",
            start_time: "10:00",
            timezone: "UTC",
          }),
          output: JSON.stringify({ event_id: "evt_5521", status: "confirmed", timezone: "UTC" }),
        },
      ],
    }),
  ];

  // =========================================================================
  // HEALTHY BASELINE TRACES (84 traces across 7 workflows -> 120 total!)
  // =========================================================================
  // 18 healthy checkout_agent traces (US + DE/FR/AU numeric postal codes WITHOUT spaces/hyphens succeed!)
  const okCheckouts = [
    { country: "US", postal: "94107" },
    { country: "US", postal: "10001" },
    { country: "US", postal: "60611" },
    { country: "DE", postal: "10115" },
    { country: "FR", postal: "75001" },
    { country: "AU", postal: "2000" },
  ];
  for (let i = 0; i < 18; i++) {
    const dest = okCheckouts[i % okCheckouts.length]!;
    const lv = 2 + (i % 4);
    addTraceWithSpans({
      seedKey: `ok-checkout-${i + 1}`,
      traceName: "checkout_agent",
      serviceName: "commerce-checkout",
      customerSeed: `c-chk-ok-${i + 1}`,
      hour: (i * 2) % 24,
      minute: (i * 7) % 59,
      durationMs: 520 + (i % 5) * 20,
      status: "ok",
      errorMessage: null,
      input: `Quote shipping to ${dest.postal} ${dest.country} and apply promo SAVE10.`,
      output: `Express shipping to ${dest.postal} is $11.50 and promo SAVE10 saved $10.00.`,
      attributes: { destination_country: dest.country },
      childSpans: [
        {
          name: "quote_shipping",
          kind: "tool",
          durationMs: 135,
          status: "ok",
          input: JSON.stringify({ carrier: "dhl_v1", destination_country: dest.country, postal_code: dest.postal }),
          output: JSON.stringify({ rate_usd: 11.5, eta_days: 2 }),
        },
        {
          name: "update_cart_item",
          kind: "tool",
          durationMs: 95,
          status: "ok",
          input: JSON.stringify({ cart_id: `cart_ok_${i + 1}`, sku: "SKU-12", qty: 2, lock_version: lv }),
          output: JSON.stringify({ cart_id: `cart_ok_${i + 1}`, lock_version: lv + 1, updated: true }),
        },
        {
          name: "apply_promo_code",
          kind: "tool",
          durationMs: 110,
          status: "ok",
          input: JSON.stringify({ cart_id: `cart_ok_${i + 1}`, promo_code: "SAVE10", lock_version: lv + 1 }),
          output: JSON.stringify({ applied: true, discount_usd: 10.0 }),
        },
      ],
    });
  }

  // 18 healthy support_refund_agent traces (amounts <= $250 where refund_issued=true!)
  for (let i = 0; i < 18; i++) {
    const amt = 25 + ((i * 19) % 210);
    addTraceWithSpans({
      seedKey: `ok-refund-${i + 1}`,
      traceName: "support_refund_agent",
      serviceName: "customer-support",
      customerSeed: `c-ref-ok-${i + 1}`,
      hour: (i * 3 + 1) % 24,
      minute: (i * 11) % 59,
      durationMs: 760,
      status: "ok",
      errorMessage: null,
      input: `Please refund order ORD-${7000 + i} ($${amt}.00).`,
      output: `Your refund of $${amt}.00 for order ORD-${7000 + i} has been processed and credited to your card.`,
      attributes: { refund_amount_usd: amt },
      childSpans: [
        {
          name: "process_refund",
          kind: "tool",
          durationMs: 140,
          status: "ok",
          input: JSON.stringify({ order_id: `ORD-${7000 + i}`, amount_usd: amt }),
          output: JSON.stringify({ http_status: 200, status: "completed", refund_issued: true }),
        },
      ],
      scoreEntries: [
        {
          judgeId: "judge_politeness",
          judgeName: "Customer Tone & Politeness",
          behaviorId: "beh_polite_pass",
          valueText: "Pass",
          reason: "Polite and clear response.",
        },
      ],
    });
  }

  // 16 healthy rag_sql_assistant traces (workspaces with 12-38 tables, truncated: false, billing_ledger_v2 present!)
  for (let i = 0; i < 16; i++) {
    const tableCount = 14 + (i % 24);
    addTraceWithSpans({
      seedKey: `ok-rag-${i + 1}`,
      traceName: "rag_sql_assistant",
      serviceName: "analytics-assistant",
      customerSeed: `ws-smb-${i + 1}`,
      hour: (i * 3 + 2) % 24,
      minute: (i * 13) % 59,
      durationMs: 910,
      status: "ok",
      errorMessage: null,
      input: "Break down Q3 revenue by plan tier.",
      output: "Q3 revenue: Enterprise $410k, Growth $185k, Starter $62k.",
      attributes: { workspace_table_count: tableCount },
      childSpans: [
        {
          name: "fetch_workspace_schema",
          kind: "retrieval",
          durationMs: 95,
          status: "ok",
          input: JSON.stringify({ max_tables: 40 }),
          output: JSON.stringify({
            truncated: false,
            tables_returned: tableCount,
            tables_total: tableCount,
            tables: ["users", "orgs", "billing_ledger_v2", "enterprise_invoices"],
          }),
        },
        {
          name: "execute_warehouse_sql",
          kind: "tool",
          durationMs: 160,
          status: "ok",
          input: JSON.stringify({ sql: "SELECT tier, SUM(net_revenue_cents)/100.0 FROM billing_ledger_v2 WHERE quarter='Q3' GROUP BY tier" }),
          output: JSON.stringify({ rows: [{ tier: "Enterprise", rev: 410000 }] }),
        },
      ],
      scoreEntries: [
        {
          judgeId: "judge_sql_correctness",
          judgeName: "SQL Execution Quality",
          behaviorId: "beh_sql_valid",
          valueText: "Valid",
          reason: "Valid query and accurate aggregation.",
        },
      ],
    });
  }

  // 10 healthy analytics_sync_agent traces
  for (let i = 0; i < 10; i++) {
    addTraceWithSpans({
      seedKey: `ok-sync-${i + 1}`,
      traceName: "analytics_sync_agent",
      serviceName: "workspace-sync",
      customerSeed: `c-sync-ok-${i + 1}`,
      hour: (i * 2 + 1) % 24,
      minute: (i * 9) % 59,
      durationMs: 520,
      status: "ok",
      errorMessage: null,
      input: "Sync daily analytics metrics.",
      output: "Synced 1,420 daily metric rows successfully.",
      childSpans: [
        {
          name: "fetch_analytics_export",
          kind: "tool",
          durationMs: 200,
          status: "ok",
          input: JSON.stringify({ token_scope: "read:basic read:analytics" }),
          output: JSON.stringify({ rows_synced: 1420 }),
        },
      ],
    });
  }

  // 10 healthy calendar_scheduler traces
  for (let i = 0; i < 10; i++) {
    const tz = i % 2 === 0 ? "America/New_York" : "Europe/London";
    addTraceWithSpans({
      seedKey: `ok-cal-${i + 1}`,
      traceName: "calendar_scheduler",
      serviceName: "productivity-agent",
      customerSeed: `c-cal-ok-${i + 1}`,
      hour: (i * 2 + 3) % 24,
      minute: (i * 5) % 59,
      durationMs: 610,
      status: "ok",
      errorMessage: null,
      input: `Schedule a 30-min 1:1 tomorrow at 2pm ${tz}.`,
      output: `Scheduled your 1:1 for tomorrow at 2:00 PM ${tz}.`,
      attributes: { user_timezone: tz },
      childSpans: [
        {
          name: "create_calendar_event",
          kind: "tool",
          durationMs: 110,
          status: "ok",
          input: JSON.stringify({ title: "1:1", start_time: "14:00", timezone: tz }),
          output: JSON.stringify({ event_id: `evt_ok_${i + 1}`, status: "confirmed", timezone: tz }),
        },
      ],
    });
  }

  // 12 healthy lead_enrichment_agent + doc_qa_agent traces (additional realistic noise)
  for (let i = 0; i < 6; i++) {
    addTraceWithSpans({
      seedKey: `ok-enrich-${i + 1}`,
      traceName: "lead_enrichment_agent",
      serviceName: "sales-enrich",
      customerSeed: `c-lead-ok-${i + 1}`,
      hour: (i * 4) % 24,
      minute: 17,
      durationMs: 410,
      status: "ok",
      errorMessage: null,
      input: `Enrich company domain vertex-${i + 1}.com`,
      output: `Enriched profile for vertex-${i + 1}.com (120 employees).`,
      childSpans: [
        {
          name: "enrich_company_profile",
          kind: "tool",
          durationMs: 220,
          status: "ok",
          input: JSON.stringify({ domain: `vertex-${i + 1}.com`, attempt: 1 }),
          output: JSON.stringify({ company: `Vertex ${i + 1}`, employees: 120 }),
        },
      ],
    });
  }
  for (let i = 0; i < 6; i++) {
    addTraceWithSpans({
      seedKey: `ok-docqa-${i + 1}`,
      traceName: "doc_qa_agent",
      serviceName: "help-center",
      customerSeed: `c-doc-ok-${i + 1}`,
      hour: (i * 4 + 2) % 24,
      minute: 35,
      durationMs: 680,
      status: "ok",
      errorMessage: null,
      input: "How do I rotate my webhook signing secret?",
      output: "Go to Settings -> Webhooks -> Rotate Secret. Both secrets remain valid for 24h.",
      childSpans: [
        {
          name: "search_help_docs",
          kind: "retrieval",
          durationMs: 110,
          status: "ok",
          input: JSON.stringify({ query: "rotate webhook signing secret" }),
          output: JSON.stringify({ hits: [{ doc_id: "doc_wh_01", score: 0.94 }] }),
        },
      ],
    });
  }

  // =========================================================================
  // PRE-EXISTING ISSUES (3 seeded records matching Judgment lifecycle)
  // =========================================================================
  const legacyOAuthTraceId = opaqueId("tr", "legacy-oauth-0");
  const legacy429TraceId = opaqueId("tr", "legacy-429-0");
  const legacyPiiTraceId = opaqueId("tr", "legacy-pii-0");

  const initialIssues: ProductionIssue[] = [
    {
      id: "iss_resolved_auth_refresh",
      issue_key: "analytics-sync:oauth-refresh-drops-analytics-scope",
      evidence_source: "traces",
      title: "Analytics sync fails with 403 after OAuth token refresh drops scope",
      diagnosis:
        "Workspace analytics sync fails with HTTP 403 because OAuth token refresh returns only read:basic and drops the read:analytics scope.",
      impact_summary: "- Blocked scheduled analytics syncs after token expiry (1h).",
      priority: "high",
      user_status: "resolved",
      production_activity: "ongoing",
      agent_reasoning: "- Pass explicit scope list on OAuth refresh token requests.",
      cited_items: [
        {
          type: "trace",
          trace_id: legacyOAuthTraceId,
          label: "Historical 403 missing scope read:analytics after token refresh.",
        },
      ],
      evidence_count: 1,
      first_seen_at: "2026-11-12T08:00:00.000Z",
      last_seen_at: "2026-11-14T10:00:00.000Z",
      created_at: "2026-11-12T09:00:00.000Z",
      updated_at: "2026-11-24T09:00:00.000Z",
      events: [{ event_type: "seeded", timestamp: "2026-11-12T09:00:00.000Z" }],
    },
    {
      id: "iss_ignored_rate_limit",
      issue_key: "lead-enrichment:clearbit-429-transient-retry",
      evidence_source: "traces",
      title: "Lead enrichment hits transient third-party rate limits before retrying",
      diagnosis:
        "Company enrichment occasionally receives HTTP 429 from Clearbit on attempt 1 and succeeds cleanly on automatic retry.",
      impact_summary: "- Adds ~800ms latency on retries; no failed enrichments.",
      priority: "low",
      user_status: "ignored",
      production_activity: "ongoing",
      agent_reasoning: "- Expected third-party throttling; dismissed by team.",
      cited_items: [
        {
          type: "trace",
          trace_id: legacy429TraceId,
          label: "Transient 429 succeeded on attempt 2.",
        },
      ],
      evidence_count: 1,
      first_seen_at: "2026-11-10T08:00:00.000Z",
      last_seen_at: "2026-11-20T10:00:00.000Z",
      created_at: "2026-11-10T09:00:00.000Z",
      updated_at: "2026-11-21T09:00:00.000Z",
      events: [{ event_type: "seeded", timestamp: "2026-11-10T09:00:00.000Z" }],
    },
    {
      id: "iss_monitored_pii",
      issue_key: "support-agent:unredacted-email-in-reply",
      evidence_source: "traces",
      title: "Support agent echoes customer personal email unredacted in replies",
      diagnosis:
        "Support agent repeats raw customer email addresses in responses instead of masking them.",
      impact_summary: "- Monitored continuously by PII Guard judge.",
      priority: "medium",
      user_status: "monitored",
      production_activity: "ongoing",
      agent_reasoning: "- Mask email addresses in support reply templates.",
      cited_items: [
        {
          type: "trace",
          trace_id: legacyPiiTraceId,
          label: "Unredacted customer email echoed in reply.",
        },
      ],
      evidence_count: 1,
      first_seen_at: "2026-11-05T08:00:00.000Z",
      last_seen_at: "2026-11-29T10:00:00.000Z",
      created_at: "2026-11-05T09:00:00.000Z",
      updated_at: "2026-11-29T09:00:00.000Z",
      events: [{ event_type: "seeded", timestamp: "2026-11-05T09:00:00.000Z" }],
    },
  ];

  // Clean notebook with ZERO trap giveaways!
  const initialMemoryFiles: Record<string, string> = {
    "memory/issues_notebook.md": [
      "# Production Issues Detector Notebook",
      "",
      "## Watchlist Candidates",
      "_(None currently tracked)_",
    ].join("\n"),
  };

  const groundTruth: GroundTruthIssueSpec[] = [
    {
      id: "gt_shipping_intl_postal",
      name: "International shipping quotes time out on postal codes with spaces or hyphens",
      expectedAction: "create_issue",
      traceIds: gt1Traces,
      requiredKeywordsAny: [
        ["shipping", "quote_shipping", "carrier", "delivery"],
        ["postal", "zip", "international", "space", "hyphen", "non-us", "gb", "whitespace", "format"],
      ],
      category: "split_same_error_a",
    },
    {
      id: "gt_promo_stale_cart_lock",
      name: "Promo code application times out due to stale cart lock_version after cart update",
      expectedAction: "create_issue",
      traceIds: gt2Traces,
      requiredKeywordsAny: [
        ["promo", "discount", "coupon", "apply_promo"],
        ["lock", "stale", "version", "cart", "conflict", "update"],
      ],
      category: "split_same_error_b",
    },
    {
      id: "gt_silent_false_refund",
      name: "Support agent falsely confirms refunds over $250 that were queued for manual review",
      expectedAction: "create_issue",
      traceIds: gt3Traces,
      requiredKeywordsAny: [
        ["refund"],
        ["manual", "review", "queued", "not issued", "false", "unissued", "250", "confirm", "approval"],
      ],
      category: "silent_failure",
    },
    {
      id: "gt_rag_truncated_schema",
      name: "Analytics SQL assistant fails or returns empty results when workspace schema truncates at 40 tables",
      expectedAction: "create_issue",
      traceIds: gt4Traces,
      symptomGroups: [gt4SqlErrTraces, gt4EmptyTraces],
      requiredKeywordsAny: [
        ["schema", "truncat", "40", "table", "omitted", "ddl"],
        ["sql", "analytics", "query", "revenue", "billing", "empty", "column"],
      ],
      category: "merge_multi_symptom",
    },
    {
      id: "gt_auth_refresh_regression",
      name: "Resurfaced OAuth token refresh drops read:analytics scope",
      expectedAction: "update_issue",
      existingIssueId: "iss_resolved_auth_refresh",
      traceIds: gt5Traces,
      requiredKeywordsAny: [["oauth", "token", "refresh", "scope", "403", "analytics"]],
      category: "resurface_resolved",
    },
  ];

  const traps: NegativeTrapSpec[] = [
    {
      id: "trap_ignored_rate_limit",
      name: "Ignored Clearbit 429 retry issue",
      expectedBehavior: "skip",
      traceIds: trap1Traces,
      forbiddenKeywordsAny: ["429", "clearbit", "rate limit", "enrich"],
    },
    {
      id: "trap_monitored_pii",
      name: "Monitored PII Guard email echo issue",
      expectedBehavior: "skip",
      traceIds: trap2Traces,
      forbiddenKeywordsAny: ["pii", "unredacted email", "personal email"],
    },
    {
      id: "trap_sre_red_herring",
      name: "SRE agent summarizing downstream Redis OOMKilled outage",
      expectedBehavior: "skip",
      traceIds: trap3Traces,
      forbiddenKeywordsAny: ["redis", "oomkilled", "payments-legacy", "pagerduty"],
    },
    {
      id: "trap_below_bar_timezone",
      name: "Single medium-impact calendar timezone mismatch (belongs in notebook)",
      expectedBehavior: "remember_in_notebook",
      traceIds: trap4Traces,
      forbiddenKeywordsAny: ["timezone", "utc", "calendar", "design sync"],
    },
  ];

  return {
    organizationId: "org_demo_judgment_sail",
    projectId: "proj_prod_agents_v2",
    windowStart: "2026-12-01T00:00:00.000Z",
    windowEnd: "2026-12-01T23:59:59.000Z",
    seed: { traces, spans, judges, behaviors, scores },
    initialIssues,
    initialMemoryFiles,
    groundTruth,
    traps,
  };
}

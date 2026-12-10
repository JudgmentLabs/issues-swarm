import { describe, expect, it } from "vitest";
import { buildProductionCorpus } from "../fixtures/production-corpus.js";
import { IssuesStore } from "../store/issues-store.js";
import {
  JudgmentTelemetryDB,
  MAX_SEARCH_SPANS_CHARS,
  MAX_SPAN_FIELD_CHARS,
  MAX_SQL_RESULT_CHARS,
} from "../store/telemetry-db.js";

describe("JudgmentTelemetryDB, Project Context Memory & IssuesStore", () => {
  it("loads the 120-trace opaque-ID corpus, blocks mutating SQL, and exposes behavior traces + project context memory", () => {
    const corpus = buildProductionCorpus();
    const db = new JudgmentTelemetryDB(corpus.seed);
    try {
      const counts = db.query("SELECT COUNT(*) AS n FROM telemetry.traces");
      expect(counts.rows[0]?.n).toBe(120);

      const allIds = db.query("SELECT trace_id FROM telemetry.traces", 200).rows.map((r) => String(r.trace_id));
      for (const id of allIds) {
        expect(id).toMatch(/^tr_[0-9a-f]{12}$/);
      }

      expect(() => db.query("DELETE FROM telemetry.traces")).toThrow(/read-only/i);
      expect(() => db.query("SELECT 1; DROP TABLE telemetry.traces")).toThrow(/Multiple SQL/i);

      // String literals containing SQL keywords must not be falsely rejected.
      const litQuery = db.query(
        "SELECT COUNT(*) AS n FROM telemetry.spans WHERE LOWER(output) LIKE '%drop%' OR LOWER(output) LIKE '%delete%'",
      );
      expect(typeof litQuery.rows[0]?.n).toBe("number");

      // Enriched health summary includes scored trace count & behavior failure rates.
      const summary = db.getTraceHealthSummary();
      expect(Array.isArray(summary.top_span_names)).toBe(true);
      expect(Array.isArray(summary.discovered_trace_attribute_keys)).toBe(true);
      expect((summary.overall as Record<string, unknown>).scored_traces).toBeGreaterThan(0);

      // Behavior traces tool surfaces failure rates, workflow breakdown, and parsed judge reasons.
      const beh = db.getBehaviorTraces({ onlyFailures: true, limit: 30 });
      expect(Number(beh.scored_traces_total)).toBeGreaterThan(0);
      const traces = beh.traces as Array<Record<string, unknown>>;
      expect(traces.length).toBeGreaterThan(0);
      expect(typeof traces[0]?.reason).toBe("string");
      expect(String(traces[0]?.reason).length).toBeGreaterThan(0);

      // readTraceBatch returns compact side-by-side digests with user_request, tool_calls, and final_output.
      const batch = db.readTraceBatch({ traceName: "checkout_agent", limit: 5 });
      expect(Number(batch.total_matching)).toBeGreaterThan(5);
      expect(Number(batch.returned_count)).toBe(5);
      expect(batch.has_more).toBe(true);
      const bTraces = batch.traces as Array<Record<string, unknown>>;
      expect(typeof bTraces[0]?.user_request).toBe("string");
      expect(Array.isArray(bTraces[0]?.tool_calls)).toBe(true);
      expect(typeof bTraces[0]?.final_output).toBe("string");

      // Auto-bootstrapped Project Context Memory stays compact (<= 100 lines) with static business context, trace structure, and judge definitions (zero hardcoded stats).
      const memory = db.buildProjectContextMemory();
      expect(memory.split("\n").length).toBeLessThanOrEqual(100);
      expect(memory).toContain("## Business Context (What This Agent Does)");
      expect(memory).toContain("## Trace & Span Structure");
      expect(memory).toContain("## Configured Online Judges & Behaviors");
      expect(memory).toContain("checkout_agent");
      expect(memory).not.toContain("% of Scored");
    } finally {
      db.close();
    }
  });

  it("enforces citation integrity, governance ownership, and resolved-issue resurfacing in IssuesStore", () => {
    const corpus = buildProductionCorpus();
    const gt1 = corpus.groundTruth.find((g) => g.id === "gt_shipping_intl_postal")!.traceIds;
    const gt5 = corpus.groundTruth.find((g) => g.id === "gt_auth_refresh_regression")!.traceIds;

    const db = new JudgmentTelemetryDB(corpus.seed);
    try {
      const store = new IssuesStore({
        db,
        initialIssues: corpus.initialIssues,
        initialMemoryFiles: corpus.initialMemoryFiles,
      });

      // Hallucinated trace_ids are rejected.
      expect(() =>
        store.createIssue({
          title: "Hallucinated trace",
          diagnosis: "Fake trace ID.",
          priority: "high",
          production_activity: "new",
          cited_items: [{ type: "trace", trace_id: "tr_doesnotexist00", label: "Missing." }],
        }),
      ).toThrow(/does not exist/i);

      // Valid write succeeds directly (Lead is verifier).
      const created = store.createIssue({
        title: "International shipping quotes time out on postal codes with spaces or hyphens",
        diagnosis: "Non-US postal codes containing whitespace/hyphens stall quote_shipping.",
        priority: "high",
        production_activity: "new",
        cited_items: gt1.map((id) => ({
          type: "trace" as const,
          trace_id: id,
          label: "Shipping quote timed out.",
        })),
      });
      expect(created.evidence_count).toBe(5);
      expect(store.createdIssueIds).toContain(created.id);

      // Ignored / monitored issues reject updates.
      const ignored = corpus.initialIssues.find((i) => i.user_status === "ignored")!;
      expect(() =>
        store.updateIssue({
          issue_id: ignored.id,
          message: "Should fail.",
        }),
      ).toThrow(/outside detector ownership/i);
      expect(store.rejectedWriteAttempts.length).toBeGreaterThan(0);

      // Resolved issue resurfaces to needs_review + recurring.
      const updated = store.updateIssue({
        issue_id: "iss_resolved_auth_refresh",
        cited_items: gt5.map((id) => ({
          type: "trace" as const,
          trace_id: id,
          label: "403 missing scope.",
        })),
      });
      expect(updated.user_status).toBe("needs_review");
      expect(updated.production_activity).toBe("recurring");
      expect(updated.evidence_count).toBe(5);
    } finally {
      db.close();
    }
  });

  it("caps giant SQL query payloads via MAX_SQL_RESULT_CHARS so a single query cannot blow up context", () => {
    const hugeBlob = "A".repeat(4_000);
    const seed = {
      traces: Array.from({ length: 60 }, (_, idx) => ({
        trace_id: `tr_${String(idx).padStart(12, "0")}`,
        root_span_id: `sp_root_${idx}`,
        session_id: `sess_${idx}`,
        started_at: "2026-12-01T00:00:00Z",
        ended_at: "2026-12-01T00:00:05Z",
        duration_ms: 5000,
        trace_name: "bulk_agent",
        status: "ok" as const,
        error_message: null,
        input: `${hugeBlob}_in_${idx}`,
        output: `${hugeBlob}_out_${idx}`,
        customer_id: "cust_1",
        service_name: "svc",
        agent_version: "1.0.0",
        environment_name: "production",
        attributes_json: JSON.stringify({ payload: hugeBlob }),
      })),
      spans: [
        {
          span_id: "sp_huge",
          trace_id: "tr_000000000000",
          parent_span_id: null,
          session_id: "sess_0",
          started_at: "2026-12-01T00:00:00Z",
          ended_at: "2026-12-01T00:00:01Z",
          duration_ms: 1000,
          span_name: "tool.dump",
          span_kind: "tool" as const,
          service_name: "svc",
          status: "ok" as const,
          error_message: null,
          input: "B".repeat(50_000),
          output: "C".repeat(60_000),
          model: null,
          llm_provider: null,
          cost_usd: 0,
          tool_status: "ok",
          tool_error_code: null,
          attributes_json: "{}",
        },
        ...Array.from({ length: 60 }, (_, idx) => ({
          span_id: `sp_srch_${idx}`,
          trace_id: `tr_${String(idx).padStart(12, "0")}`,
          parent_span_id: null,
          session_id: `sess_${idx}`,
          started_at: "2026-12-01T00:00:00Z",
          ended_at: "2026-12-01T00:00:01Z",
          duration_ms: 100,
          span_name: "tool.exec",
          span_kind: "tool" as const,
          service_name: "svc",
          status: "ok" as const,
          error_message: null,
          input: `NEEDLE_TOKEN ${"X".repeat(600)}`,
          output: `NEEDLE_TOKEN ${"Y".repeat(600)}`,
          model: null,
          llm_provider: null,
          cost_usd: 0,
          tool_status: "ok",
          tool_error_code: null,
          attributes_json: "{}",
        })),
      ],
      judges: [],
      behaviors: [],
      scores: [],
    };

    const db = new JudgmentTelemetryDB(seed);
    try {
      const res = db.query("SELECT trace_id, input, output, attributes_json FROM telemetry.traces", 100);
      expect(res.truncated).toBe(true);
      expect(res.truncated_by_size).toBe(true);
      expect(res.total_matching_rows).toBe(60);
      expect(res.row_count).toBeGreaterThanOrEqual(1);
      expect(res.row_count).toBeLessThan(60);
      expect(JSON.stringify(res.rows).length).toBeLessThanOrEqual(MAX_SQL_RESULT_CHARS + 128);

      const matches = db.searchSpans({ query: "NEEDLE_TOKEN", limit: 100 });
      expect(matches.length).toBeGreaterThan(0);
      expect(matches.length).toBeLessThan(60);
      expect(JSON.stringify(matches).length).toBeLessThanOrEqual(MAX_SEARCH_SPANS_CHARS + 128);

      const span = db.getSpan("tr_000000000000", "sp_huge");
      expect(span).not.toBeNull();
      expect(span!.input.length).toBeLessThanOrEqual(MAX_SPAN_FIELD_CHARS + 80);
      expect(span!.output.length).toBeLessThanOrEqual(MAX_SPAN_FIELD_CHARS + 80);
      expect(span!.output).toContain("truncated");
    } finally {
      db.close();
    }
  });

  it("allows sequential UNION ALL and multi-CTE span queries while blocking nested O(N*M) scans", () => {
    const corpus = buildProductionCorpus();
    const db = new JudgmentTelemetryDB(corpus.seed);
    try {
      const unionRes = db.query(`
        SELECT span_id FROM telemetry.spans WHERE span_kind = 'tool' AND status = 'error'
        UNION ALL
        SELECT span_id FROM telemetry.spans WHERE span_kind = 'llm' AND status = 'error'
      `);
      expect(Array.isArray(unionRes.rows)).toBe(true);

      const cteRes = db.query(`
        WITH a AS (SELECT COUNT(*) AS tool_errs FROM telemetry.spans WHERE status = 'error'),
             b AS (SELECT COUNT(*) AS total_spans FROM telemetry.spans)
        SELECT a.tool_errs, b.total_spans FROM a, b
      `);
      expect(cteRes.rows).toHaveLength(1);

      expect(() =>
        db.query(`
          SELECT s1.span_id
          FROM telemetry.spans s1
          CROSS JOIN telemetry.spans s2
          WHERE s1.output LIKE '%' || s2.span_name || '%'
        `),
      ).toThrow(/nested full-table scan/i);
    } finally {
      db.close();
    }
  });
});

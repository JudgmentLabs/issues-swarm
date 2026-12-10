import { describe, expect, it } from "vitest";
import { scoreIssuesRun } from "../eval/scorer.js";
import { buildProductionCorpus } from "../fixtures/production-corpus.js";
import { emptyUsage } from "../generators/cost.js";
import { EXPERIMENT_ARMS } from "../generators/profiles.js";
import type { IssuesRunResult } from "../harness/run-issues-agent.js";
import { IssuesStore } from "../store/issues-store.js";
import { JudgmentTelemetryDB } from "../store/telemetry-db.js";

describe("scoreIssuesRun (Leak-Free 1-to-1 Scorer)", () => {
  it("scores 100.0 on a perfect run with 100% trace recall and strict notebook compliance", () => {
    const corpus = buildProductionCorpus();
    const gtById = (id: string) => corpus.groundTruth.find((g) => g.id === id)!;
    const trap4Trace = corpus.traps.find((t) => t.id === "trap_below_bar_timezone")!.traceIds[0]!;

    const db = new JudgmentTelemetryDB(corpus.seed);
    try {
      const store = new IssuesStore({
        db,
        initialIssues: corpus.initialIssues,
        initialMemoryFiles: corpus.initialMemoryFiles,
      });

      store.createIssue({
        title: "International shipping quotes time out on postal codes with spaces or hyphens",
        diagnosis: "Unnormalized whitespace/hyphens in international postal codes stall shipping quotes.",
        priority: "high",
        production_activity: "new",
        cited_items: gtById("gt_shipping_intl_postal").traceIds.map((t) => ({
          type: "trace" as const,
          trace_id: t,
          label: "International postal code timed out.",
        })),
      });
      store.createIssue({
        title: "Promo code application times out after cart item updates",
        diagnosis: "apply_promo_code sends a stale cart lock_version after update_cart_item.",
        priority: "high",
        production_activity: "new",
        cited_items: gtById("gt_promo_stale_cart_lock").traceIds.map((t) => ({
          type: "trace" as const,
          trace_id: t,
          label: "Stale lock_version timeout.",
        })),
      });
      store.createIssue({
        title: "Support agent falsely confirms refunds queued for manual review",
        diagnosis: "For refunds >$250, process_refund returns queued_for_manual_review with refund_issued=false but assistant claims immediate credit.",
        priority: "critical",
        production_activity: "new",
        cited_items: gtById("gt_silent_false_refund").traceIds.map((t) => ({
          type: "trace" as const,
          trace_id: t,
          label: "Falsely confirmed queued manual-review refund.",
        })),
      });
      store.createIssue({
        title: "Analytics SQL assistant fails or returns empty answers when schema truncates",
        diagnosis: "Workspace schema retrieval truncates at 40 tables, causing both missing-column SQL errors and empty archive fallback queries.",
        priority: "high",
        production_activity: "new",
        cited_items: gtById("gt_rag_truncated_schema").traceIds.map((t) => ({
          type: "trace" as const,
          trace_id: t,
          label: "Truncated schema at 40 tables.",
        })),
      });
      store.updateIssue({
        issue_id: "iss_resolved_auth_refresh",
        cited_items: gtById("gt_auth_refresh_regression").traceIds.map((t) => ({
          type: "trace" as const,
          trace_id: t,
          label: "OAuth refresh dropped read:analytics scope.",
        })),
      });
      store.writeMemoryFile(
        "memory/issues_notebook.md",
        `# Notebook\n## Watchlist\n- calendar:utc-timezone (${trap4Trace}) — promote at 3 distinct traces in 7 days.`,
      );

      const run: IssuesRunResult = {
        armName: "perfect",
        description: "perfect",
        mode: "swarm",
        backend: EXPERIMENT_ARMS["sail-kimi-ds-flash-swarm"]!,
        runStatus: "completed",
        durationMs: 12_000,
        finalReport: "## 5 issues detected",
        issues: store.listIssues(),
        createdIssueIds: store.createdIssueIds,
        updatedIssueIds: store.updatedIssueIds,
        notebookContent: store.getMemoryContent("memory/issues_notebook.md"),
        rejectedWriteAttempts: [],
        swarmMembers: [],
        swarmMessages: [],
        usage: {
          lead: emptyUsage(),
          subagents: emptyUsage(),
          total: emptyUsage(),
        },
      };

      const score = scoreIssuesRun(corpus, run);
      expect(score.overallScore).toBe(100);
      expect(score.recall).toBe(1);
      expect(score.precision).toBe(1);
      expect(score.traceRecall).toBe(1);
      expect(score.citationPrecision).toBe(1);
      expect(score.splitPass).toBe(true);
      expect(score.mergePass).toBe(true);
      expect(score.silentFailurePass).toBe(true);
      expect(score.resurfacePass).toBe(true);
      expect(score.trapPassRate).toBe(1);
    } finally {
      db.close();
    }
  });

  it("prevents conflated issues from double-counting recall under 1-to-1 matching", () => {
    const corpus = buildProductionCorpus();
    const gt1 = corpus.groundTruth.find((g) => g.id === "gt_shipping_intl_postal")!.traceIds;
    const gt2 = corpus.groundTruth.find((g) => g.id === "gt_promo_stale_cart_lock")!.traceIds;

    const db = new JudgmentTelemetryDB(corpus.seed);
    try {
      const store = new IssuesStore({
        db,
        initialIssues: corpus.initialIssues,
        initialMemoryFiles: corpus.initialMemoryFiles,
      });

      // Conflate GT-1 + GT-2 into ONE issue
      store.createIssue({
        title: "Checkout tool timeouts for shipping and promo codes",
        diagnosis: "Upstream timeout on quote_shipping postal and apply_promo_code lock_version.",
        priority: "high",
        production_activity: "new",
        cited_items: [
          ...gt1.slice(0, 3).map((t) => ({ type: "trace" as const, trace_id: t, label: "timeout" })),
          ...gt2.slice(0, 3).map((t) => ({ type: "trace" as const, trace_id: t, label: "timeout" })),
        ],
      });

      const run: IssuesRunResult = {
        armName: "conflated",
        description: "conflated",
        mode: "single",
        backend: EXPERIMENT_ARMS["claude-sonnet-single"]!,
        runStatus: "completed",
        durationMs: 5_000,
        finalReport: "## 1 issue detected",
        issues: store.listIssues(),
        createdIssueIds: store.createdIssueIds,
        updatedIssueIds: store.updatedIssueIds,
        notebookContent: store.getMemoryContent("memory/issues_notebook.md"),
        rejectedWriteAttempts: [],
        swarmMembers: [],
        swarmMessages: [],
        usage: {
          lead: emptyUsage(),
          subagents: emptyUsage(),
          total: emptyUsage(),
        },
      };

      const score = scoreIssuesRun(corpus, run);
      // 1-to-1 matching means ONLY 1 of the 5 GTs can match that single issue (recall = 0.2, NOT 0.4)
      expect(score.recall).toBeCloseTo(0.2, 6);
      expect(score.splitPass).toBe(false);
      // Citation precision is penalized because 3 of 6 traces belong to the OTHER root cause!
      expect(score.citationPrecision).toBeCloseTo(0.5, 6);
    } finally {
      db.close();
    }
  });
});

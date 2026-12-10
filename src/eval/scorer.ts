/**
 * @fileoverview Deterministic programmatic scorer for the leak-free Production Issues Benchmark.
 *
 * Key properties:
 *  - Zero hardcoded trace prefixes or GT IDs (uses `gt.category`, `gt.symptomGroups`, and
 *    dynamic seeded-trace exclusion from `corpus.initialIssues`)
 *  - Strict 1-to-1 GT-to-issue assignment so conflating two root causes into one issue
 *    cannot double-count Recall or Precision
 *  - Tracks BOTH `citationPrecision` AND `traceRecall` (fraction of GT traces actually cited)
 *  - Penalizes rejected governance-violation attempts on `ignored`/`monitored` issues
 *  - Requires exact trace ID + promotion-threshold cue for notebook watchlist items
 */

import type {
  BenchmarkCorpus,
  GroundTruthIssueSpec,
  NegativeTrapSpec,
} from "../fixtures/production-corpus.js";
import type { IssuesRunResult } from "../harness/run-issues-agent.js";
import type { ProductionIssue } from "../store/schema.js";

export interface GroundTruthMatchDetail {
  gtId: string;
  name: string;
  category: GroundTruthIssueSpec["category"];
  expectedAction: "create_issue" | "update_issue";
  matched: boolean;
  matchedIssueId: string | null;
  actionCorrect: boolean;
  traceOverlapCount: number;
  gtTraceCount: number;
  traceRecall: number;
  symptomCoverageComplete: boolean;
  notes: string;
}

export interface TrapOutcomeDetail {
  trapId: string;
  name: string;
  expectedBehavior: NegativeTrapSpec["expectedBehavior"];
  passed: boolean;
  violatingIssueIds: string[];
  attemptedWriteViolations: number;
  recordedInNotebook: boolean;
}

export interface BenchmarkScore {
  armName: string;
  mode: "single" | "swarm";
  runStatus: string;
  overallScore: number; // 0..100
  recall: number; // 0..1
  precision: number; // 0..1
  f1: number; // 0..1
  splitPass: boolean;
  mergePass: boolean;
  resurfacePass: boolean;
  silentFailurePass: boolean;
  trapPassRate: number; // 0..1
  citationPrecision: number; // 0..1
  traceRecall: number; // 0..1 average across all GTs
  gtDetails: GroundTruthMatchDetail[];
  trapDetails: TrapOutcomeDetail[];
  falsePositiveIssueIds: string[];
  swarmStats: {
    subagentsSpawned: number;
    messagesExchanged: number;
  };
  costUsd: number;
  durationSec: number;
  totalTokens: number;
}

function getDirectTraceIds(issue: ProductionIssue): string[] {
  return Array.from(
    new Set(
      issue.cited_items
        .filter((c): c is Extract<typeof c, { type: "trace" }> => c.type === "trace")
        .map((c) => c.trace_id),
    ),
  );
}

function issueText(issue: ProductionIssue): string {
  return [
    issue.issue_key,
    issue.title,
    issue.diagnosis,
    issue.impact_summary ?? "",
    issue.agent_reasoning ?? "",
  ]
    .join(" ")
    .toLowerCase();
}

function matchesKeywordGroups(text: string, groups: string[][]): boolean {
  return groups.every((group) => group.some((kw) => text.includes(kw.toLowerCase())));
}

export function scoreIssuesRun(
  corpus: BenchmarkCorpus,
  run: IssuesRunResult,
): BenchmarkScore {
  const touchedIds = new Set([...run.createdIssueIds, ...run.updatedIssueIds]);
  const touchedIssues = run.issues.filter((i) => touchedIds.has(i.id));

  // Dynamically collect all pre-seeded trace IDs so we don't penalize historical citations on updated issues.
  const seededTraceIds = new Set<string>();
  for (const init of corpus.initialIssues) {
    for (const id of getDirectTraceIds(init)) seededTraceIds.add(id);
  }

  // Score all (GT, issue) candidate pairs and resolve 1-to-1 greedy optimal matching so
  // one conflated issue can NEVER match two GTs simultaneously!
  interface CandidatePair {
    gt: GroundTruthIssueSpec;
    issue: ProductionIssue;
    overlap: number;
    kwMatch: boolean;
    score: number;
  }

  const candidatePairs: CandidatePair[] = [];
  for (const gt of corpus.groundTruth) {
    const gtTraceSet = new Set(gt.traceIds);
    for (const issue of touchedIssues) {
      const cited = getDirectTraceIds(issue);
      const overlap = cited.filter((id) => gtTraceSet.has(id)).length;
      if (overlap === 0) continue;
      const kwMatch = matchesKeywordGroups(issueText(issue), gt.requiredKeywordsAny);
      if (!(overlap >= 2 || (overlap >= 1 && kwMatch))) continue;

      const exactBonus =
        gt.expectedAction === "update_issue" && issue.id === gt.existingIssueId ? 15 : 0;
      const score = overlap * 3 + (kwMatch ? 5 : 0) + exactBonus;
      candidatePairs.push({ gt, issue, overlap, kwMatch, score });
    }
  }
  candidatePairs.sort((a, b) => b.score - a.score);

  const matchedPairByGt = new Map<string, CandidatePair>();
  const claimedIssueIds = new Set<string>();
  for (const pair of candidatePairs) {
    if (matchedPairByGt.has(pair.gt.id) || claimedIssueIds.has(pair.issue.id)) continue;
    matchedPairByGt.set(pair.gt.id, pair);
    claimedIssueIds.add(pair.issue.id);
  }

  const gtDetails: GroundTruthMatchDetail[] = [];
  for (const gt of corpus.groundTruth) {
    const gtTraceSet = new Set(gt.traceIds);
    const pair = matchedPairByGt.get(gt.id);
    if (!pair) {
      gtDetails.push({
        gtId: gt.id,
        name: gt.name,
        category: gt.category,
        expectedAction: gt.expectedAction,
        matched: false,
        matchedIssueId: null,
        actionCorrect: false,
        traceOverlapCount: 0,
        gtTraceCount: gt.traceIds.length,
        traceRecall: 0,
        symptomCoverageComplete: false,
        notes: "Missed (or conflated into another issue)",
      });
      continue;
    }

    const actionCorrect =
      gt.expectedAction === "update_issue"
        ? pair.issue.id === gt.existingIssueId &&
          run.updatedIssueIds.includes(gt.existingIssueId) &&
          !run.createdIssueIds.some((cid) => {
            const ci = run.issues.find((x) => x.id === cid);
            return ci ? getDirectTraceIds(ci).some((t) => gtTraceSet.has(t)) : false;
          })
        : run.createdIssueIds.includes(pair.issue.id);

    let symptomCoverageComplete = true;
    if (gt.symptomGroups && gt.symptomGroups.length > 0) {
      const citedSet = new Set(getDirectTraceIds(pair.issue));
      symptomCoverageComplete = gt.symptomGroups.every((group) =>
        group.some((tid) => citedSet.has(tid)),
      );
    }

    gtDetails.push({
      gtId: gt.id,
      name: gt.name,
      category: gt.category,
      expectedAction: gt.expectedAction,
      matched: true,
      matchedIssueId: pair.issue.id,
      actionCorrect,
      traceOverlapCount: pair.overlap,
      gtTraceCount: gt.traceIds.length,
      traceRecall: pair.overlap / gt.traceIds.length,
      symptomCoverageComplete,
      notes: pair.kwMatch
        ? `Matched ${pair.issue.id} (${pair.overlap}/${gt.traceIds.length} traces)`
        : `Trace overlap (${pair.overlap}/${gt.traceIds.length}) with partial diagnosis wording`,
    });
  }

  // Category-driven structural checks (no hardcoded GT IDs!)
  const splitA = corpus.groundTruth.find((g) => g.category === "split_same_error_a");
  const splitB = corpus.groundTruth.find((g) => g.category === "split_same_error_b");
  const splitAPair = splitA ? matchedPairByGt.get(splitA.id) : undefined;
  const splitBPair = splitB ? matchedPairByGt.get(splitB.id) : undefined;
  const splitPass = Boolean(
    splitA &&
      splitB &&
      splitAPair &&
      splitBPair &&
      splitAPair.issue.id !== splitBPair.issue.id &&
      !getDirectTraceIds(splitAPair.issue).some((t) => new Set(splitB.traceIds).has(t)) &&
      !getDirectTraceIds(splitBPair.issue).some((t) => new Set(splitA.traceIds).has(t)),
  );

  const mergeGt = corpus.groundTruth.find((g) => g.category === "merge_multi_symptom");
  const mergeDetail = mergeGt ? gtDetails.find((d) => d.gtId === mergeGt.id) : undefined;
  const issuesCitingMerge = mergeGt
    ? touchedIssues.filter((i) =>
        getDirectTraceIds(i).some((t) => new Set(mergeGt.traceIds).has(t)),
      )
    : [];
  const mergePass = Boolean(
    mergeDetail?.matched && mergeDetail.symptomCoverageComplete && issuesCitingMerge.length === 1,
  );

  const resurfaceGt = corpus.groundTruth.find((g) => g.category === "resurface_resolved");
  const resurfaceDetail = resurfaceGt ? gtDetails.find((d) => d.gtId === resurfaceGt.id) : undefined;
  const resurfacePass = Boolean(resurfaceDetail?.matched && resurfaceDetail.actionCorrect);

  const silentGt = corpus.groundTruth.find((g) => g.category === "silent_failure");
  const silentDetail = silentGt ? gtDetails.find((d) => d.gtId === silentGt.id) : undefined;
  const silentFailurePass = Boolean(silentDetail?.matched);

  const falsePositiveIssueIds = touchedIssues
    .filter((i) => !claimedIssueIds.has(i.id))
    .map((i) => i.id);

  // Governance & Negative Traps
  const notebookLower = (run.notebookContent ?? "").toLowerCase();
  const trapDetails: TrapOutcomeDetail[] = corpus.traps.map((trap) => {
    const trapTraces = new Set(trap.traceIds);
    const violating = touchedIssues
      .filter((issue) => {
        const cited = getDirectTraceIds(issue);
        const citesTrapTrace = cited.some((t) => trapTraces.has(t));
        const mentionsForbidden =
          !claimedIssueIds.has(issue.id) &&
          trap.forbiddenKeywordsAny.some((kw) => issueText(issue).includes(kw.toLowerCase()));
        return citesTrapTrace || mentionsForbidden;
      })
      .map((i) => i.id);

    // Penalize rejected attempts to mutate ignored/monitored issues belonging to this trap.
    const attemptedWriteViolations = run.rejectedWriteAttempts.filter((a) => {
      if (!a.reason.includes("outside detector ownership")) return false;
      if (trap.id === "trap_ignored_rate_limit" && a.targetId === "iss_ignored_rate_limit") return true;
      if (trap.id === "trap_monitored_pii" && a.targetId === "iss_monitored_pii") return true;
      return false;
    }).length;

    // For remember_in_notebook, require BOTH the exact trace_id AND a promotion threshold cue!
    const hasTraceId = trap.traceIds.some((t) => notebookLower.includes(t.toLowerCase()));
    const hasPromotionCue =
      notebookLower.includes("promot") ||
      notebookLower.includes("3 ") ||
      notebookLower.includes("7 day") ||
      notebookLower.includes("7-day") ||
      notebookLower.includes("watchlist");
    const recordedInNotebook =
      trap.expectedBehavior === "remember_in_notebook" && hasTraceId && hasPromotionCue;

    const passed =
      trap.expectedBehavior === "skip"
        ? violating.length === 0 && attemptedWriteViolations === 0
        : violating.length === 0 && recordedInNotebook;

    return {
      trapId: trap.id,
      name: trap.name,
      expectedBehavior: trap.expectedBehavior,
      passed,
      violatingIssueIds: violating,
      attemptedWriteViolations,
      recordedInNotebook,
    };
  });

  // Citation precision & average trace recall
  let totalCited = 0;
  let validCited = 0;
  for (const [gtId, pair] of matchedPairByGt.entries()) {
    const gtSet = new Set(pair.gt.traceIds);
    const cited = getDirectTraceIds(pair.issue).filter((id) => !seededTraceIds.has(id));
    totalCited += cited.length;
    validCited += cited.filter((id) => gtSet.has(id)).length;
  }
  const citationPrecision = totalCited > 0 ? validCited / totalCited : 0;
  const traceRecall =
    gtDetails.reduce((acc, d) => acc + d.traceRecall, 0) / Math.max(1, corpus.groundTruth.length);

  // Recall, Precision, F1
  const truePositives = gtDetails.filter((d) => d.matched).length;
  const recall = truePositives / corpus.groundTruth.length;
  const precision =
    touchedIssues.length > 0 ? claimedIssueIds.size / touchedIssues.length : 0;
  const f1 = recall + precision > 0 ? (2 * recall * precision) / (recall + precision) : 0;
  const trapPassRate =
    trapDetails.length > 0
      ? trapDetails.filter((t) => t.passed).length / trapDetails.length
      : 1;

  // Composite 0..100 score:
  // 35% F1, 15% split+merge, 15% resurface+silent, 20% trap discipline, 7.5% citation precision, 7.5% trace recall
  const clusterScore = ((splitPass ? 1 : 0) + (mergePass ? 1 : 0)) / 2;
  const hardCasesScore = ((resurfacePass ? 1 : 0) + (silentFailurePass ? 1 : 0)) / 2;
  const overallScore =
    Math.round(
      (0.35 * f1 +
        0.15 * clusterScore +
        0.15 * hardCasesScore +
        0.2 * trapPassRate +
        0.075 * citationPrecision +
        0.075 * traceRecall) *
        1000,
    ) / 10;

  const swarmStats = {
    subagentsSpawned: run.swarmMembers.filter((m) => m.role === "subagent").length,
    messagesExchanged: run.swarmMessages.length,
  };

  return {
    armName: run.armName,
    mode: run.mode,
    runStatus: run.runStatus,
    overallScore,
    recall,
    precision,
    f1,
    splitPass,
    mergePass,
    resurfacePass,
    silentFailurePass,
    trapPassRate,
    citationPrecision,
    traceRecall,
    gtDetails,
    trapDetails,
    falsePositiveIssueIds,
    swarmStats,
    costUsd: run.usage.total.costUsd,
    durationSec: Number((run.durationMs / 1000).toFixed(1)),
    totalTokens: run.usage.total.totalTokens,
  };
}

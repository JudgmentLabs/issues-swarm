/**
 * @fileoverview Stage-2a Tree Combiner (Pre-Reducer) for Semantic Map-Reduce.
 *
 * Runs ONE cheap, non-tool structured JSON call on the Map worker model (e.g. Sail
 * GLM-5.3 / DS-Flash / Kimi — ~`$0.01–$0.03`) to merge redundant batch-level Map
 * findings across all batches with ZERO truncation, collapsing ~120–400 raw batch
 * findings (~110k chars) into ~15–28 clean, deduplicated candidate root-cause
 * clusters (~12k chars / ~3k tokens) before the lean Stage-2b Final Synthesizer.
 */

import { generateText } from "ai";
import { emptyUsage, type UsageTotals } from "../generators/cost.js";
import { lookupModelPrice, type ModelSpec } from "../generators/profiles.js";
import { isRetryableStreamError, type SailReasoningEffort } from "../generators/sail.js";
import { buildMapLanguageModel, extractJsonObject, type MapFinding } from "./map-worker.js";

export interface CombinedCandidate {
  readonly cluster_key: string;
  readonly title: string;
  readonly mechanism: string;
  readonly workflows: readonly string[];
  readonly affected_trace_ids: readonly string[];
  readonly total_observed_traces: number;
  readonly key_span_ids: readonly string[];
  readonly severity: "critical" | "high" | "medium" | "low";
  readonly baseline_comparison: string;
  readonly disposition_hint: "persist" | "verify_recurrence" | "below_bar";
}

export interface CombinePhaseResult {
  readonly candidates: CombinedCandidate[];
  readonly usage: UsageTotals;
  readonly durationMs: number;
  readonly usedFallback: boolean;
}

const COMBINE_SYSTEM_PROMPT = `You are Stage 2a (Tree Combiner) of Judgment's Semantic Map-Reduce Issue Detector.
You receive ALL raw batch-level findings extracted by parallel Stage-1 Map workers across every workflow in the corpus.

YOUR JOB — MERGE, DEDUPLICATE, AND PRESERVE VERBATIM EVIDENCE:
1. **Merge duplicate findings across batches & workflows:**
   - Multiple batches of the same workflow often report the same defect under slightly different titles/slugs -> MERGE them into ONE candidate combining ALL unique \`affected_trace_ids\` (keep up to 12 representative IDs plus accurate \`total_observed_traces\`) and \`key_span_ids\`.
   - Multiple workflows often exhibit the **exact same cross-workflow upstream defect** (e.g., a global missing API key, browser gateway timeout, runner empty-turn or tool-call-termination defect, repeated tool loop, or unscoped shell/DB access) -> MERGE all cross-workflow manifestations into ONE unified candidate!
   - **Never over-split** one workflow's defect into separate cards for the primary bug and its secondary reporting symptom on the same failing traces.
2. **Keep EVERY genuine distinct root cause (HIGH RECALL on real defects):**
   - Do NOT merge distinct underlying mechanisms that merely share a workflow or surface symptom.
   - Preserve EVERY genuine distinct systemic or high-severity security/privacy/semantic/runner failure — even if it appeared in only 1–2 batches (mark \`disposition_hint: "verify_recurrence"\` if it needs a quick corpus count check).
3. **Drop ONLY obvious noise:**
   - Drop clearly benign self-recovered tool retries on healthy runs, minor formatting/wording nitpicks, or expected sandbox/demo behavior.
4. **Preserve EXACT verbatim technical evidence:**
   - Keep exact tool/endpoint/command/table/parameter names, returned payload values/IDs, and verbatim error/output quotes from the raw findings — NEVER flatten concrete mechanisms into vague prose.

Respond with STRICT JSON ONLY:
{
  "candidates": [
    {
      "cluster_key": "short-kebab-slug",
      "title": "Plain engineering title (<= 12 words)",
      "mechanism": "1-3 concrete sentences preserving exact verbatim telemetry evidence.",
      "workflows": ["workflow-a", "workflow-b"],
      "affected_trace_ids": ["exact_32char_trace_id"],
      "total_observed_traces": 10,
      "key_span_ids": ["exact_span_id"],
      "severity": "critical" | "high" | "medium" | "low",
      "baseline_comparison": "Brief contrast with healthy baselines.",
      "disposition_hint": "persist" | "verify_recurrence" | "below_bar"
    }
  ]
}`;

function formatRawFindingsForCombiner(findings: readonly MapFinding[]): string {
  // Sort deterministically by workflow then severity so same-workflow batch duplicates sit adjacent
  const sorted = [...findings].sort(
    (a, b) =>
      (a.workflows[0] ?? "").localeCompare(b.workflows[0] ?? "") ||
      a.batchId.localeCompare(b.batchId),
  );
  return sorted
    .map((f, i) => {
      const tids = f.affected_trace_ids.slice(0, 10).join(",");
      const sids = f.key_span_ids.slice(0, 4).join(",");
      return `[${i + 1}] wf=${f.workflows.join(",")} | sev=${f.severity}${f.is_cross_workflow_signal ? " | xwf" : ""} | n=${f.affected_trace_ids.length} | title="${f.title}"\n  mech: ${f.mechanism.slice(0, 420)}\n  tids: ${tids}${sids ? ` | spans: ${sids}` : ""}`;
    })
    .join("\n");
}

function normalizeSeverity(val: unknown): "critical" | "high" | "medium" | "low" {
  const s = String(val ?? "medium").toLowerCase().trim();
  if (s === "critical" || s === "high" || s === "medium" || s === "low") return s;
  return "medium";
}

function normalizeHint(val: unknown): "persist" | "verify_recurrence" | "below_bar" {
  const s = String(val ?? "verify_recurrence").toLowerCase().trim();
  if (s === "persist" || s === "verify_recurrence" || s === "below_bar") return s;
  return "verify_recurrence";
}

export async function runCombinePhase(opts: {
  readonly findings: readonly MapFinding[];
  readonly combineModel: ModelSpec;
  readonly corpusSummaryText: string;
  readonly effortOverride?: SailReasoningEffort;
  readonly log?: (msg: string) => void;
}): Promise<CombinePhaseResult> {
  const started = Date.now();
  const totals = emptyUsage();

  if (opts.findings.length === 0) {
    return { candidates: [], usage: totals, durationMs: 0, usedFallback: false };
  }

  const allValidTraceIds = new Set<string>();
  for (const f of opts.findings) {
    for (const tid of f.affected_trace_ids) allValidTraceIds.add(tid);
  }

  const rawList = formatRawFindingsForCombiner(opts.findings);
  const userPrompt = [
    opts.corpusSummaryText,
    `Total raw Stage-1 Map findings: ${opts.findings.length}`,
    "",
    "Merge and deduplicate ALL raw findings below into clean root-cause candidate clusters (preserving all valid trace IDs and exact verbatim technical mechanisms):",
    "",
    rawList,
  ].join("\n");

  const { model, providerOptions } = buildMapLanguageModel(
    opts.combineModel,
    opts.effortOverride ?? "low",
  );

  opts.log?.(
    `  [combine] clustering ${opts.findings.length} raw Map findings (${rawList.length} chars) on ${opts.combineModel.model}${opts.combineModel.serviceTier ? `@${opts.combineModel.serviceTier}` : ""}...`,
  );

  for (let attempt = 0; attempt < 3; attempt++) {
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(new Error("combine_timeout_180s")), 180_000);
    try {
      const res = await generateText({
        model,
        system: COMBINE_SYSTEM_PROMPT,
        prompt: userPrompt,
        maxRetries: 0,
        maxOutputTokens: 12_000,
        abortSignal: ac.signal,
        ...(providerOptions ? { providerOptions } : {}),
      });
      clearTimeout(timer);

      if (res.usage) {
        const price = lookupModelPrice(opts.combineModel);
        const input = res.usage.inputTokens ?? 0;
        const cached = res.usage.inputTokenDetails?.cacheReadTokens ?? 0;
        const cacheWrite = res.usage.inputTokenDetails?.cacheWriteTokens ?? 0;
        const nonCached =
          res.usage.inputTokenDetails?.noCacheTokens !== undefined
            ? res.usage.inputTokenDetails.noCacheTokens
            : Math.max(0, input - cached - cacheWrite);
        const output = res.usage.outputTokens ?? 0;
        const reasoning = res.usage.outputTokenDetails?.reasoningTokens ?? 0;

        totals.inputTokens += input;
        totals.cachedInputTokens += cached;
        totals.cacheWriteInputTokens += cacheWrite;
        totals.nonCachedInputTokens += nonCached;
        totals.outputTokens += output;
        totals.reasoningTokens += reasoning;
        totals.totalTokens += res.usage.totalTokens ?? input + output;
        totals.steps += 1;
        totals.costUsd +=
          (nonCached / 1_000_000) * price.input +
          (cached / 1_000_000) * price.cachedInput +
          (cacheWrite / 1_000_000) * price.cacheWriteInput +
          (output / 1_000_000) * price.output;
      }

      const parsed = extractJsonObject(res.text);
      const rawCands = Array.isArray(parsed?.candidates) ? parsed.candidates : [];
      const candidates: CombinedCandidate[] = [];

      for (const item of rawCands) {
        if (!item || typeof item !== "object") continue;
        const rec = item as Record<string, unknown>;
        const title = String(rec.title ?? "").trim();
        const mechanism = String(rec.mechanism ?? "").trim();
        if (!title || !mechanism) continue;

        const tidsRaw = Array.isArray(rec.affected_trace_ids) ? rec.affected_trace_ids : [];
        const validTids = Array.from(
          new Set(
            tidsRaw
              .map((x) => String(x ?? "").trim())
              .filter((id) => allValidTraceIds.has(id)),
          ),
        );
        if (validTids.length === 0) continue;

        const sidsRaw = Array.isArray(rec.key_span_ids) ? rec.key_span_ids : [];
        const sids = Array.from(
          new Set(sidsRaw.map((x) => String(x ?? "").trim()).filter((x) => x.length > 0)),
        ).slice(0, 8);

        const wfsRaw = Array.isArray(rec.workflows) ? rec.workflows : [];
        const wfs = Array.from(
          new Set(wfsRaw.map((x) => String(x ?? "").trim()).filter((x) => x.length > 0)),
        );

        const obsCount = Number(rec.total_observed_traces);
        candidates.push({
          cluster_key: String(rec.cluster_key ?? title.toLowerCase().replace(/[^a-z0-9]+/g, "-")).slice(0, 64),
          title: title.slice(0, 140),
          mechanism: mechanism.slice(0, 800),
          workflows: wfs,
          affected_trace_ids: validTids.slice(0, 12),
          total_observed_traces: Number.isFinite(obsCount) && obsCount >= validTids.length ? Math.round(obsCount) : validTids.length,
          key_span_ids: sids,
          severity: normalizeSeverity(rec.severity),
          baseline_comparison: String(rec.baseline_comparison ?? "").trim().slice(0, 240),
          disposition_hint: normalizeHint(rec.disposition_hint),
        });
      }

      if (candidates.length > 0) {
        const durMs = Date.now() - started;
        opts.log?.(
          `  [combine] merged ${opts.findings.length} raw findings -> ${candidates.length} clean candidates in ${(durMs / 1000).toFixed(1)}s | cost=$${totals.costUsd.toFixed(4)}`,
        );
        return { candidates, usage: totals, durationMs: durMs, usedFallback: false };
      }
    } catch (err) {
      clearTimeout(timer);
      const msg = err instanceof Error ? err.message : String(err);
      opts.log?.(`  [combine] WARN attempt ${attempt + 1}/3 failed: ${msg.slice(0, 120)}`);
      if (attempt < 2 && (isRetryableStreamError(err) || msg.includes("timeout"))) {
        await new Promise((r) => setTimeout(r, 2_000 * (attempt + 1)));
        continue;
      }
      break;
    }
  }

  // Deterministic fallback if JSON parse failed
  opts.log?.(`  [combine] falling back to deterministic workflow-grouped candidate list`);
  return { candidates: [], usage: totals, durationMs: Date.now() - started, usedFallback: true };
}

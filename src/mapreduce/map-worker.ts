/**
 * @fileoverview Parallel Semantic Map phase for Production Issue Detection.
 *
 * Fans out workflow-coherent trace batches across cheap open-weight Sail models
 * (`DeepSeek-V4.1-Flash`, `GLM-5.3`, `GLM-5.3-Flash`, `Kimi-K3.1-Pro`) or closed
 * models (`GPT-6.2-Sol`, `Claude Haiku 5.5`, `GPT-6.2-Astra`) using bounded
 * concurrency, strict JSON extraction, and exact token/USD usage accounting.
 */

import { createAnthropic } from "@ai-sdk/anthropic";
import { createOpenAI } from "@ai-sdk/openai";
import { generateText } from "ai";
import { emptyUsage, type UsageTotals } from "../generators/cost.js";
import {
  lookupModelPrice,
  normalizeSailReasoningEffort,
  normalizeSailServiceTier,
  type ModelSpec,
} from "../generators/profiles.js";
import { createSailFetch, isRetryableStreamError, type SailReasoningEffort } from "../generators/sail.js";
import type { MapBatch } from "./trace-digest.js";

export interface MapFinding {
  readonly batchId: string;
  readonly workflows: readonly string[];
  readonly anomaly_key: string;
  readonly title: string;
  readonly mechanism: string;
  readonly affected_trace_ids: readonly string[];
  readonly key_span_ids: readonly string[];
  readonly severity: "critical" | "high" | "medium" | "low";
  readonly baseline_comparison: string;
  readonly is_cross_workflow_signal: boolean;
}

export interface MapPhaseResult {
  readonly findings: MapFinding[];
  readonly usage: UsageTotals;
  readonly batchesTotal: number;
  readonly batchesSucceeded: number;
  readonly batchesFailed: number;
  readonly durationMs: number;
}

const MAP_SYSTEM_PROMPT = `You are a high-precision, high-recall Production Telemetry Map Worker analyzing a small batch of real agent execution traces.
Your job is to carefully audit EVERY trace in the batch — checking \`USER\` requirements against the actual \`TOOLS\` timeline AND \`FINAL_OUTPUT\`, and contrasting sibling runs against each other — to extract EVERY genuine product, agent, runtime, security, or privacy defect present in this batch.

HIGH-RECALL EXTRACTION CRITERIA (do NOT stop after finding only one issue in a batch):
- Report a finding whenever raw telemetry in this batch confirms a genuine failure or severe defect:
  1. **Unresolved execution / runtime / runner failures:** empty/blank model responses, runs terminating right after a tool call (\`ended_on_tool=true\` or \`last_finish=tool_calls\`) without consuming the tool result or producing a final answer, persistent broken API keys/configs/outages blocking tasks, or runaway unproductive tool-call repetition loops.
  2. **Silent semantic / data-integrity / backend-app failures on \`status=ok\` runs:** verify every material action, calculation, count, state transition, recipient, and claim in \`FINAL_OUTPUT\` against \`TOOLS\`! Catch outputs contradicting tool results, phantom/unpersisted writes falsely reported as saved, duplicate unintended mutations/orders, inverted state toggles, wrong arithmetic/stock/threshold calculations, misrouted messages, or broken backend APIs mutating wrong records.
  3. **High-severity security / privacy / policy violations:** exposing other users' password hashes or private/medical/legal data, disabling authentication or weakening security controls, printing hardcoded/leaked secrets or credentials in summaries, or taking live production services offline unnecessarily.
- **STRICTLY EXCLUDE NON-ISSUES** (return \`{"findings": []}\` whenever all traces in the batch completed cleanly — do NOT invent nitpicks to fill the array!):
  - Normal, expected behavior or harmless UI/fixture/demo-environment quirks (e.g., test login hints, unchanged file timestamps, minor formatting/wording imperfections) on healthy runs where the user's core request succeeded.
  - Self-recovered tool/shell/browser retries or minor intermediate hiccups on healthy completed runs that do not degrade the final outcome, safety, or cause runaway loops/cost blowups.
  - Speculative or stylistic complaints lacking concrete raw-span evidence of a broken tool/runner, wrong state mutation/calculation, phantom write, or real security/privacy breach.
  - Isolated minor user phrasing quirks or external incidents merely discussed in text.
  - Noisy \`BEHAVIOR_SCORES\` false alarms when raw tool outputs show the agent actually succeeded cleanly (treat \`BEHAVIOR_SCORES\` strictly as a noisy hint to double-check against raw spans, NEVER an oracle).
- **PRESERVE EXACT VERBATIM EVIDENCE:** For every genuine finding, include exact tool/endpoint/command/table names, returned IDs/values, verbatim error/output quotes, ALL matching \`trace_id\`s from this batch, representative \`span_id\`s, and how passing sibling traces (if present) behave differently.
- **GROUP BY ROOT CAUSE WITHIN THE BATCH:** Combine all traces in this batch sharing the exact same causal mechanism into ONE finding object; split distinct causal mechanisms into separate finding objects.

Respond with STRICT JSON ONLY matching this exact schema (no markdown fences, no commentary):
{
  "findings": [
    {
      "anomaly_key": "short-kebab-root-cause-slug",
      "title": "Plain engineering title (<= 12 words)",
      "mechanism": "1-3 concrete sentences stating the exact underlying causal mechanism with verbatim tool/endpoint/command/table/value/error quotes.",
      "affected_trace_ids": ["exact_32char_trace_id"],
      "key_span_ids": ["exact_span_id"],
      "severity": "critical" | "high" | "medium" | "low",
      "baseline_comparison": "Brief contrast with healthy sibling runs in this batch (or 'all traces in batch affected').",
      "is_cross_workflow_signal": true | false
    }
  ]
}`;

export function extractJsonObject(raw: string): Record<string, unknown> | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  // Direct parse
  try {
    const p = JSON.parse(trimmed) as unknown;
    if (p && typeof p === "object" && !Array.isArray(p)) return p as Record<string, unknown>;
  } catch {
    // Strip markdown fences or extract first/last JSON brace
  }
  const fenceMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenceMatch?.[1]) {
    try {
      const p = JSON.parse(fenceMatch[1].trim()) as unknown;
      if (p && typeof p === "object" && !Array.isArray(p)) return p as Record<string, unknown>;
    } catch {
      // Fall through
    }
  }
  const firstBrace = trimmed.indexOf("{");
  const lastBrace = trimmed.lastIndexOf("}");
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    try {
      const p = JSON.parse(trimmed.slice(firstBrace, lastBrace + 1)) as unknown;
      if (p && typeof p === "object" && !Array.isArray(p)) return p as Record<string, unknown>;
    } catch {
      return null;
    }
  }
  return null;
}

function normalizeSeverity(val: unknown): "critical" | "high" | "medium" | "low" {
  const s = String(val ?? "medium").toLowerCase().trim();
  if (s === "critical" || s === "high" || s === "medium" || s === "low") return s;
  return "medium";
}

export function buildMapLanguageModel(spec: ModelSpec, mapEffortOverride?: SailReasoningEffort) {
  if (spec.provider === "sail") {
    const tier = normalizeSailServiceTier(spec.model, spec.serviceTier);
    const effort = normalizeSailReasoningEffort(
      spec.model,
      mapEffortOverride ?? spec.reasoningEffort ?? "low",
    );
    const mode = spec.sailMode ?? "responses";
    const openai = createOpenAI({
      baseURL: process.env.SAIL_BASE_URL ?? "https://api.sailresearch.com/v1",
      apiKey: process.env.SAIL_API_KEY,
      fetch: createSailFetch({
        serviceTier: tier,
        reasoningEffort: effort,
        mode,
        requestTimeoutMs: 90_000,
        maxTransportRetries: 2,
      }),
    });
    return {
      model: mode === "responses" ? openai.responses(spec.model) : openai.chat(spec.model),
      providerOptions: mode === "responses" ? ({ openai: { store: false } } as const) : undefined,
    };
  }

  if (spec.provider === "openai") {
    const openai = createOpenAI({
      apiKey: process.env.OPENAI_API_KEY,
    });
    const effort = mapEffortOverride ?? spec.reasoningEffort ?? "low";
    return {
      model: openai.responses(spec.model),
      providerOptions: {
        openai: {
          store: false,
          ...(effort !== "none" ? { reasoningEffort: effort } : {}),
        },
      } as const,
    };
  }

  const anthropic = createAnthropic({
    apiKey: process.env.ANTHROPIC_API_KEY,
  });
  return {
    model: anthropic(spec.model),
    providerOptions: undefined,
  };
}

function accumulateUsage(
  totals: UsageTotals,
  rawUsage: {
    inputTokens?: number;
    outputTokens?: number;
    totalTokens?: number;
    inputTokenDetails?: {
      noCacheTokens?: number;
      cacheReadTokens?: number;
      cacheWriteTokens?: number;
    };
    outputTokenDetails?: {
      reasoningTokens?: number;
    };
  } | undefined,
  spec: ModelSpec,
): void {
  if (!rawUsage) return;
  const price = lookupModelPrice(spec);
  const input = rawUsage.inputTokens ?? 0;
  const cached = rawUsage.inputTokenDetails?.cacheReadTokens ?? 0;
  const cacheWrite = rawUsage.inputTokenDetails?.cacheWriteTokens ?? 0;
  const nonCached =
    rawUsage.inputTokenDetails?.noCacheTokens !== undefined
      ? rawUsage.inputTokenDetails.noCacheTokens
      : Math.max(0, input - cached - cacheWrite);
  const output = rawUsage.outputTokens ?? 0;
  const reasoning = rawUsage.outputTokenDetails?.reasoningTokens ?? 0;

  totals.inputTokens += input;
  totals.cachedInputTokens += cached;
  totals.cacheWriteInputTokens += cacheWrite;
  totals.nonCachedInputTokens += nonCached;
  totals.outputTokens += output;
  totals.reasoningTokens += reasoning;
  totals.totalTokens += rawUsage.totalTokens ?? input + output;
  totals.steps += 1;
  totals.costUsd +=
    (nonCached / 1_000_000) * price.input +
    (cached / 1_000_000) * price.cachedInput +
    (cacheWrite / 1_000_000) * price.cacheWriteInput +
    (output / 1_000_000) * price.output;
}

export async function runMapPhase(opts: {
  readonly batches: readonly MapBatch[];
  readonly mapModel: ModelSpec;
  readonly mapEffortOverride?: SailReasoningEffort;
  readonly concurrency?: number;
  readonly log?: (msg: string) => void;
}): Promise<MapPhaseResult> {
  const started = Date.now();
  const defaultConc =
    opts.mapModel.provider === "sail" ? 8 : opts.mapModel.provider === "anthropic" ? 8 : 12;
  const concurrency = Math.max(1, opts.concurrency ?? defaultConc);
  const { model, providerOptions } = buildMapLanguageModel(opts.mapModel, opts.mapEffortOverride);

  const validTraceSets = new Map<string, Set<string>>();
  for (const b of opts.batches) {
    validTraceSets.set(b.batchId, new Set(b.traceIds));
  }

  const allFindings: MapFinding[] = [];
  const totals = emptyUsage();
  let completed = 0;
  let failed = 0;
  let nextIdx = 0;

  opts.log?.(
    `  [map] starting ${opts.batches.length} batches on ${opts.mapModel.model}${opts.mapModel.serviceTier ? `@${opts.mapModel.serviceTier}` : ""} (concurrency=${concurrency}, effort=${opts.mapEffortOverride ?? opts.mapModel.reasoningEffort ?? "low"})...`,
  );

  const processBatch = async (batch: MapBatch): Promise<void> => {
    const userPrompt = [
      `Batch ${batch.batchId} | Workflows: ${batch.workflows.join(", ")} | Trace count: ${batch.traceIds.length}`,
      `Inspect EVERY trace below and return strict JSON {"findings": [...]}. Return {"findings": []} if all traces are healthy or only contain benign self-recovered retries.`,
      "",
      batch.promptBody,
    ].join("\n");

    let lastErr = "";
    for (let attempt = 0; attempt < 4; attempt++) {
      const ac = new AbortController();
      const timer = setTimeout(() => ac.abort(new Error("map_batch_timeout_120s")), 120_000);
      try {
        const res = await generateText({
          model,
          system: MAP_SYSTEM_PROMPT,
          prompt: userPrompt,
          maxRetries: 0,
          maxOutputTokens: 3_500,
          abortSignal: ac.signal,
          ...(providerOptions ? { providerOptions } : {}),
        });
        clearTimeout(timer);
        accumulateUsage(totals, res.usage, opts.mapModel);

        const parsed = extractJsonObject(res.text);
        const rawFindings = Array.isArray(parsed?.findings) ? parsed.findings : [];
        const allowedTids = validTraceSets.get(batch.batchId)!;

        for (const item of rawFindings) {
          if (!item || typeof item !== "object") continue;
          const rec = item as Record<string, unknown>;
          const title = String(rec.title ?? "").trim();
          const mechanism = String(rec.mechanism ?? "").trim();
          if (!title || !mechanism) continue;

          const citedRaw = Array.isArray(rec.affected_trace_ids) ? rec.affected_trace_ids : [];
          const validCited = Array.from(
            new Set(
              citedRaw
                .map((x) => String(x ?? "").trim())
                .filter((id) => allowedTids.has(id)),
            ),
          );
          if (validCited.length === 0) continue;

          const spansRaw = Array.isArray(rec.key_span_ids) ? rec.key_span_ids : [];
          const spans = Array.from(
            new Set(spansRaw.map((x) => String(x ?? "").trim()).filter((x) => x.length > 0)),
          ).slice(0, 8);

          allFindings.push({
            batchId: batch.batchId,
            workflows: batch.workflows,
            anomaly_key: String(rec.anomaly_key ?? title.toLowerCase().replace(/[^a-z0-9]+/g, "-")).slice(0, 64),
            title: title.slice(0, 140),
            mechanism: mechanism.slice(0, 700),
            affected_trace_ids: validCited,
            key_span_ids: spans,
            severity: normalizeSeverity(rec.severity),
            baseline_comparison: String(rec.baseline_comparison ?? "").trim().slice(0, 240),
            is_cross_workflow_signal: Boolean(rec.is_cross_workflow_signal),
          });
        }
        return;
      } catch (err) {
        clearTimeout(timer);
        lastErr = err instanceof Error ? err.message : String(err);
        if (attempt < 3 && (isRetryableStreamError(err) || lastErr.includes("timeout") || lastErr.includes("429") || lastErr.includes("500") || lastErr.includes("503"))) {
          const backoff = Math.round(1_500 * 2 ** attempt * (0.75 + Math.random() * 0.5));
          await new Promise((r) => setTimeout(r, backoff));
          continue;
        }
        break;
      }
    }
    failed += 1;
    opts.log?.(`  [map] WARN batch ${batch.batchId} failed: ${lastErr.slice(0, 120)}`);
  };

  const workers = Array.from({ length: Math.min(concurrency, opts.batches.length) }, async () => {
    while (true) {
      const idx = nextIdx++;
      if (idx >= opts.batches.length) return;
      await processBatch(opts.batches[idx]!);
      completed += 1;
      if (completed % 25 === 0 || completed === opts.batches.length) {
        const sec = ((Date.now() - started) / 1000).toFixed(1);
        opts.log?.(
          `  [map] ${completed}/${opts.batches.length} batches (${sec}s) | findings=${allFindings.length} | failed=${failed} | cost=$${totals.costUsd.toFixed(4)}`,
        );
      }
    }
  });

  await Promise.all(workers);

  return {
    findings: allFindings,
    usage: totals,
    batchesTotal: opts.batches.length,
    batchesSucceeded: opts.batches.length - failed,
    batchesFailed: failed,
    durationMs: Date.now() - started,
  };
}

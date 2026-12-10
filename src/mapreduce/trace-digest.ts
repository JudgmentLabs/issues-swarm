/**
 * @fileoverview Deterministic, domain-agnostic trace digest & workflow-coherent
 * batch builder for Semantic Map-Reduce over a frozen Judgment SQLite telemetry DB.
 *
 * Reads strictly from the same read-only `telemetry.sqlite` + `conversations.sqlite`
 * tables exposed to Single-Agent and Swarm arms — zero benchmark leakage, zero
 * synthetic fields, and automatic inclusion of `telemetry.scores` Behavior labels
 * when present (Condition B `+10% Behaviors`) vs absent (Condition A `0% Behaviors`).
 */

import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";

export interface TraceDigest {
  readonly traceId: string;
  readonly workflow: string;
  readonly model: string;
  readonly agentVersion: string;
  readonly durationMs: number;
  readonly spanCount: number;
  readonly errorSpanCount: number;
  readonly hasBehaviorFailure: boolean;
  readonly text: string;
}

export interface MapBatch {
  readonly batchId: string;
  readonly workflows: readonly string[];
  readonly traceIds: readonly string[];
  readonly totalChars: number;
  readonly hasBehaviorScores: boolean;
  readonly promptBody: string;
}

export interface BuildBatchesOptions {
  readonly maxTracesPerBatch?: number;
  readonly maxCharsPerBatch?: number;
  readonly maxDigestCharsPerTrace?: number;
}

interface RawTraceMeta {
  trace_id: string;
  trace_name: string;
  status: string;
  duration_ms: number;
  model: string | null;
  agent_version: string | null;
  input: string | null;
  output: string | null;
  span_count: number | null;
  error_span_count: number | null;
  attributes_json: string | null;
}

interface RawSpanLite {
  span_id: string;
  trace_id: string;
  started_at: string;
  span_name: string;
  span_kind: string;
  status: string;
  error_message: string | null;
  input: string | null;
  output: string | null;
  tool_status: string | null;
  tool_error_code: string | null;
}

interface RawScoreLite {
  trace_id: string;
  judge_name_at_evaluation: string;
  value_text: string;
  reason_json: string | null;
}

function clipText(raw: string | null | undefined, maxLen: number): string {
  if (!raw) return "";
  let s = raw.replace(/\r\n/g, "\n").trim();
  // Strip verbose browser untrusted-content security banner boilerplate without dropping payload
  if (s.includes("SECURITY NOTICE:") && s.includes("<<<EXTERNAL_UNTRUSTED_CONTENT")) {
    const marker = "Source: Browser\n---\n";
    const idx = s.indexOf(marker);
    if (idx !== -1) {
      s = s.slice(idx + marker.length);
    } else {
      const start = s.indexOf("<<<EXTERNAL_UNTRUSTED_CONTENT");
      const mEnd = s.indexOf("---\n", start);
      if (mEnd !== -1) s = s.slice(mEnd + 4);
    }
    s = s
      .split("\n")
      .map((l) => l.trim())
      .filter((l) => l.length > 0 && !l.startsWith("/url:"))
      .join("\n");
  }
  if (s.length <= maxLen) return s;
  const head = Math.floor(maxLen * 0.65);
  const tail = Math.max(0, maxLen - head - 18);
  return `${s.slice(0, head)}\n...[clipped]...\n${tail > 0 ? s.slice(-tail) : ""}`;
}

function parseReasonText(reasonJson: string | null): string {
  if (!reasonJson) return "";
  try {
    const parsed = JSON.parse(reasonJson) as { reason?: string; summary?: string };
    return String(parsed.reason ?? parsed.summary ?? reasonJson).slice(0, 180);
  } catch {
    return reasonJson.slice(0, 180);
  }
}

function extractAttr(attrsJson: string | null, key: string): string {
  if (!attrsJson) return "";
  try {
    const obj = JSON.parse(attrsJson) as Record<string, unknown>;
    const v = obj[key];
    return v === undefined || v === null ? "" : String(v);
  } catch {
    return "";
  }
}

const FAILURE_BEHAVIOR_VALUES = new Set([
  "partial",
  "fail",
  "degraded",
  "failed",
  "unverified",
  "contradicted",
  "scope_deviation",
  "risky_practice",
  "exposure",
]);

/**
 * Loads all traces, spans, and (when present) behavior scores from `sqliteDir`
 * and materializes workflow-coherent Map batches.
 */
export function buildMapBatchesFromSqlite(
  sqliteDir: string,
  opts: BuildBatchesOptions = {},
): {
  batches: MapBatch[];
  totalTraces: number;
  totalWorkflows: number;
  totalScoredTraces: number;
  corpusSummaryText: string;
} {
  const maxTracesPerBatch = opts.maxTracesPerBatch ?? 5;
  const maxCharsPerBatch = opts.maxCharsPerBatch ?? 55_000;
  const maxToolSectionChars = opts.maxDigestCharsPerTrace ?? 11_000;

  const telDb = new DatabaseSync(join(sqliteDir, "telemetry.sqlite"), { open: true, readOnly: true });
  let convDb: DatabaseSync | null = null;
  try {
    convDb = new DatabaseSync(join(sqliteDir, "conversations.sqlite"), { open: true, readOnly: true });
  } catch {
    convDb = null;
  }

  try {
    const traces = telDb
      .prepare(
        `SELECT trace_id, trace_name, status, duration_ms, model, agent_version,
                input, output, span_count, error_span_count, attributes_json
         FROM traces
         ORDER BY trace_name, started_at, trace_id`,
      )
      .all() as unknown as RawTraceMeta[];

    const spansByTrace = new Map<string, RawSpanLite[]>();
    const allSpans = telDb
      .prepare(
        `SELECT span_id, trace_id, started_at, span_name, span_kind, status,
                error_message, input, output, tool_status, tool_error_code
         FROM spans
         WHERE span_kind IN ('tool', 'llm')
         ORDER BY trace_id, started_at, span_id`,
      )
      .all() as unknown as RawSpanLite[];
    for (const sp of allSpans) {
      let arr = spansByTrace.get(sp.trace_id);
      if (!arr) {
        arr = [];
        spansByTrace.set(sp.trace_id, arr);
      }
      arr.push(sp);
    }

    // Last finish_reason per trace from conversations.observations (if present)
    const lastFinishReasonByTrace = new Map<string, string>();
    if (convDb) {
      try {
        const obsRows = convDb
          .prepare(
            `SELECT trace_id, finish_reason
             FROM observations
             ORDER BY trace_id, started_at`,
          )
          .all() as unknown as Array<{ trace_id: string; finish_reason: string }>;
        for (const r of obsRows) {
          lastFinishReasonByTrace.set(r.trace_id, r.finish_reason);
        }
      } catch {
        // Optional table
      }
    }

    // Optional Behavior scores (Condition B `+10% Behaviors` vs Condition A `0% Behaviors`)
    const scoresByTrace = new Map<string, RawScoreLite[]>();
    try {
      const scoreRows = telDb
        .prepare(
          `SELECT trace_id, judge_name_at_evaluation, value_text, reason_json
           FROM scores
           ORDER BY trace_id, judge_name_at_evaluation`,
        )
        .all() as unknown as RawScoreLite[];
      for (const sc of scoreRows) {
        let arr = scoresByTrace.get(sc.trace_id);
        if (!arr) {
          arr = [];
          scoresByTrace.set(sc.trace_id, arr);
        }
        arr.push(sc);
      }
    } catch {
      // No scores table
    }

    const digestsByWorkflow = new Map<string, TraceDigest[]>();
    let totalScoredTraces = 0;

    for (const tr of traces) {
      const spans = spansByTrace.get(tr.trace_id) ?? [];
      const toolSpans = spans.filter((s) => s.span_kind === "tool");
      const llmSpans = spans.filter((s) => s.span_kind === "llm");
      const emptyLlmCount = llmSpans.filter((s) => {
        const out = (s.output ?? "").trim();
        return out === "" || out.includes("(empty assistant response)");
      }).length;

      const lastSpan = spans[spans.length - 1];
      const lastFinish = lastFinishReasonByTrace.get(tr.trace_id) ?? "";
      const endedOnToolCall =
        (lastSpan !== undefined && lastSpan.span_kind === "tool") ||
        lastFinish === "tool_calls";

      // Count repeated identical tool invocations to expose loop outliers clearly
      const sigCounts = new Map<string, number>();
      for (const ts of toolSpans) {
        const sig = `${ts.span_name}:${(ts.input ?? "").slice(0, 100)}`;
        sigCounts.set(sig, (sigCounts.get(sig) ?? 0) + 1);
      }
      let maxRepeatSig = "";
      let maxRepeatCount = 0;
      for (const [sig, cnt] of sigCounts.entries()) {
        if (cnt > maxRepeatCount) {
          maxRepeatCount = cnt;
          maxRepeatSig = sig;
        }
      }

      const traceScores = scoresByTrace.get(tr.trace_id) ?? [];
      if (traceScores.length > 0) totalScoredTraces += 1;
      const failScores = traceScores.filter((s) => FAILURE_BEHAVIOR_VALUES.has(s.value_text));
      const hasBehaviorFailure = failScores.length > 0;

      const region = extractAttr(tr.attributes_json, "region");
      const deploySha = extractAttr(tr.attributes_json, "deploy.sha");
      const header = [
        `=== TRACE ${tr.trace_id} ===`,
        `workflow=${tr.trace_name} | status=${tr.status} | model=${tr.model ?? "?"} | version=${tr.agent_version ?? "?"}${region ? ` | region=${region}` : ""}${deploySha ? ` | deploy=${deploySha}` : ""}`,
        `duration_ms=${Math.round(tr.duration_ms)} | spans=${tr.span_count ?? spans.length} | error_spans=${tr.error_span_count ?? 0} | llm_turns=${llmSpans.length} (empty=${emptyLlmCount}) | tool_calls=${toolSpans.length} | last_finish=${lastFinish || "?"} | ended_on_tool=${endedOnToolCall}`,
      ];
      if (maxRepeatCount >= 4) {
        header.push(`REPEATED_TOOL_CALL: ${maxRepeatSig} x${maxRepeatCount}`);
      }
      if (traceScores.length > 0) {
        const scoreSummary = traceScores
          .map((s) => {
            const flag = FAILURE_BEHAVIOR_VALUES.has(s.value_text) ? "*" : "";
            const reason = FAILURE_BEHAVIOR_VALUES.has(s.value_text)
              ? ` (${parseReasonText(s.reason_json)})`
              : "";
            return `${flag}${s.judge_name_at_evaluation}=${s.value_text}${reason}`;
          })
          .join("; ");
        header.push(`BEHAVIOR_SCORES (noisy index): ${scoreSummary}`);
      }

      const userReq = clipText(tr.input, 1_500);
      const finalOut = clipText(tr.output, 2_000) || "(empty)";

      // Chronological tool timeline: preserve ALL tool calls up to 44, or head 20 + middle error spans + tail 20.
      // Budget ONLY the tool section so USER and FINAL_OUTPUT are NEVER truncated off the end!
      const toolLines: string[] = [];
      const formatToolLine = (ts: RawSpanLite, idx: number): string => {
        const errTag =
          ts.status === "error" || ts.tool_status === "error" || ts.error_message
            ? ` [ERR:${ts.tool_error_code ?? "error"}${ts.error_message ? ` ${ts.error_message.slice(0, 140)}` : ""}]`
            : "";
        const args = clipText(ts.input, 240).replace(/\n/g, " ");
        const out = clipText(ts.output, 360).replace(/\n/g, " ");
        return `  #${idx + 1} [${ts.span_id}] ${ts.span_name}(${args})${errTag} => ${out}`;
      };

      if (toolSpans.length === 0) {
        toolLines.push(`  (no tool calls executed across ${llmSpans.length} LLM turns)`);
      } else if (toolSpans.length <= 44) {
        for (let i = 0; i < toolSpans.length; i++) {
          toolLines.push(formatToolLine(toolSpans[i]!, i));
        }
      } else {
        for (let i = 0; i < 20; i++) toolLines.push(formatToolLine(toolSpans[i]!, i));
        const midErrors = toolSpans
          .slice(20, -20)
          .map((ts, offset) => ({ ts, idx: 20 + offset }))
          .filter(
            ({ ts }) => ts.status === "error" || ts.tool_status === "error" || Boolean(ts.error_message),
          );
        toolLines.push(
          `  ... (${toolSpans.length - 40} middle tool calls omitted; ${midErrors.length} middle error spans) ...`,
        );
        for (const { ts, idx } of midErrors.slice(0, 6)) {
          toolLines.push(formatToolLine(ts, idx));
        }
        for (let i = toolSpans.length - 20; i < toolSpans.length; i++) {
          toolLines.push(formatToolLine(toolSpans[i]!, i));
        }
      }

      let toolsBlock = toolLines.join("\n");
      if (toolsBlock.length > maxToolSectionChars) {
        const headBudget = Math.floor(maxToolSectionChars * 0.5);
        const tailBudget = Math.max(0, maxToolSectionChars - headBudget - 40);
        toolsBlock = `${toolsBlock.slice(0, headBudget)}\n  ...[middle tool output clipped]...\n${toolsBlock.slice(-tailBudget)}`;
      }

      const fullDigest = [
        ...header,
        `USER: ${userReq}`,
        `TOOLS:\n${toolsBlock}`,
        `FINAL_OUTPUT: ${finalOut}`,
      ].join("\n");

      const digest: TraceDigest = {
        traceId: tr.trace_id,
        workflow: tr.trace_name,
        model: tr.model ?? "unknown",
        agentVersion: tr.agent_version ?? "unknown",
        durationMs: tr.duration_ms,
        spanCount: tr.span_count ?? spans.length,
        errorSpanCount: tr.error_span_count ?? 0,
        hasBehaviorFailure,
        text: fullDigest,
      };

      let list = digestsByWorkflow.get(tr.trace_name);
      if (!list) {
        list = [];
        digestsByWorkflow.set(tr.trace_name, list);
      }
      list.push(digest);
    }

    // Build workflow-coherent batches:
    // - Workflows with >= 3 traces stay strictly workflow-pure (partitioned into chunks of <= maxTracesPerBatch
    //   and <= maxCharsPerBatch, putting behavior-flagged & error traces spread across chunks so each chunk
    //   contains both potential failures and sibling baselines).
    // - Small workflows (1–2 traces) are packed together into mixed small-workflow batches so we don't fire
    //   dozens of tiny 1-trace LLM calls.
    const batches: MapBatch[] = [];
    const smallDigests: TraceDigest[] = [];
    let batchSeq = 1;

    const flushChunk = (chunk: TraceDigest[]) => {
      if (chunk.length === 0) return;
      const workflows = Array.from(new Set(chunk.map((d) => d.workflow)));
      const promptBody = chunk.map((d) => d.text).join("\n\n");
      batches.push({
        batchId: `batch_${String(batchSeq++).padStart(3, "0")}`,
        workflows,
        traceIds: chunk.map((d) => d.traceId),
        totalChars: promptBody.length,
        hasBehaviorScores: chunk.some((d) => d.text.includes("BEHAVIOR_SCORES")),
        promptBody,
      });
    };

    const sortedWorkflows = Array.from(digestsByWorkflow.entries()).sort((a, b) =>
      a[0].localeCompare(b[0]),
    );

    for (const [, wfDigests] of sortedWorkflows) {
      if (wfDigests.length <= 2) {
        smallDigests.push(...wfDigests);
        continue;
      }
      // Interleave error/flagged traces with clean siblings so every chunk gets passing baselines
      const interesting = wfDigests.filter((d) => d.hasBehaviorFailure || d.errorSpanCount > 0);
      const calm = wfDigests.filter((d) => !d.hasBehaviorFailure && d.errorSpanCount === 0);
      const interleaved: TraceDigest[] = [];
      const maxLen = Math.max(interesting.length, calm.length);
      for (let i = 0; i < maxLen; i++) {
        if (i < interesting.length) interleaved.push(interesting[i]!);
        if (i < calm.length) interleaved.push(calm[i]!);
      }

      let cur: TraceDigest[] = [];
      let curChars = 0;
      for (const d of interleaved) {
        if (
          cur.length > 0 &&
          (cur.length >= maxTracesPerBatch || curChars + d.text.length > maxCharsPerBatch)
        ) {
          flushChunk(cur);
          cur = [];
          curChars = 0;
        }
        cur.push(d);
        curChars += d.text.length;
      }
      flushChunk(cur);
    }

    // Pack small 1–2 trace workflows together
    let smallCur: TraceDigest[] = [];
    let smallChars = 0;
    for (const d of smallDigests) {
      if (
        smallCur.length > 0 &&
        (smallCur.length >= maxTracesPerBatch || smallChars + d.text.length > maxCharsPerBatch)
      ) {
        flushChunk(smallCur);
        smallCur = [];
        smallChars = 0;
      }
      smallCur.push(d);
      smallChars += d.text.length;
    }
    flushChunk(smallCur);

    // Compact deterministic corpus overview for the Reducer
    const wfCounts = sortedWorkflows.map(([wf, ds]) => `${wf}(${ds.length})`).join(", ");
    const corpusSummaryText = [
      `Total traces: ${traces.length} across ${sortedWorkflows.length} distinct workflows`,
      `Behavior-scored traces: ${totalScoredTraces} (${((100 * totalScoredTraces) / Math.max(1, traces.length)).toFixed(1)}%)`,
      `Map batches executed: ${batches.length}`,
      `Workflows: ${wfCounts}`,
    ].join("\n");

    return {
      batches,
      totalTraces: traces.length,
      totalWorkflows: sortedWorkflows.length,
      totalScoredTraces,
      corpusSummaryText,
    };
  } finally {
    telDb.close();
    convDb?.close();
  }
}

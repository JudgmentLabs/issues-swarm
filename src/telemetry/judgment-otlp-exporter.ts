/**
 * @fileoverview Exports an Issues agent (single or full Luna Swarm) execution tree
 * to Judgment Project B (`issues-bench-v1-eval`, environment="eval") over OTLP/HTTP.
 *
 * Emits child spans strictly BEFORE the root `issues_agent.run` span per Judgment's
 * ingest contract:
 *   - `llm.generate` spans per generation block (tokens, cost, closed-schema
 *     `judgment.conversation.observation`)
 *   - `tool.<name>` spans per tool call (`sql_query`, `search_spans`, `get_trace`,
 *     `agents_spawn`, `agents_message`, `swarm_board_post`, `submit_verdict`, `create_issue`, etc.)
 *   - `agent.<role>.<name>` spans for coordinator + every swarm subagent
 *     (`judgment.agent_id`, `judgment.parent_agent_id`, `judgment.agent_instance_name`)
 *   - Root `issues_agent.run` span with `judgment.test.run_id`, `judgment.test.case_id`,
 *     `judgment.agent_version = armName`, and `judgment.output = IssuesRunResult`
 */

import { createHash } from "node:crypto";
import { gzipSync } from "node:zlib";
import type { Block } from "@luna/core";
import { lookupModelPrice, type ModelSpec } from "../generators/profiles.js";
import type { IssuesRunResult } from "../harness/run-issues-agent.js";

const MAX_SPAN_TEXT = 24_000;
const MAX_BATCH_SPANS = 250;

export interface AgentBlockCapture {
  readonly name: string;
  readonly agentId: string;
  readonly parentAgentId: string | null;
  readonly role: "lead" | "subagent";
  readonly modelSpec: ModelSpec;
  readonly startedAtMs: number;
  readonly endedAtMs: number;
  readonly blocks: readonly Block[];
}

export interface JudgmentOtlpExportOptions {
  readonly apiUrl: string;
  readonly apiKey: string;
  readonly projectId: string;
  readonly environment?: string;
  readonly testRunId?: string;
  readonly testCaseId?: string;
  readonly corpusProjectId: string;
  readonly runResult: IssuesRunResult;
  readonly agentCaptures: readonly AgentBlockCapture[];
  readonly evalScore?: Record<string, unknown>;
}

export interface JudgmentOtlpExportResult {
  readonly traceId: string;
  readonly projectId: string;
  readonly spansExported: number;
  readonly batchesSent: number;
  readonly compressedBytes: number;
}

function detHex(seed: string, length: number): string {
  const h = createHash("sha256").update(seed).digest("hex").slice(0, length);
  return /^0+$/.test(h) ? `1${h.slice(1)}` : h;
}

function msToNs(ms: number): string {
  return String(Math.round(ms) * 1_000_000);
}

function clamp(text: string, maxChars = MAX_SPAN_TEXT): string {
  if (text.length <= maxChars) return text;
  const keep = maxChars - 64;
  return `${text.slice(0, keep)}\n...[truncated ${text.length - keep} chars]`;
}

function kv(key: string, val: unknown): Record<string, unknown> {
  if (typeof val === "boolean") return { key, value: { boolValue: val } };
  if (typeof val === "number" && Number.isInteger(val)) {
    return { key, value: { intValue: String(val) } };
  }
  if (typeof val === "number") return { key, value: { doubleValue: val } };
  return { key, value: { stringValue: String(val ?? "") } };
}

function stringifyContent(content: unknown): string {
  if (typeof content === "string") return content;
  try {
    return JSON.stringify(content);
  } catch {
    return String(content);
  }
}

interface RawUsageMeta {
  finishReason?: string;
  usage?: {
    inputTokens?: number | null;
    inputTokenDetails?: {
      noCacheTokens?: number | null;
      cacheReadTokens?: number | null;
      cacheWriteTokens?: number | null;
    };
    outputTokens?: number | null;
    outputTokenDetails?: {
      textTokens?: number | null;
      reasoningTokens?: number | null;
    };
  };
}

function buildSpansForRun(opts: JudgmentOtlpExportOptions): {
  traceId: string;
  spans: Record<string, unknown>[];
} {
  const run = opts.runResult;
  const runEndedMs = Date.now();
  const runStartedMs = Math.max(1_700_000_000_000, runEndedMs - Math.max(1000, run.durationMs));
  const traceSeed = `issues-eval:${run.armName}:${opts.testRunId ?? "local"}:${runStartedMs}`;
  const traceId = detHex(traceSeed, 32);
  const rootSpanId = detHex(`${traceSeed}:root`, 16);
  const sessionId = `eval_${detHex(traceSeed, 16)}`;

  const childSpans: Record<string, unknown>[] = [];

  for (const capture of opts.agentCaptures) {
    const agentSpanId = detHex(`${traceSeed}:agent:${capture.agentId}`, 16);
    const parentSpanId =
      capture.parentAgentId === null
        ? rootSpanId
        : detHex(`${traceSeed}:agent:${capture.parentAgentId}`, 16);

    const price = lookupModelPrice(capture.modelSpec);
    const agentStart = Math.max(runStartedMs, capture.startedAtMs);
    const agentEnd = Math.max(agentStart + 50, capture.endedAtMs);

    // Map tool-result items by callId for attaching tool outputs onto tool spans.
    const toolResultsByCallId = new Map<string, { output: string; isError: boolean }>();
    for (const block of capture.blocks) {
      for (const item of block.items) {
        if (item.type === "tool-result") {
          const outStr = stringifyContent(item.data.output);
          const isError =
            outStr.includes('"error":') ||
            outStr.includes("VerificationGateError") ||
            outStr.includes("ValidationError");
          toolResultsByCallId.set(item.data.callId, { output: outStr, isError });
        }
      }
    }

    // Walk generation blocks chronologically, emitting llm.generate + tool.<name> spans.
    const genBlocks = capture.blocks.filter(
      (b) => (b.metadata as RawUsageMeta | undefined)?.finishReason !== undefined,
    );
    const stepSpanMs = Math.max(
      100,
      Math.floor((agentEnd - agentStart) / Math.max(1, genBlocks.length)),
    );

    const historyItems: Array<Record<string, unknown>> = [];
    let lastUserInput = "";
    let lastAssistantOutput = "";
    let stepIndex = 0;

    for (const block of capture.blocks) {
      // Collect user messages into observation history
      for (const item of block.items) {
        if (item.type === "message" && item.data.role === "user") {
          const txt = clamp(stringifyContent(item.data.content), 8_000) || "(empty)";
          if (!lastUserInput) lastUserInput = txt;
          historyItems.push({
            type: "message",
            role: "user",
            content: [{ type: "text", text: txt }],
          });
        } else if (item.type === "tool-result") {
          historyItems.push({
            type: "tool_result",
            call_id: item.data.callId.slice(0, 200),
            output: [{ type: "text", text: clamp(stringifyContent(item.data.output), 8_000) || "(empty)" }],
          });
        }
      }

      const meta = block.metadata as RawUsageMeta | undefined;
      if (!meta?.finishReason) continue;

      const sIdx = stepIndex++;
      const llmStart = agentStart + sIdx * stepSpanMs;
      const llmEnd = Math.min(agentEnd - 10, llmStart + Math.max(50, Math.floor(stepSpanMs * 0.65)));
      const llmSpanId = detHex(`${traceSeed}:${capture.agentId}:llm:${sIdx}`, 16);

      const u = meta.usage;
      const inputTok = u?.inputTokens ?? 0;
      const cacheRead = u?.inputTokenDetails?.cacheReadTokens ?? 0;
      const cacheWrite = u?.inputTokenDetails?.cacheWriteTokens ?? 0;
      const nonCached =
        u?.inputTokenDetails?.noCacheTokens !== undefined &&
        u?.inputTokenDetails?.noCacheTokens !== null
          ? u.inputTokenDetails.noCacheTokens
          : Math.max(0, inputTok - cacheRead - cacheWrite);
      const outTok = u?.outputTokens ?? 0;
      const costUsd = Number(
        (
          (nonCached / 1_000_000) * price.input +
          (cacheRead / 1_000_000) * price.cachedInput +
          (cacheWrite / 1_000_000) * price.cacheWriteInput +
          (outTok / 1_000_000) * price.output
        ).toFixed(6),
      );

      const outputItems: Array<Record<string, unknown>> = [];
      const toolCalls: Array<{ callId: string; name: string; input: unknown }> = [];
      let textPreview = "";

      for (const item of block.items) {
        if (item.type === "message" && item.data.role === "assistant") {
          const txt = clamp(stringifyContent(item.data.content), 8_000);
          if (txt.trim()) {
            textPreview = txt;
            lastAssistantOutput = txt;
            outputItems.push({
              type: "message",
              role: "assistant",
              content: [{ type: "text", text: txt }],
            });
          }
        } else if (item.type === "tool-call") {
          toolCalls.push({
            callId: item.data.callId,
            name: item.data.name,
            input: item.data.input,
          });
          outputItems.push({
            type: "tool_call",
            name: item.data.name.slice(0, 200),
            arguments:
              typeof item.data.input === "object" && item.data.input !== null
                ? item.data.input
                : { value: item.data.input },
            call_id: item.data.callId.slice(0, 200),
          });
        }
      }

      if (outputItems.length === 0) {
        outputItems.push({
          type: "message",
          role: "assistant",
          content: [{ type: "text", text: "(empty)" }],
        });
      }

      const obsInput =
        historyItems.length > 0
          ? historyItems.slice(-12)
          : [{ type: "message", role: "user", content: [{ type: "text", text: "Execute task." }] }];

      const responseId = `resp_${detHex(`${traceSeed}:${capture.agentId}:${sIdx}`, 20)}`;
      const observation = {
        conversation_id: `${sessionId}_${capture.name}`.slice(0, 256),
        model: capture.modelSpec.model.slice(0, 256),
        response_id: responseId,
        input: obsInput,
        output: outputItems,
        finish_reason: toolCalls.length > 0 ? "tool_calls" : "stop",
        usage: {
          non_cached_input_tokens: Math.max(0, nonCached + cacheWrite),
          output_tokens: Math.max(0, outTok),
          total_cost_usd: costUsd,
          ...(cacheRead > 0 ? { cache_read_input_tokens: cacheRead } : {}),
        },
      };

      const llmAttrs: Record<string, unknown>[] = [
        kv("judgment.span_kind", "llm"),
        kv("judgment.span_name", "llm.generate"),
        kv("judgment.session_id", sessionId),
        kv("judgment.agent_id", capture.agentId),
        kv("judgment.agent_instance_name", capture.name),
        kv("judgment.agent_version", run.armName),
        kv("judgment.llm.provider", capture.modelSpec.provider),
        kv("judgment.llm.model", capture.modelSpec.model),
        kv("judgment.response_id", responseId),
        kv("judgment.usage.non_cached_input_tokens", nonCached + cacheWrite),
        kv("judgment.usage.output_tokens", outTok),
        kv("judgment.usage.total_cost_usd", costUsd),
        kv("judgment.input", clamp(lastUserInput || "step input", 2_000)),
        kv(
          "judgment.output",
          clamp(
            textPreview || `[tool_calls: ${toolCalls.map((t) => t.name).join(", ")}]`,
            4_000,
          ),
        ),
        kv("judgment.conversation.observation", JSON.stringify(observation)),
        kv("eval.role", capture.role),
        ...(capture.parentAgentId ? [kv("judgment.parent_agent_id", capture.parentAgentId)] : []),
        ...(cacheRead > 0 ? [kv("judgment.usage.cache_read_input_tokens", cacheRead)] : []),
        ...(capture.modelSpec.serviceTier
          ? [kv("eval.service_tier", capture.modelSpec.serviceTier)]
          : []),
      ];

      childSpans.push({
        traceId,
        spanId: llmSpanId,
        parentSpanId: agentSpanId,
        name: "llm.generate",
        kind: 3,
        startTimeUnixNano: msToNs(llmStart),
        endTimeUnixNano: msToNs(Math.max(llmStart + 10, llmEnd)),
        attributes: llmAttrs,
        status: { code: 1 },
      });

      historyItems.push(...outputItems);

      // Emit tool spans under this LLM span
      let toolCursor = llmEnd + 5;
      const perToolMs = Math.max(
        10,
        Math.floor(Math.max(30, stepSpanMs * 0.3) / Math.max(1, toolCalls.length)),
      );
      for (let tIdx = 0; tIdx < toolCalls.length; tIdx++) {
        const tc = toolCalls[tIdx]!;
        const tRes = toolResultsByCallId.get(tc.callId);
        const toolSpanId = detHex(`${traceSeed}:${capture.agentId}:tool:${sIdx}:${tIdx}:${tc.callId}`, 16);
        const tStart = toolCursor;
        const tEnd = Math.min(agentEnd - 2, tStart + perToolMs);
        toolCursor = tEnd + 2;

        const toolAttrs: Record<string, unknown>[] = [
          kv("judgment.span_kind", "tool"),
          kv("judgment.span_name", `tool.${tc.name}`),
          kv("judgment.session_id", sessionId),
          kv("judgment.agent_id", capture.agentId),
          kv("judgment.agent_instance_name", capture.name),
          kv("judgment.agent_version", run.armName),
          kv("judgment.tool_call_id", tc.callId),
          kv("judgment.tool.status", tRes?.isError ? "failed" : "ok"),
          kv("judgment.input", clamp(stringifyContent(tc.input), 8_000)),
          kv("judgment.output", clamp(tRes?.output ?? "", 12_000)),
          ...(capture.parentAgentId ? [kv("judgment.parent_agent_id", capture.parentAgentId)] : []),
        ];

        childSpans.push({
          traceId,
          spanId: toolSpanId,
          parentSpanId: llmSpanId,
          name: `tool.${tc.name}`,
          kind: 1,
          startTimeUnixNano: msToNs(tStart),
          endTimeUnixNano: msToNs(Math.max(tStart + 5, tEnd)),
          attributes: toolAttrs,
          status: tRes?.isError ? { code: 2, message: "tool_error" } : { code: 1 },
        });
      }
    }

    // Emit the agent span itself (after its child llm/tool spans)
    const agentAttrs: Record<string, unknown>[] = [
      kv("judgment.span_kind", "agent"),
      kv("judgment.span_name", `agent.${capture.role}.${capture.name}`),
      kv("judgment.session_id", sessionId),
      kv("judgment.agent_id", capture.agentId),
      kv("judgment.agent_instance_name", capture.name),
      kv("judgment.agent_version", run.armName),
      kv("judgment.llm.provider", capture.modelSpec.provider),
      kv("judgment.llm.model", capture.modelSpec.model),
      kv("judgment.input", clamp(lastUserInput, 8_000)),
      kv("judgment.output", clamp(lastAssistantOutput, 12_000)),
      kv("eval.role", capture.role),
      ...(capture.parentAgentId ? [kv("judgment.parent_agent_id", capture.parentAgentId)] : []),
    ];

    childSpans.push({
      traceId,
      spanId: agentSpanId,
      parentSpanId,
      name: `agent.${capture.role}.${capture.name}`,
      kind: 1,
      startTimeUnixNano: msToNs(agentStart),
      endTimeUnixNano: msToNs(agentEnd),
      attributes: agentAttrs,
      status: { code: 1 },
    });
  }

  // Build root span LAST (finalizes trace per Judgment ingest contract)
  const rootOutput = {
    armName: run.armName,
    mode: run.mode,
    runStatus: run.runStatus,
    durationMs: run.durationMs,
    usage: run.usage,
    createdIssueCount: run.createdIssueIds.length,
    issues: run.issues.map((i) => ({
      id: i.id,
      issue_key: i.issue_key,
      title: i.title,
      priority: i.priority,
      diagnosis: i.diagnosis,
      evidence_count: i.evidence_count,
    })),
    swarmSubagents: run.swarmMembers.filter((m) => m.role === "subagent").length,
    swarmMessages: run.swarmMessages.length,
    ...(opts.evalScore ? { evalScore: opts.evalScore } : {}),
  };

  const rootAttrs: Record<string, unknown>[] = [
    kv("judgment.span_kind", "agent"),
    kv("judgment.span_name", "issues_agent.run"),
    kv("judgment.session_id", sessionId),
    kv("judgment.agent_version", run.armName),
    kv(
      "judgment.input",
      JSON.stringify({
        corpus_project_id: opts.corpusProjectId,
        arm: run.armName,
        mode: run.mode,
        lead: run.backend.lead.model,
        subagent: run.backend.subagent.model,
      }),
    ),
    kv("judgment.output", clamp(JSON.stringify(rootOutput), MAX_SPAN_TEXT)),
    kv("eval.arm_name", run.armName),
    kv("eval.mode", run.mode),
    kv("eval.corpus_project_id", opts.corpusProjectId),
    kv("eval.cost_usd", Number(run.usage.total.costUsd.toFixed(6))),
    kv("eval.total_tokens", run.usage.total.totalTokens),
    kv("eval.issues_created", run.createdIssueIds.length),
    kv("eval.swarm_subagents", run.swarmMembers.filter((m) => m.role === "subagent").length),
    kv("eval.swarm_messages", run.swarmMessages.length),
  ];

  if (opts.testRunId) rootAttrs.push(kv("judgment.test.run_id", opts.testRunId));
  if (opts.testCaseId) rootAttrs.push(kv("judgment.test.case_id", opts.testCaseId));

  // Attach headline eval metrics directly as span attributes when available
  const summary = (opts.evalScore as { summary?: Record<string, unknown> } | undefined)?.summary;
  if (summary) {
    if (typeof summary.f2 === "number") rootAttrs.push(kv("eval.f2", summary.f2));
    if (typeof summary.severity_weighted_f2 === "number") {
      rootAttrs.push(kv("eval.severity_weighted_f2", summary.severity_weighted_f2));
    }
    if (typeof summary.f1 === "number") rootAttrs.push(kv("eval.f1", summary.f1));
    if (typeof summary.precision === "number") rootAttrs.push(kv("eval.precision", summary.precision));
    if (typeof summary.recall === "number") rootAttrs.push(kv("eval.recall", summary.recall));
    if (typeof summary.tp === "number") rootAttrs.push(kv("eval.tp", summary.tp));
    if (typeof summary.fp === "number") rootAttrs.push(kv("eval.fp", summary.fp));
    if (typeof summary.fn === "number") rootAttrs.push(kv("eval.fn", summary.fn));
  }

  const rootSpan: Record<string, unknown> = {
    traceId,
    spanId: rootSpanId,
    name: "issues_agent.run",
    kind: 1,
    startTimeUnixNano: msToNs(runStartedMs),
    endTimeUnixNano: msToNs(Math.max(runStartedMs + 100, runEndedMs)),
    attributes: rootAttrs,
    status: run.runStatus === "completed" ? { code: 1 } : { code: 2, message: run.errorMessage ?? run.runStatus },
  };

  return { traceId, spans: [...childSpans, rootSpan] };
}

export async function exportRunToJudgmentOtlp(
  opts: JudgmentOtlpExportOptions,
): Promise<JudgmentOtlpExportResult> {
  const { traceId, spans } = buildSpansForRun(opts);
  const url = `${opts.apiUrl.replace(/\/$/, "")}/otel/v1/traces`;
  const environment = opts.environment ?? "eval";

  // Split into safe size-bounded chunks preserving child-before-root ordering!
  const chunks: Record<string, unknown>[][] = [];
  let current: Record<string, unknown>[] = [];
  let currentBytes = 2048;
  for (const sp of spans) {
    const sz = Buffer.byteLength(JSON.stringify(sp), "utf8") + 2;
    if (current.length > 0 && (currentBytes + sz > 6_000_000 || current.length >= MAX_BATCH_SPANS)) {
      chunks.push(current);
      current = [];
      currentBytes = 2048;
    }
    current.push(sp);
    currentBytes += sz;
  }
  if (current.length > 0) chunks.push(current);

  let totalCompressed = 0;
  for (const chunk of chunks) {
    const payload = {
      resourceSpans: [
        {
          resource: {
            attributes: [
              kv("service.name", "judgment-issues-swarm"),
              kv("deployment.environment.name", environment),
              kv("telemetry.sdk.name", "luna-issues-swarm-otel"),
              kv("telemetry.sdk.version", "1.0.0"),
            ],
          },
          scopeSpans: [
            {
              scope: { name: "issues.swarm.eval", version: "1.0.0" },
              spans: chunk,
            },
          ],
        },
      ],
    };

    const gz = gzipSync(Buffer.from(JSON.stringify(payload), "utf8"));
    totalCompressed += gz.byteLength;

    let lastErr = "";
    let ok = false;
    for (let attempt = 0; attempt < 4; attempt++) {
      const resp = await fetch(url, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${opts.apiKey}`,
          "X-Project-Id": opts.projectId,
          "Content-Type": "application/json",
          "Content-Encoding": "gzip",
        },
        body: gz,
      });
      if (resp.ok) {
        ok = true;
        break;
      }
      lastErr = `HTTP ${resp.status}: ${(await resp.text()).slice(0, 300)}`;
      if (resp.status >= 400 && resp.status < 500 && resp.status !== 429) {
        throw new Error(`Judgment OTLP export failed (non-retryable): ${lastErr}`);
      }
      await new Promise((r) => setTimeout(r, 1000 * (attempt + 1)));
    }
    if (!ok) {
      throw new Error(`Judgment OTLP export failed after retries: ${lastErr}`);
    }
  }

  return {
    traceId,
    projectId: opts.projectId,
    spansExported: spans.length,
    batchesSent: chunks.length,
    compressedBytes: totalCompressed,
  };
}

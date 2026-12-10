/**
 * @fileoverview First-class Luna Generator for Sail Research's OpenAI-compatible API.
 *
 * Defaults to Sail's `/v1/responses` endpoint (verified across Kimi-K3.1-Pro,
 * DeepSeek-V4.1-Flash-1017, GLM-5.3, and GLM-5.3-Flash with tool calls, reasoning
 * effort, cached token accounting, and `service_tier: "asap" | "balanced" | "flex"`).
 */

import { createOpenAI } from "@ai-sdk/openai";
import { emitAiSdkStream, Failure, Generator, generateWithAiSdk, toModelTools } from "@luna/core";
import type { Context, GeneratorResult, GeneratorRuntime, SecretRef } from "@luna/core";
import { $R } from "@luna/result";
import { createAiSdkTelemetry } from "@luna/telemetry";
import { generateText, streamText } from "ai";
import { z } from "zod";

export type SailServiceTier = "asap" | "balanced" | "flex";
export type SailReasoningEffort = "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";
export type SailApiMode = "chat" | "responses";

type SecretValue = string | SecretRef;
type HeaderConfig = Record<string, SecretValue>;

const DEFAULT_SAIL_BASE_URL = "https://api.sailresearch.com/v1";
export const DEFAULT_SAIL_STREAM_IDLE_TIMEOUT_MS = 300_000;
export const DEFAULT_SAIL_STREAM_TOTAL_TIMEOUT_MS = 600_000;
export const DEFAULT_SAIL_MAX_STREAM_RETRIES = 5;
export const DEFAULT_SAIL_MAX_CONCURRENT_REQUESTS = Math.max(
  1,
  Number(process.env.SAIL_MAX_CONCURRENT_REQUESTS ?? 8) || 8,
);

/**
 * Process-wide client-side concurrency gate decoupling logical swarm fan-out
 * (e.g. 20–24 narrow subagent contexts) from Sail's optimal transport concurrency
 * (~8 simultaneous SSE streams), preventing provider-side queuing idle timeouts.
 */
class AsyncSemaphore {
  private active = 0;
  private readonly waiters: Array<() => void> = [];

  constructor(private readonly maxConcurrent: number) {}

  async acquire(signal?: AbortSignal | null): Promise<() => void> {
    if (signal?.aborted) throw new Error("Sail request aborted while waiting for concurrency slot.");
    if (this.active >= this.maxConcurrent) {
      await new Promise<void>((resolve, reject) => {
        const wake = () => {
          signal?.removeEventListener("abort", onAbort);
          resolve();
        };
        const onAbort = () => {
          const idx = this.waiters.indexOf(wake);
          if (idx >= 0) this.waiters.splice(idx, 1);
          reject(new Error("Sail request aborted while waiting for concurrency slot."));
        };
        this.waiters.push(wake);
        signal?.addEventListener("abort", onAbort, { once: true });
      });
    }
    this.active++;
    let released = false;
    return () => {
      if (released) return;
      released = true;
      this.active--;
      const next = this.waiters.shift();
      if (next) next();
    };
  }
}

const sailTransportSemaphore = new AsyncSemaphore(DEFAULT_SAIL_MAX_CONCURRENT_REQUESTS);

export class SailStreamTimeoutError extends Error {
  constructor(
    readonly reason: "idle" | "total",
    readonly timeoutMs: number,
  ) {
    super(
      reason === "idle"
        ? `sail_stream_idle_timeout: no SSE chunk received for ${timeoutMs}ms`
        : `sail_stream_total_timeout: response stream exceeded ${timeoutMs}ms deadline`,
    );
    this.name = "SailStreamTimeoutError";
  }
}

/**
 * Wraps an AsyncIterable SSE stream with BOTH a per-chunk idle timeout and an overall
 * wall-clock deadline. Uses `Promise.race` around `iterator.next()` so a half-open socket
 * that ignores `AbortSignal` still rejects immediately instead of hanging indefinitely.
 */
export function withStreamTimeouts<T>(
  source: AsyncIterable<T>,
  opts: {
    idleTimeoutMs: number;
    totalTimeoutMs: number;
    signal?: AbortSignal;
    onTimeout?: (reason: "idle" | "total") => void;
  },
): AsyncIterable<T> {
  return {
    [Symbol.asyncIterator](): AsyncIterator<T> {
      const iter = source[Symbol.asyncIterator]();
      const deadlineMs = opts.totalTimeoutMs > 0 ? Date.now() + opts.totalTimeoutMs : Infinity;

      const cancelIter = () => {
        try {
          const ret = iter.return?.();
          if (ret && typeof ret.catch === "function") {
            ret.catch(() => {});
          }
        } catch {
          // Best-effort iterator cleanup
        }
      };

      return {
        async next(): Promise<IteratorResult<T>> {
          if (opts.signal?.aborted) {
            cancelIter();
            const r = opts.signal.reason;
            throw r instanceof Error ? r : new Error("Sail stream aborted.");
          }

          const remainingTotal = Number.isFinite(deadlineMs) ? deadlineMs - Date.now() : Infinity;
          if (remainingTotal <= 0) {
            opts.onTimeout?.("total");
            cancelIter();
            throw new SailStreamTimeoutError("total", opts.totalTimeoutMs);
          }

          const idleMs = opts.idleTimeoutMs > 0 ? opts.idleTimeoutMs : Infinity;
          const waitMs = Math.min(idleMs, remainingTotal);
          if (!Number.isFinite(waitMs)) {
            return iter.next();
          }
          const reason: "idle" | "total" = remainingTotal <= idleMs ? "total" : "idle";
          const reportedTimeout = reason === "total" ? opts.totalTimeoutMs : opts.idleTimeoutMs;

          let timer: ReturnType<typeof setTimeout> | null = null;
          let onAbort: (() => void) | null = null;
          const nextPromise = iter.next();
          // Attach a noop handler so if timeout wins the race and the aborted underlying
          // stream later rejects, Node does not emit an unhandledRejection.
          nextPromise.catch(() => {});

          try {
            const timeoutPromise = new Promise<never>((_resolve, reject) => {
              timer = setTimeout(() => {
                opts.onTimeout?.(reason);
                cancelIter();
                reject(new SailStreamTimeoutError(reason, reportedTimeout));
              }, waitMs);
              if (opts.signal) {
                onAbort = () => {
                  cancelIter();
                  const r = opts.signal?.reason;
                  reject(r instanceof Error ? r : new Error("Sail stream aborted."));
                };
                opts.signal.addEventListener("abort", onAbort, { once: true });
              }
            });
            return await Promise.race([nextPromise, timeoutPromise]);
          } finally {
            if (timer) clearTimeout(timer);
            if (opts.signal && onAbort) {
              opts.signal.removeEventListener("abort", onAbort);
            }
          }
        },
        async return(value?: unknown): Promise<IteratorResult<T>> {
          if (!iter.return) return { done: true, value: undefined as T };
          let retTimer: ReturnType<typeof setTimeout> | null = null;
          try {
            const retPromise = Promise.resolve(iter.return(value));
            retPromise.catch(() => {});
            const timeoutPromise = new Promise<IteratorResult<T>>((resolve) => {
              retTimer = setTimeout(() => resolve({ done: true, value: undefined as T }), 5_000);
            });
            return await Promise.race([retPromise, timeoutPromise]);
          } finally {
            if (retTimer) clearTimeout(retTimer);
          }
        },
        async throw(err?: unknown): Promise<IteratorResult<T>> {
          if (iter.throw) return iter.throw(err);
          throw err;
        },
      };
    },
  };
}

// Suppress verbose AI SDK warning about reasoning parts when store=false on OpenAI-compatible responses endpoints.
(globalThis as { AI_SDK_LOG_WARNINGS?: boolean }).AI_SDK_LOG_WARNINGS = false;

function decodeBodyText(body: unknown): string | null {
  if (typeof body === "string") return body;
  if (body instanceof Uint8Array) return new TextDecoder().decode(body);
  if (body instanceof ArrayBuffer) return new TextDecoder().decode(new Uint8Array(body));
  return null;
}

const RETRYABLE_HTTP_STATUSES = new Set([408, 429, 500, 502, 503, 504, 529]);

function isRetryableTransportError(err: unknown): boolean {
  if (err instanceof SailStreamTimeoutError) return true;
  if (!(err instanceof Error)) return false;
  const msg = `${err.name} ${err.message} ${String((err as { cause?: unknown }).cause ?? "")}`.toLowerCase();
  return (
    msg.includes("headers timeout") ||
    msg.includes("body timeout") ||
    msg.includes("und_err_headers_timeout") ||
    msg.includes("und_err_body_timeout") ||
    msg.includes("und_err_socket") ||
    msg.includes("und_err_connect_timeout") ||
    msg.includes("econnreset") ||
    msg.includes("etimedout") ||
    msg.includes("econnrefused") ||
    msg.includes("epipe") ||
    msg.includes("socket hang up") ||
    msg.includes("other side closed") ||
    msg.includes("premature close") ||
    msg.includes("fetch failed") ||
    msg.includes("network error") ||
    msg.includes("sail_request_timeout") ||
    msg.includes("sail_stream_idle_timeout") ||
    msg.includes("sail_stream_total_timeout")
  );
}

export function isRetryableStreamError(err: unknown): boolean {
  if (isRetryableTransportError(err)) return true;
  if (!(err instanceof Error)) return false;
  const cause = (err as { cause?: unknown }).cause;
  const causeStatus = cause && typeof cause === "object" ? (cause as { statusCode?: unknown }).statusCode : undefined;
  const statusCode = (err as { statusCode?: unknown }).statusCode ?? causeStatus;
  const combinedMsg = `${err.message} ${cause instanceof Error ? cause.message : String(cause ?? "")}`.toLowerCase();
  if (
    combinedMsg.includes("insufficient credits") ||
    combinedMsg.includes("api key has been disabled") ||
    (typeof statusCode === "number" && (statusCode === 401 || statusCode === 402 || statusCode === 403))
  ) {
    return false;
  }
  const maybeRetryable = (err as { isRetryable?: unknown }).isRetryable;
  if (maybeRetryable === true) return true;
  if (typeof statusCode === "number" && RETRYABLE_HTTP_STATUSES.has(statusCode)) return true;
  const nameLower = err.name.toLowerCase();
  const msgLower = err.message.toLowerCase();
  if (nameLower.includes("streamprovidererror") || nameLower.includes("nooutputgeneratederror")) {
    return !(typeof statusCode === "number" && statusCode >= 400 && statusCode < 500 && statusCode !== 408 && statusCode !== 429);
  }
  return (
    msgLower.includes("stream closed") ||
    msgLower.includes("terminated") ||
    msgLower.includes("failed to process successful response") ||
    msgLower.includes("json parsing failed") ||
    msgLower.includes("unexpected end of json") ||
    nameLower.includes("jsonparseerror") ||
    nameLower.includes("typevalidationerror")
  );
}

function parseRetryAfterMs(headerVal: string | null): number | null {
  if (!headerVal) return null;
  const secs = Number(headerVal);
  if (Number.isFinite(secs) && secs >= 0) {
    return Math.min(30_000, Math.round(secs * 1000));
  }
  const ts = Date.parse(headerVal);
  if (Number.isFinite(ts)) {
    return Math.min(30_000, Math.max(0, ts - Date.now()));
  }
  return null;
}

async function sleepWithAbort(ms: number, signal?: AbortSignal | null): Promise<void> {
  if (ms <= 0) return;
  if (signal?.aborted) {
    throw new Error("Sail request aborted during retry backoff.");
  }
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new Error("Sail request aborted during retry backoff."));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/**
 * Injects Sail-specific request fields (`service_tier`, `reasoning` / `reasoning_effort`,
 * `background: true` for `flex` tier, and `extraBody`) into outgoing OpenAI-compatible
 * JSON requests, transparently polling `GET /v1/responses/{id}` when Sail returns a
 * 202 background response, and gracefully retrying transient HTTP/2 headers timeouts
 * and 429/5xx responses with jittered exponential backoff.
 */
function createSailFetch(opts: {
  serviceTier?: SailServiceTier;
  reasoningEffort?: SailReasoningEffort;
  mode: SailApiMode;
  extraBody?: Record<string, unknown>;
  baseFetch?: typeof fetch;
  pollIntervalMs?: number;
  maxPollMs?: number;
  maxTransportRetries?: number;
  retryBaseDelayMs?: number;
  requestTimeoutMs?: number;
}): typeof fetch {
  const underlying = opts.baseFetch ?? globalThis.fetch;
  const pollIntervalMs = opts.pollIntervalMs ?? 1500;
  const maxPollMs = opts.maxPollMs ?? 300_000;
  const maxTransportRetries = opts.maxTransportRetries ?? 1;
  const retryBaseDelayMs = opts.retryBaseDelayMs ?? 1_500;
  const requestTimeoutMs = opts.requestTimeoutMs ?? 120_000;

  const fetchWithRetry = async (
    input: Parameters<typeof fetch>[0],
    init: Parameters<typeof fetch>[1],
  ): Promise<Response> => {
    let lastError: unknown;
    for (let attempt = 0; attempt <= maxTransportRetries; attempt++) {
      if (init?.signal?.aborted) {
        throw new Error("Sail request aborted.");
      }

      const timeoutController = new AbortController();
      let timedOut = false;
      const timer =
        requestTimeoutMs > 0
          ? setTimeout(() => {
              timedOut = true;
              timeoutController.abort(new Error(`sail_request_timeout after ${requestTimeoutMs}ms`));
            }, requestTimeoutMs)
          : null;

      const combinedSignal =
        init?.signal && typeof AbortSignal.any === "function"
          ? AbortSignal.any([init.signal, timeoutController.signal])
          : init?.signal ?? timeoutController.signal;

      // Force fresh TCP connections (avoid Node/undici reusing wedged CLOSED keep-alive sockets).
      const reqHeaders = new Headers(init?.headers);
      if (!opts.baseFetch && !reqHeaders.has("connection")) {
        reqHeaders.set("connection", "close");
      }

      try {
        const res = await underlying(input, {
          ...init,
          headers: opts.baseFetch ? init?.headers : reqHeaders,
          signal: combinedSignal,
        });
        if (timer) clearTimeout(timer);

        if (RETRYABLE_HTTP_STATUSES.has(res.status) && attempt < maxTransportRetries) {
          const retryAfterMs = parseRetryAfterMs(res.headers?.get("retry-after") ?? null);
          const jitter = 0.75 + Math.random() * 0.5;
          const backoffMs =
            retryAfterMs ?? Math.min(20_000, Math.round(retryBaseDelayMs * 2 ** attempt * jitter));
          console.warn(`[sail] transport retry ${attempt + 1}/${maxTransportRetries} status=${res.status} backoff=${backoffMs}ms`);
          // Cancel body stream rather than awaiting arrayBuffer() so a stalled 503 body cannot hang
          try {
            await res.body?.cancel();
          } catch {
            // Ignore body cancel errors
          }
          await sleepWithAbort(backoffMs, init?.signal);
          continue;
        }
        return res;
      } catch (err) {
        if (timer) clearTimeout(timer);
        if (init?.signal?.aborted) {
          throw err;
        }
        const effectiveErr = timedOut
          ? new Error(`sail_request_timeout: HTTP headers timeout after ${requestTimeoutMs}ms`)
          : err;
        lastError = effectiveErr;
        if (attempt < maxTransportRetries && isRetryableTransportError(effectiveErr)) {
          const jitter = 0.75 + Math.random() * 0.5;
          const backoffMs = Math.min(20_000, Math.round(retryBaseDelayMs * 2 ** attempt * jitter));
          const msg = effectiveErr instanceof Error ? effectiveErr.message.slice(0, 100) : String(effectiveErr);
          console.warn(`[sail] transport retry ${attempt + 1}/${maxTransportRetries} backoff=${backoffMs}ms reason=${msg}`);
          await sleepWithAbort(backoffMs, init?.signal);
          continue;
        }
        throw effectiveErr;
      }
    }
    throw lastError ?? new Error("Sail request failed after transport retries.");
  };

  return async (input, init) => {
    const rawText = decodeBodyText(init?.body);
    let nextInit = init;
    const isBackgroundFlex = opts.serviceTier === "flex" && opts.mode === "responses";

    if (rawText !== null) {
      try {
        const parsed = JSON.parse(rawText) as Record<string, unknown>;
        if (opts.serviceTier !== undefined && parsed.service_tier === undefined) {
          parsed.service_tier = opts.serviceTier;
        }
        if (isBackgroundFlex && parsed.background === undefined) {
          parsed.background = true;
        }
        if (opts.reasoningEffort !== undefined) {
          if (opts.mode === "chat") {
            if (parsed.reasoning_effort === undefined) {
              parsed.reasoning_effort = opts.reasoningEffort;
            }
          } else {
            const existing =
              typeof parsed.reasoning === "object" && parsed.reasoning !== null
                ? (parsed.reasoning as Record<string, unknown>)
                : {};
            parsed.reasoning = { ...existing, effort: opts.reasoningEffort };
          }
        }
        if (opts.extraBody) {
          Object.assign(parsed, opts.extraBody);
        }
        nextInit = { ...init, body: JSON.stringify(parsed) };
      } catch {
        // Non-JSON body; forward unchanged.
      }
    }

    const res = await fetchWithRetry(input, nextInit);
    if (!isBackgroundFlex || (res.status !== 202 && res.status !== 200)) {
      return res;
    }

    const payload = (await res.json()) as { id?: string; status?: string };
    if (
      !payload.id ||
      (payload.status !== "queued" && payload.status !== "in_progress")
    ) {
      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    }

    const reqUrl = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const pollUrl = `${reqUrl.replace(/\/$/, "")}/${payload.id}`;
    const deadline = Date.now() + maxPollMs;

    while (Date.now() < deadline) {
      if (init?.signal?.aborted) {
        throw new Error("Sail background response polling aborted.");
      }
      await sleepWithAbort(pollIntervalMs, init?.signal);
      let pollRes: Response;
      try {
        pollRes = await fetchWithRetry(pollUrl, {
          method: "GET",
          headers: init?.headers,
          signal: init?.signal,
        });
      } catch (err) {
        if (isRetryableTransportError(err) && Date.now() < deadline) {
          continue;
        }
        throw err;
      }
      if (!pollRes.ok) {
        if (RETRYABLE_HTTP_STATUSES.has(pollRes.status) && Date.now() < deadline) {
          try {
            await pollRes.body?.cancel();
          } catch {
            // Ignore body cancel errors
          }
          continue;
        }
        return pollRes;
      }
      const pollData = (await pollRes.json()) as { status?: string };
      if (pollData.status !== "queued" && pollData.status !== "in_progress") {
        return new Response(JSON.stringify(pollData), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
    }

    return new Response(
      JSON.stringify({ error: { message: `Sail flex background response ${payload.id} timed out after ${maxPollMs}ms.` } }),
      { status: 504, headers: { "content-type": "application/json" } },
    );
  };
}

export class SailGenerator
  extends Generator.define(
    "sail",
    z.strictObject({
      model: z.string(),
      instructions: z.string(),
      serviceTier: z.enum(["asap", "balanced", "flex"]).optional(),
      reasoningEffort: z.enum(["none", "minimal", "low", "medium", "high", "xhigh", "max"]).optional(),
      mode: z.enum(["chat", "responses"]).optional(),
      baseURL: z.string().optional(),
      apiKey: z.union([z.string(), z.strictObject({ $secret: z.string() })]).optional(),
      headers: z
        .record(z.string(), z.union([z.string(), z.strictObject({ $secret: z.string() })]))
        .optional(),
      maxOutputTokens: z.number().int().positive().optional(),
      stream: z.boolean().optional(),
      streamIdleTimeoutMs: z.number().int().positive().optional(),
      streamTotalTimeoutMs: z.number().int().positive().optional(),
      maxStreamRetries: z.number().int().min(0).max(10).optional(),
    }),
  )
  implements Generator
{
  constructor(
    readonly model: string,
    readonly instructions: string,
    readonly serviceTier: SailServiceTier = "balanced",
    readonly reasoningEffort?: SailReasoningEffort,
    readonly mode: SailApiMode = "responses",
    readonly baseURL: string = DEFAULT_SAIL_BASE_URL,
    readonly apiKey?: SecretValue,
    readonly headers?: HeaderConfig,
    readonly maxOutputTokens?: number,
    readonly stream: boolean = true,
    readonly streamIdleTimeoutMs: number = DEFAULT_SAIL_STREAM_IDLE_TIMEOUT_MS,
    readonly streamTotalTimeoutMs: number = DEFAULT_SAIL_STREAM_TOTAL_TIMEOUT_MS,
    readonly maxStreamRetries: number = DEFAULT_SAIL_MAX_STREAM_RETRIES,
  ) {
    super();
  }

  async $serialize() {
    return {
      model: this.model,
      instructions: this.instructions,
      serviceTier: this.serviceTier,
      ...(this.reasoningEffort !== undefined ? { reasoningEffort: this.reasoningEffort } : {}),
      mode: this.mode,
      baseURL: this.baseURL,
      ...(this.apiKey !== undefined ? { apiKey: this.apiKey } : {}),
      ...(this.headers !== undefined ? { headers: this.headers } : {}),
      ...(this.maxOutputTokens !== undefined ? { maxOutputTokens: this.maxOutputTokens } : {}),
      stream: this.stream,
      ...(this.streamIdleTimeoutMs !== DEFAULT_SAIL_STREAM_IDLE_TIMEOUT_MS
        ? { streamIdleTimeoutMs: this.streamIdleTimeoutMs }
        : {}),
      ...(this.streamTotalTimeoutMs !== DEFAULT_SAIL_STREAM_TOTAL_TIMEOUT_MS
        ? { streamTotalTimeoutMs: this.streamTotalTimeoutMs }
        : {}),
      ...(this.maxStreamRetries !== DEFAULT_SAIL_MAX_STREAM_RETRIES
        ? { maxStreamRetries: this.maxStreamRetries }
        : {}),
    };
  }

  static override async $parse(args: {
    model: string;
    instructions: string;
    serviceTier?: SailServiceTier;
    reasoningEffort?: SailReasoningEffort;
    mode?: SailApiMode;
    baseURL?: string;
    apiKey?: SecretValue;
    headers?: HeaderConfig;
    maxOutputTokens?: number;
    stream?: boolean;
    streamIdleTimeoutMs?: number;
    streamTotalTimeoutMs?: number;
    maxStreamRetries?: number;
  }): Promise<SailGenerator> {
    return new SailGenerator(
      args.model,
      args.instructions,
      args.serviceTier ?? "balanced",
      args.reasoningEffort,
      args.mode ?? "responses",
      args.baseURL ?? process.env.SAIL_BASE_URL ?? DEFAULT_SAIL_BASE_URL,
      args.apiKey,
      args.headers,
      args.maxOutputTokens,
      args.stream ?? true,
      args.streamIdleTimeoutMs ?? DEFAULT_SAIL_STREAM_IDLE_TIMEOUT_MS,
      args.streamTotalTimeoutMs ?? DEFAULT_SAIL_STREAM_TOTAL_TIMEOUT_MS,
      args.maxStreamRetries ?? DEFAULT_SAIL_MAX_STREAM_RETRIES,
    );
  }

  async generate(context: Context, runtime: GeneratorRuntime): Promise<GeneratorResult> {
    const messages = await context.window();
    const exposedApiKey = await runtime.secrets.expose(this.apiKey);
    const apiKey = exposedApiKey ?? process.env.SAIL_API_KEY;
    const headers = await runtime.secrets.expose(this.headers);

    const openai = createOpenAI({
      baseURL: this.baseURL,
      apiKey,
      headers,
      fetch: createSailFetch({
        serviceTier: this.serviceTier,
        reasoningEffort: this.reasoningEffort,
        mode: this.mode,
      }),
    });

    const languageModel =
      this.mode === "responses" ? openai.responses(this.model) : openai.chat(this.model);

    for (let attempt = 0; attempt <= this.maxStreamRetries; attempt++) {
      if (runtime.signal?.aborted) {
        return $R.Error(
          Failure.create({
            code: "generator.aborted",
            kind: "cancelled",
            message: "Sail generation aborted.",
            phase: "generate",
            retryable: false,
            runId: null,
            stepId: null,
          }),
        );
      }

      let releaseSlot: (() => void) | null = null;
      let totalTimedOut = false;
      let totalTimer: ReturnType<typeof setTimeout> | null = null;
      try {
        releaseSlot = await sailTransportSemaphore.acquire(runtime.signal);

        const attemptController = new AbortController();
        const totalDeadlinePromise =
          this.streamTotalTimeoutMs > 0
            ? new Promise<never>((_resolve, reject) => {
                totalTimer = setTimeout(() => {
                  totalTimedOut = true;
                  const timeoutErr = new SailStreamTimeoutError("total", this.streamTotalTimeoutMs);
                  attemptController.abort(timeoutErr);
                  reject(timeoutErr);
                }, this.streamTotalTimeoutMs);
              })
            : null;

        const combinedSignal =
          runtime.signal && typeof AbortSignal.any === "function"
            ? AbortSignal.any([runtime.signal, attemptController.signal])
            : runtime.signal ?? attemptController.signal;

        const params = {
          model: languageModel,
          instructions: this.instructions,
          messages: [...messages],
          tools: toModelTools(runtime.tools, { strict: false }),
          maxRetries: 0,
          include: { requestBody: false },
          allowSystemInMessages: true,
          abortSignal: combinedSignal,
          telemetry: createAiSdkTelemetry(),
          ...(this.mode === "responses"
            ? { providerOptions: { openai: { store: false } } }
            : {}),
          ...(this.maxOutputTokens !== undefined ? { maxOutputTokens: this.maxOutputTokens } : {}),
        };

        const workPromise = this.stream
          ? (async () => {
              const result = streamText(params);
              const rawStream = result.stream;
              // Attach noop handlers AFTER claiming `result.stream` so AI SDK does not
              // eagerly kick off an extra `consumeStream()` tee before `result.stream`.
              Promise.resolve(result.responseMessages).catch(() => {});
              Promise.resolve(result.finishReason).catch(() => {});
              Promise.resolve(result.usage).catch(() => {});
              const boundedStream = withStreamTimeouts(rawStream, {
                idleTimeoutMs: this.streamIdleTimeoutMs,
                totalTimeoutMs: this.streamTotalTimeoutMs,
                signal: combinedSignal,
                onTimeout: (reason) => {
                  const timeoutMs =
                    reason === "total" ? this.streamTotalTimeoutMs : this.streamIdleTimeoutMs;
                  attemptController.abort(new SailStreamTimeoutError(reason, timeoutMs));
                },
              });
              await emitAiSdkStream(boundedStream, (event) => runtime.emit(event));
              return {
                responseMessages: await result.responseMessages,
                finishReason: await result.finishReason,
                usage: await result.usage,
              };
            })()
          : (async () => {
              const result = await generateText(params);
              return {
                responseMessages: result.responseMessages,
                finishReason: result.finishReason,
                usage: result.usage,
              };
            })();

        workPromise.catch(() => {});
        const output = totalDeadlinePromise
          ? await Promise.race([workPromise, totalDeadlinePromise])
          : await workPromise;

        if (totalTimer) clearTimeout(totalTimer);
        releaseSlot();
        releaseSlot = null;
        return $R.Success(output);
      } catch (rawErr) {
        if (totalTimer) clearTimeout(totalTimer);
        if (releaseSlot) {
          releaseSlot();
          releaseSlot = null;
        }
        if (runtime.signal?.aborted) {
          return generateWithAiSdk(async () => {
            throw rawErr;
          });
        }
        const effectiveErr =
          totalTimedOut && !(rawErr instanceof SailStreamTimeoutError)
            ? new SailStreamTimeoutError("total", this.streamTotalTimeoutMs)
            : rawErr;

        if (attempt < this.maxStreamRetries && isRetryableStreamError(effectiveErr)) {
          const jitter = 0.75 + Math.random() * 0.5;
          const backoffMs = Math.min(15_000, Math.round(1_500 * 2 ** attempt * jitter));
          const reason = effectiveErr instanceof Error ? effectiveErr.message.slice(0, 120) : String(effectiveErr);
          console.warn(`[sail] retry ${attempt + 1}/${this.maxStreamRetries} model=${this.model} backoff=${backoffMs}ms reason=${reason}`);
          await sleepWithAbort(backoffMs, runtime.signal);
          continue;
        }

        // All internal stream/transport retries are exhausted. Return `retryable: false` so
        // Luna's InProcessEngine does NOT enter `status: "waiting" (retry)` — whose Alarm uses
        // float `until` timestamps that can fire 1ms early and deadlock `activateDueRun` forever.
        return $R.Error(
          Failure.create({
            code:
              effectiveErr instanceof SailStreamTimeoutError
                ? "generator.stream-timeout"
                : "generator.stream-error",
            kind: "provider",
            message: effectiveErr instanceof Error ? effectiveErr.message : String(effectiveErr),
            phase: "generate",
            retryable: false,
            runId: null,
            stepId: null,
          }),
        );
      }
    }

    return $R.Error(
      Failure.create({
        code: "generator.stream-timeout",
        kind: "provider",
        message: "Sail generation exhausted stream retries.",
        phase: "generate",
        retryable: false,
        runId: null,
        stepId: null,
      }),
    );
  }
}

export { createSailFetch };

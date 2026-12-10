import { describe, expect, it } from "vitest";
import { aggregateBlocksUsage } from "../generators/cost.js";
import {
  EXPERIMENT_ARMS,
  lookupModelPrice,
  normalizeSailReasoningEffort,
  normalizeSailServiceTier,
  resolveModelSpec,
  resolveSwarmBackend,
  SAIL_MODEL_CAPABILITIES,
  toLunaGeneratorConfig,
} from "../generators/profiles.js";
import {
  createSailFetch,
  isRetryableStreamError,
  SailGenerator,
  SailStreamTimeoutError,
  withStreamTimeouts,
} from "../generators/sail.js";
import {
  buildSingleAgentSystemPrompt,
  buildSubagentSystemPrompt,
  buildSwarmLeadSystemPrompt,
  SHARED_ISSUE_STANDARD,
} from "../prompts/issues-playbook.js";

describe("SailGenerator & Cost Accounting", () => {
  it("serializes and parses cleanly with responses as default mode", async () => {
    const gen = new SailGenerator(
      "moonshotai/Kimi-K3.1-Pro",
      "You are an investigator.",
      "flex",
      "medium",
      "responses",
      "https://api.sailresearch.com/v1",
      { $secret: "sail_api_key" },
    );

    const serialized = await gen.$serialize();
    expect(serialized.mode).toBe("responses");
    const parsed = await SailGenerator.$parse(serialized);
    expect(parsed.model).toBe("moonshotai/Kimi-K3.1-Pro");
    expect(parsed.serviceTier).toBe("flex");
    expect(parsed.reasoningEffort).toBe("medium");
    expect(parsed.mode).toBe("responses");
  });

  it("injects service_tier and nested reasoning.effort for Uint8Array and string bodies", async () => {
    let capturedBody: Record<string, unknown> | null = null;
    const mockFetch: typeof fetch = async (_url, init) => {
      capturedBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    };

    const sailFetch = createSailFetch({
      serviceTier: "balanced",
      reasoningEffort: "high",
      mode: "responses",
      baseFetch: mockFetch,
    });

    const bytes = new TextEncoder().encode(
      JSON.stringify({ model: "moonshotai/Kimi-K3.1-Pro", input: "hi" }),
    );
    await sailFetch("https://api.sailresearch.com/v1/responses", {
      method: "POST",
      body: bytes,
    });

    expect(capturedBody).toMatchObject({
      service_tier: "balanced",
      reasoning: { effort: "high" },
    });
  });

  it("bills Anthropic cacheWriteTokens and throws on unknown models", () => {
    const spec = { provider: "anthropic" as const, model: "claude-sonnet-5-5" };
    const price = lookupModelPrice(spec);
    expect(price.cacheWriteInput).toBe(2.5);

    const usage = aggregateBlocksUsage(
      [
        {
          id: "b1",
          items: [],
          metadata: {
            usage: {
              inputTokens: 1_000_000,
              inputTokenDetails: {
                noCacheTokens: 100_000,
                cacheReadTokens: 400_000,
                cacheWriteTokens: 500_000,
              },
              outputTokens: 100_000,
              outputTokenDetails: { textTokens: 80_000, reasoningTokens: 20_000 },
              totalTokens: 1_100_000,
            },
          },
        } as never,
      ],
      spec,
    );

    // 0.1*2 + 0.4*0.1 + 0.5*2.5 + 0.1*10 = 0.2 + 0.04 + 1.25 + 1.0 = 2.49
    expect(usage.cacheWriteInputTokens).toBe(500_000);
    expect(usage.costUsd).toBeCloseTo(2.49, 6);

    expect(() =>
      lookupModelPrice({ provider: "sail", model: "unknown/model", serviceTier: "flex" }),
    ).toThrow(/Missing pricing entry/);
  });

  it("retries transient HTTP/2 headers timeouts and 503 errors gracefully in createSailFetch", async () => {
    let calls = 0;
    const flakyFetch: typeof fetch = async () => {
      calls += 1;
      if (calls === 1) {
        throw new Error('Cannot connect to API: HTTP/2: "headers timeout after 300000"');
      }
      if (calls === 2) {
        return new Response(JSON.stringify({ error: "transient overload" }), { status: 503 });
      }
      return new Response(JSON.stringify({ id: "resp_ok", status: "completed" }), { status: 200 });
    };

    const sailFetch = createSailFetch({
      serviceTier: "balanced",
      reasoningEffort: "high",
      mode: "responses",
      baseFetch: flakyFetch,
      maxTransportRetries: 3,
      retryBaseDelayMs: 5,
      requestTimeoutMs: 5_000,
    });

    const res = await sailFetch("https://api.sailresearch.com/v1/responses", {
      method: "POST",
      body: JSON.stringify({ model: "zai-org/GLM-5.3", input: "hello" }),
    });
    expect(res.status).toBe(200);
    expect(calls).toBe(3);
  });

  it("equalizes Sail homogeneous reasoning efforts, validates live Sail capabilities, and resolves arbitrary cross-provider pairs", () => {
    expect(EXPERIMENT_ARMS["sail-kimi-swarm"]!.lead.reasoningEffort).toBe("high");
    expect(EXPERIMENT_ARMS["sail-kimi-swarm"]!.subagent.reasoningEffort).toBe("high");
    expect(EXPERIMENT_ARMS["sail-glm53-swarm"]!.lead.reasoningEffort).toBe("high");
    expect(EXPERIMENT_ARMS["sail-glm53-swarm"]!.subagent.reasoningEffort).toBe("high");

    // Unsupported "medium" on Kimi/GLM normalizes cleanly to live-supported "high"
    expect(normalizeSailReasoningEffort("moonshotai/Kimi-K3.1-Pro", "medium")).toBe("high");
    expect(normalizeSailReasoningEffort("zai-org/GLM-5.3", "medium")).toBe("high");
    // Qwen3.6 only supports flex tier
    expect(normalizeSailServiceTier("Qwen/Qwen3.6-35B-A3B", "balanced")).toBe("flex");

    // Arbitrary cross-provider (lead -> subagent) pairs
    const opusDs = resolveSwarmBackend({
      lead: "opus",
      subagent: "ds-flash",
    });
    expect(opusDs.mode).toBe("swarm");
    expect(opusDs.lead).toMatchObject({ provider: "anthropic", model: "claude-opus-5-5" });
    expect(opusDs.subagent).toMatchObject({
      provider: "sail",
      model: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
      serviceTier: "balanced",
      reasoningEffort: "high",
    });

    const astraQwen = resolveSwarmBackend({
      lead: "astra",
      subagent: "qwen36",
      serviceTier: "balanced", // Qwen3.6 must auto-stay on flex!
    });
    expect(astraQwen.lead.provider).toBe("openai");
    expect(astraQwen.subagent.model).toBe("Qwen/Qwen3.6-35B-A3B");
    expect(astraQwen.subagent.serviceTier).toBe("flex");
    expect(astraQwen.subagent.reasoningEffort).toBe("medium");

    const gemmaSpec = resolveModelSpec("gemma4");
    expect(gemmaSpec.model).toBe("nvidia/Gemma-4-31B-IT-NVFP4");
    expect(gemmaSpec.reasoningEffort).toBe("xhigh");
    expect(lookupModelPrice(gemmaSpec).input).toBe(0.11);

    const cliPair = resolveSwarmBackend({ lead: "astra", subagent: "glm53" });
    expect(cliPair.lead.model).toBe("gpt-6.2-astra");
    expect(cliPair.subagent.model).toBe("zai-org/GLM-5.3");
    expect(cliPair.name).toBe("gpt-6-2-astra-to-glm-5-3-swarm");

    // Every preset arm in EXPERIMENT_ARMS must have valid pricing and live-supported Sail efforts/tiers!
    for (const [armName, cfg] of Object.entries(EXPERIMENT_ARMS)) {
      for (const spec of [cfg.lead, cfg.subagent]) {
        expect(() => lookupModelPrice(spec), `pricing missing for ${armName}`).not.toThrow();
        if (spec.provider === "sail") {
          const cap = SAIL_MODEL_CAPABILITIES[spec.model];
          expect(cap, `missing Sail capability for ${spec.model}`).toBeDefined();
          expect(cap!.supportedTiers).toContain(spec.serviceTier ?? "balanced");
          if (spec.reasoningEffort) {
            expect(cap!.supportedEfforts).toContain(spec.reasoningEffort);
          }
          const genCfg = toLunaGeneratorConfig(spec, "test");
          expect(genCfg.$id).toBe("generator:sail");
        }
      }
    }
  });

  it("unifies Single/Swarm issue rubric, keeps subagent prompt clean, and has zero benchmark-specific leakage", () => {
    const single = buildSingleAgentSystemPrompt();
    const lead = buildSwarmLeadSystemPrompt({ maxConcurrentSubagents: 12 });
    const sub = buildSubagentSystemPrompt("finance-slice");

    // Exact verbatim issue standard shared across Single and Swarm Lead
    expect(single).toContain(SHARED_ISSUE_STANDARD.trim());
    expect(lead).toContain(SHARED_ISSUE_STANDARD.trim());

    const extractTag = (src: string, tag: string) => {
      const m = src.match(new RegExp(`<${tag}>[\\s\\S]*?</${tag}>`));
      return m ? m[0] : "";
    };
    expect(extractTag(single, "context_hygiene")).toBe(extractTag(lead, "context_hygiene"));
    expect(extractTag(single, "context_hygiene")).toBe(extractTag(sub, "context_hygiene"));
    expect(extractTag(single, "issue_standard")).toBe(extractTag(lead, "issue_standard"));

    // Clean Lead-as-Verifier + Subagent root-cause/evidence/assumptions/coverage rubric
    expect(lead).toMatch(/You Are the Verifier/i);
    expect(lead).toMatch(/spawn_subagent/i);
    expect(lead).not.toMatch(/verification_id/i);
    expect(lead).not.toMatch(/submit_verdict/i);
    expect(sub).toMatch(/Assumptions/i);
    expect(sub).toMatch(/Coverage/i);

    // Zero benchmark-specific hints / hardcoded attribute keys / decoy carve-outs
    const leakedPatterns = [
      /an application error/i,
      /echoing mock\/login credentials/i,
      /Legitimate policy refusals\/clarifications/i,
      /missing API keys\/dependencies\/files/i,
      /HTTP 200 responses, opaque error payloads/i,
      /multi-session state\/workspace loss/i,
      /unauthorized external sends violating explicit holds/i,
      /one model entering repetitive tool-call loops across multiple tools/i,
      /app\.workflow/i,
      /app\.domain/i,
      /app\.region/i,
    ];
    for (const prompt of [single, lead, sub]) {
      for (const pat of leakedPatterns) {
        expect(prompt).not.toMatch(pat);
      }
    }
  });

  it("enforces per-chunk SSE idle timeout and total deadline via withStreamTimeouts", async () => {
    // 1. Normal fast stream passes through intact
    async function* fastStream() {
      yield "chunk-1";
      yield "chunk-2";
    }
    const collected: string[] = [];
    for await (const chunk of withStreamTimeouts(fastStream(), {
      idleTimeoutMs: 200,
      totalTimeoutMs: 1_000,
    })) {
      collected.push(chunk);
    }
    expect(collected).toEqual(["chunk-1", "chunk-2"]);

    // 2. Wedged SSE stream after first chunk triggers idle timeout & onTimeout("idle")
    let idleReason: string | null = null;
    async function* stalledStream() {
      yield "first";
      await new Promise(() => {}); // hangs forever like wedged Sail SSE socket
    }
    const boundedIdle = withStreamTimeouts(stalledStream(), {
      idleTimeoutMs: 30,
      totalTimeoutMs: 500,
      onTimeout: (r) => {
        idleReason = r;
      },
    });
    const seenBeforeStall: string[] = [];
    let caughtIdle: unknown = null;
    try {
      for await (const chunk of boundedIdle) {
        seenBeforeStall.push(chunk);
      }
    } catch (err) {
      caughtIdle = err;
    }
    expect(seenBeforeStall).toEqual(["first"]);
    expect(caughtIdle).toBeInstanceOf(SailStreamTimeoutError);
    expect((caughtIdle as SailStreamTimeoutError).reason).toBe("idle");
    expect(idleReason).toBe("idle");

    // 3. Trickling infinite stream exceeds total deadline
    let totalReason: string | null = null;
    async function* tricklingStream() {
      let i = 0;
      while (true) {
        await new Promise((r) => setTimeout(r, 15));
        yield `tick-${i++}`;
      }
    }
    const boundedTotal = withStreamTimeouts(tricklingStream(), {
      idleTimeoutMs: 100,
      totalTimeoutMs: 55,
      onTimeout: (r) => {
        totalReason = r;
      },
    });
    let caughtTotal: unknown = null;
    try {
      for await (const _chunk of boundedTotal) {
        // drain until total timeout fires
      }
    } catch (err) {
      caughtTotal = err;
    }
    expect(caughtTotal).toBeInstanceOf(SailStreamTimeoutError);
    expect((caughtTotal as SailStreamTimeoutError).reason).toBe("total");
    expect(totalReason).toBe("total");

    // 4. Retry classifier handles timeout/stream errors vs non-retryable 400s
    expect(isRetryableStreamError(new SailStreamTimeoutError("idle", 120_000))).toBe(true);
    const streamProvErr = Object.assign(new Error("upstream stream reset"), {
      name: "AI_StreamProviderError",
      statusCode: 503,
    });
    expect(isRetryableStreamError(streamProvErr)).toBe(true);
    const badReqErr = Object.assign(new Error("invalid schema"), {
      name: "AI_StreamProviderError",
      statusCode: 400,
      isRetryable: false,
    });
    expect(isRetryableStreamError(badReqErr)).toBe(false);
  });
});

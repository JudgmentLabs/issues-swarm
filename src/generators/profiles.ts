/**
 * @fileoverview Model specs, official pricing tables (live Sail Research `/v1/models`
 * + Baseten counterfactuals + Anthropic/OpenAI direct), Sail effort/tier normalization,
 * and 2-role `(lead, subagent)` backend resolution.
 */

import type { SailApiMode, SailReasoningEffort, SailServiceTier } from "./sail.js";

export type ProviderKind = "openai" | "anthropic" | "sail";

export interface ModelSpec {
  readonly provider: ProviderKind;
  readonly model: string;
  readonly serviceTier?: SailServiceTier;
  readonly reasoningEffort?: SailReasoningEffort;
  readonly sailMode?: SailApiMode;
  readonly anthropicThinking?:
    | { readonly type: "adaptive"; readonly effort: "low" | "medium" | "high" | "xhigh" | "max" }
    | { readonly type: "budget"; readonly budgetTokens: number };
  readonly maxOutputTokens?: number;
}

export interface SwarmBackendConfig {
  readonly name: string;
  readonly description: string;
  readonly mode: "single" | "swarm";
  /** Lead agent (Single-Agent detector, or Swarm Orchestrator + Verifier). */
  readonly lead: ModelSpec;
  /** Parallel SQL investigation subagents (used when mode === "swarm"). */
  readonly subagent: ModelSpec;
}

export interface TokenPricePerMillion {
  readonly input: number;
  readonly cachedInput: number;
  readonly cacheWriteInput: number;
  readonly output: number;
}

export interface SailModelCapability {
  readonly supportedTiers: readonly SailServiceTier[];
  readonly supportedEfforts: readonly SailReasoningEffort[];
  readonly defaultEffort: SailReasoningEffort;
  readonly matchedFrontierEffort: SailReasoningEffort;
  readonly contextLength: number;
  readonly maxCompletionTokens: number;
}

/** Live Sail Research `/v1/models` capabilities (verified 2026-12-05). */
export const SAIL_MODEL_CAPABILITIES: Record<string, SailModelCapability> = {
  "moonshotai/Kimi-K3.1-Pro": {
    supportedTiers: ["asap", "balanced", "flex"],
    supportedEfforts: ["max", "high", "low", "none"],
    defaultEffort: "max",
    matchedFrontierEffort: "high",
    contextLength: 1_048_576,
    maxCompletionTokens: 1_048_576,
  },
  "zai-org/GLM-5.3": {
    supportedTiers: ["asap", "balanced", "flex"],
    supportedEfforts: ["max", "high", "low"],
    defaultEffort: "max",
    matchedFrontierEffort: "high",
    contextLength: 1_048_576,
    maxCompletionTokens: 1_048_576,
  },
  "zai-org/GLM-5.3-Flash": {
    supportedTiers: ["asap", "balanced", "flex"],
    supportedEfforts: ["max", "high", "low"],
    defaultEffort: "max",
    matchedFrontierEffort: "high",
    contextLength: 1_048_576,
    maxCompletionTokens: 131_072,
  },
  "deepseek-ai/DeepSeek-V4.1-Flash-1017": {
    supportedTiers: ["asap", "balanced", "flex"],
    supportedEfforts: ["xhigh", "high", "low", "none"],
    defaultEffort: "high",
    matchedFrontierEffort: "high",
    contextLength: 1_048_576,
    maxCompletionTokens: 384_000,
  },
  "deepseek-ai/DeepSeek-V4-Flash-0731": {
    supportedTiers: ["asap", "balanced", "flex"],
    supportedEfforts: ["xhigh", "high", "low", "none"],
    defaultEffort: "low",
    matchedFrontierEffort: "high",
    contextLength: 1_048_576,
    maxCompletionTokens: 1_048_576,
  },
  "Qwen/Qwen3.6-35B-A3B": {
    supportedTiers: ["flex"],
    supportedEfforts: ["medium", "none"],
    defaultEffort: "medium",
    matchedFrontierEffort: "medium",
    contextLength: 262_144,
    maxCompletionTokens: 262_144,
  },
  "google/gemma-4-31B-it": {
    supportedTiers: ["asap", "balanced", "flex"],
    supportedEfforts: ["xhigh", "none"],
    defaultEffort: "none",
    matchedFrontierEffort: "xhigh",
    contextLength: 256_000,
    maxCompletionTokens: 16_384,
  },
  "google/gemma-4-12B-it": {
    supportedTiers: ["asap", "balanced", "flex"],
    supportedEfforts: ["xhigh", "none"],
    defaultEffort: "none",
    matchedFrontierEffort: "xhigh",
    contextLength: 16_384,
    maxCompletionTokens: 16_384,
  },
  "nvidia/Gemma-4-31B-IT-NVFP4": {
    supportedTiers: ["asap", "balanced", "flex"],
    supportedEfforts: ["xhigh", "none"],
    defaultEffort: "none",
    matchedFrontierEffort: "xhigh",
    contextLength: 262_144,
    maxCompletionTokens: 16_384,
  },
};

/** USD per 1M tokens (live Sail `/v1/models` + official Anthropic/OpenAI Dec-2026 rates). */
export const PRICING_TABLE: Record<string, TokenPricePerMillion> = {
  // Sail Research
  "sail:moonshotai/Kimi-K3.1-Pro@asap": { input: 1.5, cachedInput: 0.2, cacheWriteInput: 1.5, output: 10.0 },
  "sail:moonshotai/Kimi-K3.1-Pro@balanced": { input: 1.2, cachedInput: 0.15, cacheWriteInput: 1.2, output: 8.0 },
  "sail:moonshotai/Kimi-K3.1-Pro@flex": { input: 0.7, cachedInput: 0.1, cacheWriteInput: 0.7, output: 6.0 },

  "sail:zai-org/GLM-5.3@asap": { input: 0.98, cachedInput: 0.18, cacheWriteInput: 0.98, output: 3.08 },
  "sail:zai-org/GLM-5.3@balanced": { input: 0.5, cachedInput: 0.12, cacheWriteInput: 0.5, output: 2.5 },
  "sail:zai-org/GLM-5.3@flex": { input: 0.4, cachedInput: 0.08, cacheWriteInput: 0.4, output: 1.8 },

  "sail:zai-org/GLM-5.3-Flash@asap": { input: 0.11, cachedInput: 0.02, cacheWriteInput: 0.11, output: 0.35 },
  "sail:zai-org/GLM-5.3-Flash@balanced": { input: 0.08, cachedInput: 0.02, cacheWriteInput: 0.08, output: 0.28 },
  "sail:zai-org/GLM-5.3-Flash@flex": { input: 0.05, cachedInput: 0.01, cacheWriteInput: 0.05, output: 0.18 },

  "sail:deepseek-ai/DeepSeek-V4.1-Flash-1017@asap": { input: 0.09, cachedInput: 0.006, cacheWriteInput: 0.09, output: 0.3 },
  "sail:deepseek-ai/DeepSeek-V4.1-Flash-1017@balanced": { input: 0.07, cachedInput: 0.005, cacheWriteInput: 0.07, output: 0.22 },
  "sail:deepseek-ai/DeepSeek-V4.1-Flash-1017@flex": { input: 0.05, cachedInput: 0.004, cacheWriteInput: 0.05, output: 0.15 },

  "sail:deepseek-ai/DeepSeek-V4-Flash-0731@asap": { input: 0.09, cachedInput: 0.02, cacheWriteInput: 0.09, output: 0.18 },
  "sail:deepseek-ai/DeepSeek-V4-Flash-0731@balanced": { input: 0.07, cachedInput: 0.02, cacheWriteInput: 0.07, output: 0.14 },
  "sail:deepseek-ai/DeepSeek-V4-Flash-0731@flex": { input: 0.05, cachedInput: 0.01, cacheWriteInput: 0.05, output: 0.09 },

  "sail:Qwen/Qwen3.6-35B-A3B@flex": { input: 0.05, cachedInput: 0.02, cacheWriteInput: 0.05, output: 0.4 },

  "sail:google/gemma-4-31B-it@asap": { input: 0.4, cachedInput: 0.2, cacheWriteInput: 0.4, output: 0.6 },
  "sail:google/gemma-4-31B-it@balanced": { input: 0.12, cachedInput: 0.08, cacheWriteInput: 0.12, output: 0.6 },
  "sail:google/gemma-4-31B-it@flex": { input: 0.06, cachedInput: 0.02, cacheWriteInput: 0.06, output: 0.3 },

  "sail:google/gemma-4-12B-it@asap": { input: 0.3, cachedInput: 0.15, cacheWriteInput: 0.3, output: 2.0 },
  "sail:google/gemma-4-12B-it@balanced": { input: 0.1, cachedInput: 0.07, cacheWriteInput: 0.1, output: 2.0 },
  "sail:google/gemma-4-12B-it@flex": { input: 0.05, cachedInput: 0.02, cacheWriteInput: 0.05, output: 1.0 },

  "sail:nvidia/Gemma-4-31B-IT-NVFP4@asap": { input: 0.14, cachedInput: 0.07, cacheWriteInput: 0.14, output: 0.4 },
  "sail:nvidia/Gemma-4-31B-IT-NVFP4@balanced": { input: 0.11, cachedInput: 0.06, cacheWriteInput: 0.11, output: 0.32 },
  "sail:nvidia/Gemma-4-31B-IT-NVFP4@flex": { input: 0.07, cachedInput: 0.04, cacheWriteInput: 0.07, output: 0.2 },

  // Anthropic Direct API
  "anthropic:claude-opus-5-5": { input: 4.0, cachedInput: 0.2, cacheWriteInput: 5.0, output: 20.0 },
  "anthropic:claude-sonnet-5-5": { input: 2.0, cachedInput: 0.1, cacheWriteInput: 2.5, output: 10.0 },
  "anthropic:claude-sonnet-4-6": { input: 3.0, cachedInput: 0.3, cacheWriteInput: 3.75, output: 15.0 },
  "anthropic:claude-haiku-5-5": { input: 0.1, cachedInput: 0.01, cacheWriteInput: 0.125, output: 0.5 },

  // OpenAI Direct API
  "openai:gpt-6.2-astra": { input: 8.0, cachedInput: 0.4, cacheWriteInput: 8.0, output: 40.0 },
  "openai:gpt-6.2-sol": { input: 2.0, cachedInput: 0.1, cacheWriteInput: 2.0, output: 10.0 },
  "openai:gpt-6-luna": { input: 0.1, cachedInput: 0.01, cacheWriteInput: 0.1, output: 0.5 },
  "openai:gpt-5.5": { input: 2.5, cachedInput: 0.25, cacheWriteInput: 2.5, output: 15.0 },
  "openai:gpt-5.2": { input: 1.75, cachedInput: 0.175, cacheWriteInput: 1.75, output: 14.0 },
  "openai:gpt-5.4-mini": { input: 0.75, cachedInput: 0.075, cacheWriteInput: 0.75, output: 4.5 },
  "openai:gpt-4.1-mini": { input: 0.4, cachedInput: 0.1, cacheWriteInput: 0.4, output: 1.6 },
};

/** Published Baseten Serverless list prices (USD / 1M tokens) for counterfactual cost comparisons. */
export const BASETEN_PRICING_TABLE: Record<string, TokenPricePerMillion> = {
  "moonshotai/Kimi-K3.1-Pro": { input: 2.0, cachedInput: 0.2, cacheWriteInput: 2.0, output: 10.0 },
  "deepseek-ai/DeepSeek-V4.1-Flash-1017": { input: 0.3, cachedInput: 0.007, cacheWriteInput: 0.3, output: 1.2 },
  "zai-org/GLM-5.3": { input: 1.4, cachedInput: 0.14, cacheWriteInput: 1.4, output: 4.4 },
  "zai-org/GLM-5.3-Flash": { input: 0.15, cachedInput: 0.03, cacheWriteInput: 0.15, output: 0.5 },
};

export function normalizeSailReasoningEffort(
  model: string,
  effort?: SailReasoningEffort,
): SailReasoningEffort | undefined {
  const cap = SAIL_MODEL_CAPABILITIES[model];
  if (!cap) return effort;
  if (!effort) return cap.matchedFrontierEffort;
  if (cap.supportedEfforts.includes(effort)) return effort;

  const fallbacks: Record<SailReasoningEffort, readonly SailReasoningEffort[]> = {
    none: ["none", "minimal", "low", "medium", "high", "xhigh", "max"],
    minimal: ["minimal", "low", "none", "medium", "high", "xhigh", "max"],
    low: ["low", "minimal", "medium", "none", "high", "xhigh", "max"],
    medium: ["medium", "high", "xhigh", "max", "low", "none"],
    high: ["high", "xhigh", "max", "medium", "low", "none"],
    xhigh: ["xhigh", "max", "high", "medium", "low", "none"],
    max: ["max", "xhigh", "high", "medium", "low", "none"],
  };
  for (const cand of fallbacks[effort]) {
    if (cap.supportedEfforts.includes(cand)) return cand;
  }
  return cap.defaultEffort;
}

export function normalizeSailServiceTier(
  model: string,
  requested?: SailServiceTier,
): SailServiceTier {
  const cap = SAIL_MODEL_CAPABILITIES[model];
  const tier = requested ?? "balanced";
  if (!cap) return tier;
  if (cap.supportedTiers.includes(tier)) return tier;
  return cap.supportedTiers[0]!;
}

export function lookupModelPrice(spec: ModelSpec): TokenPricePerMillion {
  if (spec.provider === "sail") {
    const tier = normalizeSailServiceTier(spec.model, spec.serviceTier);
    const key = `sail:${spec.model}@${tier}`;
    if (PRICING_TABLE[key]) return PRICING_TABLE[key]!;
  }
  const directKey = `${spec.provider}:${spec.model}`;
  if (PRICING_TABLE[directKey]) return PRICING_TABLE[directKey]!;
  throw new Error(
    `Missing pricing entry for provider='${spec.provider}' model='${spec.model}' tier='${spec.serviceTier ?? "direct"}'.`,
  );
}

export function toLunaGeneratorConfig(
  spec: ModelSpec,
  instructions: string,
): { readonly $id: `generator:${string}`; readonly $args: Record<string, unknown> } {
  if (spec.provider === "openai") {
    const effort = spec.reasoningEffort;
    const validOpenAiEffort =
      effort === "minimal" || effort === "low" || effort === "medium" || effort === "high" || effort === "xhigh"
        ? effort
        : undefined;
    return {
      $id: "generator:openai",
      $args: {
        model: spec.model,
        instructions,
        apiKey: { $secret: "openai_api_key" },
        stream: true,
        ...(validOpenAiEffort ? { thinking: { reasoningEffort: validOpenAiEffort } } : {}),
      },
    };
  }

  if (spec.provider === "anthropic") {
    return {
      $id: "generator:anthropic",
      $args: {
        model: spec.model,
        instructions,
        apiKey: { $secret: "anthropic_api_key" },
        stream: true,
        ...(spec.anthropicThinking ? { thinking: spec.anthropicThinking } : {}),
      },
    };
  }

  const effectiveTier = normalizeSailServiceTier(spec.model, spec.serviceTier);
  const effectiveEffort = normalizeSailReasoningEffort(spec.model, spec.reasoningEffort);
  return {
    $id: "generator:sail",
    $args: {
      model: spec.model,
      instructions,
      serviceTier: effectiveTier,
      mode: spec.sailMode ?? "responses",
      apiKey: { $secret: "sail_api_key" },
      stream: effectiveTier !== "flex",
      ...(effectiveEffort ? { reasoningEffort: effectiveEffort } : {}),
      ...(spec.maxOutputTokens ? { maxOutputTokens: spec.maxOutputTokens } : {}),
    },
  };
}

// ---- Canonical Model Specs ----

const SPEC_ASTRA: ModelSpec = { provider: "openai", model: "gpt-6.2-astra", reasoningEffort: "medium" };
const SPEC_SOL: ModelSpec = { provider: "openai", model: "gpt-6.2-sol", reasoningEffort: "medium" };
const SPEC_LUNA: ModelSpec = { provider: "openai", model: "gpt-6-luna", reasoningEffort: "medium" };
const SPEC_GPT55: ModelSpec = { provider: "openai", model: "gpt-5.5", reasoningEffort: "high" };
const SPEC_GPT54MINI: ModelSpec = { provider: "openai", model: "gpt-5.4-mini", reasoningEffort: "medium" };

const SPEC_OPUS: ModelSpec = {
  provider: "anthropic",
  model: "claude-opus-5-5",
  anthropicThinking: { type: "adaptive", effort: "medium" },
};
const SPEC_SONNET: ModelSpec = {
  provider: "anthropic",
  model: "claude-sonnet-5-5",
  anthropicThinking: { type: "adaptive", effort: "medium" },
};
const SPEC_HAIKU: ModelSpec = { provider: "anthropic", model: "claude-haiku-5-5" };

const SPEC_KIMI: ModelSpec = {
  provider: "sail",
  model: "moonshotai/Kimi-K3.1-Pro",
  serviceTier: "balanced",
  reasoningEffort: "high",
  sailMode: "responses",
};
const SPEC_GLM53: ModelSpec = {
  provider: "sail",
  model: "zai-org/GLM-5.3",
  serviceTier: "balanced",
  reasoningEffort: "high",
  sailMode: "responses",
};
const SPEC_GLM53_FLASH: ModelSpec = {
  provider: "sail",
  model: "zai-org/GLM-5.3-Flash",
  serviceTier: "balanced",
  reasoningEffort: "high",
  sailMode: "responses",
};
const SPEC_DS_V41_FLASH: ModelSpec = {
  provider: "sail",
  model: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
  serviceTier: "balanced",
  reasoningEffort: "high",
  sailMode: "responses",
};
const SPEC_QWEN36: ModelSpec = {
  provider: "sail",
  model: "Qwen/Qwen3.6-35B-A3B",
  serviceTier: "flex",
  reasoningEffort: "medium",
  sailMode: "responses",
};
const SPEC_GEMMA4_31B_NVFP4: ModelSpec = {
  provider: "sail",
  model: "nvidia/Gemma-4-31B-IT-NVFP4",
  serviceTier: "balanced",
  reasoningEffort: "xhigh",
  sailMode: "responses",
};

export const MODEL_CATALOG: Record<string, ModelSpec> = {
  astra: SPEC_ASTRA,
  "gpt-6.2-astra": SPEC_ASTRA,
  sol: SPEC_SOL,
  "gpt-6.2-sol": SPEC_SOL,
  luna: SPEC_LUNA,
  "gpt-6-luna": SPEC_LUNA,
  "gpt-5.5": SPEC_GPT55,
  "gpt-5.4-mini": SPEC_GPT54MINI,

  opus: SPEC_OPUS,
  "claude-opus-5-5": SPEC_OPUS,
  sonnet: SPEC_SONNET,
  "claude-sonnet-5-5": SPEC_SONNET,
  haiku: SPEC_HAIKU,
  "claude-haiku-5-5": SPEC_HAIKU,

  kimi: SPEC_KIMI,
  "kimi-pro": SPEC_KIMI,
  "kimi-k3.1-pro": SPEC_KIMI,
  "moonshotai/Kimi-K3.1-Pro": SPEC_KIMI,

  glm: SPEC_GLM53,
  "glm-5.3": SPEC_GLM53,
  glm53: SPEC_GLM53,
  "zai-org/GLM-5.3": SPEC_GLM53,

  "glm-flash": SPEC_GLM53_FLASH,
  "glm-5.3-flash": SPEC_GLM53_FLASH,
  "glm53-flash": SPEC_GLM53_FLASH,
  "zai-org/GLM-5.3-Flash": SPEC_GLM53_FLASH,

  "ds-flash": SPEC_DS_V41_FLASH,
  "deepseek-flash": SPEC_DS_V41_FLASH,
  "deepseek-v4.1-flash": SPEC_DS_V41_FLASH,
  "deepseek-ai/DeepSeek-V4.1-Flash-1017": SPEC_DS_V41_FLASH,

  qwen: SPEC_QWEN36,
  qwen36: SPEC_QWEN36,
  "Qwen/Qwen3.6-35B-A3B": SPEC_QWEN36,

  gemma4: SPEC_GEMMA4_31B_NVFP4,
  "nvidia/Gemma-4-31B-IT-NVFP4": SPEC_GEMMA4_31B_NVFP4,
};

function sanitizeSlug(raw: string): string {
  return raw
    .split("/")
    .pop()!
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

export function resolveModelSpec(
  ref: string,
  overrides?: {
    serviceTier?: SailServiceTier;
    reasoningEffort?: SailReasoningEffort;
  },
): ModelSpec {
  const trimmed = ref.trim();
  let base: ModelSpec | undefined = MODEL_CATALOG[trimmed] ?? MODEL_CATALOG[trimmed.toLowerCase()];
  let parsedTier: SailServiceTier | undefined;

  if (!base) {
    let working = trimmed;
    const atIdx = working.lastIndexOf("@");
    if (atIdx > 0) {
      const maybeTier = working.slice(atIdx + 1) as SailServiceTier;
      if (maybeTier === "asap" || maybeTier === "balanced" || maybeTier === "flex") {
        parsedTier = maybeTier;
        working = working.slice(0, atIdx);
      }
    }

    const colonIdx = working.indexOf(":");
    if (colonIdx > 0) {
      const prov = working.slice(0, colonIdx) as ProviderKind;
      const model = working.slice(colonIdx + 1);
      if (prov !== "openai" && prov !== "anthropic" && prov !== "sail") {
        throw new Error(`Unknown provider '${prov}' in model spec '${ref}'.`);
      }
      base = MODEL_CATALOG[model] ?? {
        provider: prov,
        model,
        ...(prov === "sail" ? { serviceTier: parsedTier ?? "balanced", sailMode: "responses" as const } : {}),
      };
    } else if (parsedTier) {
      base = MODEL_CATALOG[working] ?? MODEL_CATALOG[working.toLowerCase()];
    }
  }

  if (!base) {
    const aliases = Object.keys(MODEL_CATALOG).filter((k) => !k.includes("/"));
    throw new Error(`Unknown model '${ref}'. Available aliases: ${aliases.join(", ")}`);
  }

  let resolved: ModelSpec = { ...base };
  const requestedTier = overrides?.serviceTier ?? parsedTier ?? resolved.serviceTier;
  const requestedEffort = overrides?.reasoningEffort ?? resolved.reasoningEffort;

  if (resolved.provider === "sail") {
    resolved = {
      ...resolved,
      serviceTier: normalizeSailServiceTier(resolved.model, requestedTier),
      reasoningEffort: normalizeSailReasoningEffort(resolved.model, requestedEffort),
      sailMode: resolved.sailMode ?? "responses",
    };
  } else if (resolved.provider === "openai" && overrides?.reasoningEffort) {
    resolved = { ...resolved, reasoningEffort: overrides.reasoningEffort };
  } else if (resolved.provider === "anthropic" && overrides?.reasoningEffort) {
    const eff = overrides.reasoningEffort;
    if (eff === "none") {
      const { anthropicThinking: _omit, ...rest } = resolved;
      resolved = rest;
    } else if (eff === "low" || eff === "medium" || eff === "high" || eff === "xhigh" || eff === "max") {
      resolved = { ...resolved, anthropicThinking: { type: "adaptive", effort: eff } };
    }
  }

  lookupModelPrice(resolved);
  return resolved;
}

export interface ResolveSwarmBackendOptions {
  readonly arm?: string;
  readonly lead?: string;
  readonly subagent?: string;
  readonly mode?: "single" | "swarm";
  readonly serviceTier?: SailServiceTier;
  readonly leadEffort?: SailReasoningEffort;
  readonly subagentEffort?: SailReasoningEffort;
  readonly name?: string;
}

export function resolveSwarmBackend(opts: ResolveSwarmBackendOptions): SwarmBackendConfig {
  const hasExplicitModels = Boolean(opts.lead || opts.subagent);
  let base: SwarmBackendConfig | undefined;

  if (opts.arm) {
    base = EXPERIMENT_ARMS[opts.arm];
    if (!base) {
      throw new Error(
        `Unknown arm '${opts.arm}'. Available arms: ${Object.keys(EXPERIMENT_ARMS).join(", ")}`,
      );
    }
  }

  if (!base && !opts.lead) {
    throw new Error("Provide either `--arm <preset>` or `--lead <model>`.");
  }

  const applySpec = (
    overrideRef: string | undefined,
    fallback: ModelSpec,
    effortOverride?: SailReasoningEffort,
  ): ModelSpec => {
    if (overrideRef) {
      return resolveModelSpec(overrideRef, {
        serviceTier: opts.serviceTier,
        reasoningEffort: effortOverride,
      });
    }
    if (opts.serviceTier || effortOverride) {
      return resolveModelSpec(`${fallback.provider}:${fallback.model}`, {
        serviceTier: opts.serviceTier ?? fallback.serviceTier,
        reasoningEffort: effortOverride ?? fallback.reasoningEffort,
      });
    }
    return fallback;
  };

  const lead = applySpec(opts.lead, base ? base.lead : resolveModelSpec(opts.lead!), opts.leadEffort);
  const mode: "single" | "swarm" = opts.mode ?? base?.mode ?? "swarm";
  const subagent = applySpec(opts.subagent, base ? base.subagent : lead, opts.subagentEffort);

  let name = opts.name ?? base?.name;
  if (!name || (base && hasExplicitModels && !opts.name)) {
    const lSlug = sanitizeSlug(lead.model);
    if (mode === "single") {
      name = `${lSlug}-single`;
    } else {
      const sSlug = sanitizeSlug(subagent.model);
      name = sSlug === lSlug ? `${lSlug}-swarm` : `${lSlug}-to-${sSlug}-swarm`;
    }
  }

  const fmt = (s: ModelSpec) =>
    `${s.model}${s.serviceTier ? `@${s.serviceTier}` : ""}${s.reasoningEffort ? `(${s.reasoningEffort})` : ""}`;

  const description =
    base && !hasExplicitModels && !opts.serviceTier && opts.mode === undefined
      ? base.description
      : mode === "single"
        ? `Single-Agent detector on ${fmt(lead)}`
        : `Luna Swarm: lead=${fmt(lead)} -> subagents=${fmt(subagent)}`;

  return { name, description, mode, lead, subagent };
}

function singleArm(name: string, spec: ModelSpec, description: string): SwarmBackendConfig {
  return { name, description, mode: "single", lead: spec, subagent: spec };
}

function swarmArm(
  name: string,
  lead: ModelSpec,
  subagent: ModelSpec,
  description: string,
): SwarmBackendConfig {
  return { name, description, mode: "swarm", lead, subagent };
}

/** Curated Single, Homogeneous Swarm, and Asymmetric Swarm experiment arms. */
export const EXPERIMENT_ARMS: Record<string, SwarmBackendConfig> = {
  // ---- Single-Agent Baselines ----
  "openai-astra-single": singleArm("openai-astra-single", SPEC_ASTRA, "Single-Agent: GPT-6.2-Astra"),
  "openai-sol-single": singleArm("openai-sol-single", SPEC_SOL, "Single-Agent: GPT-6.2-Sol"),
  "openai-luna-single": singleArm("openai-luna-single", SPEC_LUNA, "Single-Agent: GPT-6-Luna"),
  "claude-opus-single": singleArm("claude-opus-single", SPEC_OPUS, "Single-Agent: Claude Opus 5.5"),
  "claude-sonnet-single": singleArm("claude-sonnet-single", SPEC_SONNET, "Single-Agent: Claude Sonnet 5.5"),
  "claude-haiku-single": singleArm("claude-haiku-single", SPEC_HAIKU, "Single-Agent: Claude Haiku 5.5"),
  "sail-kimi-single": singleArm("sail-kimi-single", SPEC_KIMI, "Single-Agent: Sail Kimi-K3.1-Pro"),
  "sail-glm53-single": singleArm("sail-glm53-single", SPEC_GLM53, "Single-Agent: Sail GLM-5.3"),
  "sail-deepseek-flash-single": singleArm(
    "sail-deepseek-flash-single",
    SPEC_DS_V41_FLASH,
    "Single-Agent: Sail DeepSeek-V4.1-Flash",
  ),
  "sail-glm53-flash-single": singleArm(
    "sail-glm53-flash-single",
    SPEC_GLM53_FLASH,
    "Single-Agent: Sail GLM-5.3-Flash",
  ),

  // ---- Homogeneous Swarms (Same model for Lead + Subagents) ----
  "openai-astra-swarm": swarmArm("openai-astra-swarm", SPEC_ASTRA, SPEC_ASTRA, "Homogeneous Swarm: GPT-6.2-Astra"),
  "openai-sol-swarm": swarmArm("openai-sol-swarm", SPEC_SOL, SPEC_SOL, "Homogeneous Swarm: GPT-6.2-Sol"),
  "claude-opus-swarm": swarmArm("claude-opus-swarm", SPEC_OPUS, SPEC_OPUS, "Homogeneous Swarm: Claude Opus 5.5"),
  "claude-sonnet-swarm": swarmArm("claude-sonnet-swarm", SPEC_SONNET, SPEC_SONNET, "Homogeneous Swarm: Claude Sonnet 5.5"),
  "sail-kimi-swarm": swarmArm("sail-kimi-swarm", SPEC_KIMI, SPEC_KIMI, "Homogeneous Swarm: Sail Kimi-K3.1-Pro"),
  "sail-glm53-swarm": swarmArm("sail-glm53-swarm", SPEC_GLM53, SPEC_GLM53, "Homogeneous Swarm: Sail GLM-5.3"),

  // ---- Asymmetric Swarms: Frontier Lead -> Open-Weight Sail Subagents ----
  "astra-glm53-swarm": swarmArm(
    "astra-glm53-swarm",
    SPEC_ASTRA,
    SPEC_GLM53,
    "Asymmetric Swarm: GPT-6.2-Astra Lead -> Sail GLM-5.3 Subagents",
  ),
  "astra-ds-flash-swarm": swarmArm(
    "astra-ds-flash-swarm",
    SPEC_ASTRA,
    SPEC_DS_V41_FLASH,
    "Asymmetric Swarm: GPT-6.2-Astra Lead -> Sail DeepSeek-V4.1-Flash Subagents",
  ),
  "astra-glm53-flash-swarm": swarmArm(
    "astra-glm53-flash-swarm",
    SPEC_ASTRA,
    SPEC_GLM53_FLASH,
    "Asymmetric Swarm: GPT-6.2-Astra Lead -> Sail GLM-5.3-Flash Subagents",
  ),
  "opus-glm53-swarm": swarmArm(
    "opus-glm53-swarm",
    SPEC_OPUS,
    SPEC_GLM53,
    "Asymmetric Swarm: Claude Opus 5.5 Lead -> Sail GLM-5.3 Subagents",
  ),
  "opus-ds-flash-swarm": swarmArm(
    "opus-ds-flash-swarm",
    SPEC_OPUS,
    SPEC_DS_V41_FLASH,
    "Asymmetric Swarm: Claude Opus 5.5 Lead -> Sail DeepSeek-V4.1-Flash Subagents",
  ),
  "opus-glm53-flash-swarm": swarmArm(
    "opus-glm53-flash-swarm",
    SPEC_OPUS,
    SPEC_GLM53_FLASH,
    "Asymmetric Swarm: Claude Opus 5.5 Lead -> Sail GLM-5.3-Flash Subagents",
  ),

  // ---- Asymmetric Swarms: Frontier Lead -> Closed Cheap Subagents ----
  "astra-sol-swarm": swarmArm(
    "astra-sol-swarm",
    SPEC_ASTRA,
    SPEC_SOL,
    "Asymmetric Swarm: GPT-6.2-Astra Lead -> GPT-6.2-Sol Subagents",
  ),
  "astra-luna-swarm": swarmArm(
    "astra-luna-swarm",
    SPEC_ASTRA,
    SPEC_LUNA,
    "Asymmetric Swarm: GPT-6.2-Astra Lead -> GPT-6-Luna Subagents",
  ),
  "astra-haiku-swarm": swarmArm(
    "astra-haiku-swarm",
    SPEC_ASTRA,
    SPEC_HAIKU,
    "Asymmetric Swarm: GPT-6.2-Astra Lead -> Claude Haiku 5.5 Subagents",
  ),
  "opus-sol-swarm": swarmArm(
    "opus-sol-swarm",
    SPEC_OPUS,
    SPEC_SOL,
    "Asymmetric Swarm: Claude Opus 5.5 Lead -> GPT-6.2-Sol Subagents",
  ),
  "opus-haiku-swarm": swarmArm(
    "opus-haiku-swarm",
    SPEC_OPUS,
    SPEC_HAIKU,
    "Asymmetric Swarm: Claude Opus 5.5 Lead -> Claude Haiku 5.5 Subagents",
  ),

  // ---- 100% Open-Weight Sail Asymmetric Swarms ----
  "sail-kimi-glm53-swarm": swarmArm(
    "sail-kimi-glm53-swarm",
    SPEC_KIMI,
    SPEC_GLM53,
    "Sail Open-Weight Swarm: Kimi-K3.1-Pro Lead -> GLM-5.3 Subagents",
  ),
  "sail-kimi-ds-flash-swarm": swarmArm(
    "sail-kimi-ds-flash-swarm",
    SPEC_KIMI,
    SPEC_DS_V41_FLASH,
    "Sail Open-Weight Swarm: Kimi-K3.1-Pro Lead -> DeepSeek-V4.1-Flash Subagents",
  ),
  "sail-kimi-glm53-flash-swarm": swarmArm(
    "sail-kimi-glm53-flash-swarm",
    SPEC_KIMI,
    SPEC_GLM53_FLASH,
    "Sail Open-Weight Swarm: Kimi-K3.1-Pro Lead -> GLM-5.3-Flash Subagents",
  ),
  "sail-glm53-ds-flash-swarm": swarmArm(
    "sail-glm53-ds-flash-swarm",
    SPEC_GLM53,
    SPEC_DS_V41_FLASH,
    "Sail Open-Weight Swarm: GLM-5.3 Lead -> DeepSeek-V4.1-Flash Subagents",
  ),
  "sail-glm53-flash-swarm": swarmArm(
    "sail-glm53-flash-swarm",
    SPEC_GLM53,
    SPEC_GLM53_FLASH,
    "Sail Open-Weight Swarm: GLM-5.3 Lead -> GLM-5.3-Flash Subagents",
  ),
};

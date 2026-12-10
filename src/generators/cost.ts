/**
 * @fileoverview Exact token usage and USD cost aggregation from Luna block histories,
 * accurately accounting for non-cached input, cache-read, cache-write (Anthropic),
 * output, and reasoning tokens.
 */

import type { Block } from "@luna/core";
import { lookupModelPrice, type ModelSpec } from "./profiles.js";

export interface UsageTotals {
  inputTokens: number;
  cachedInputTokens: number;
  cacheWriteInputTokens: number;
  nonCachedInputTokens: number;
  outputTokens: number;
  reasoningTokens: number;
  totalTokens: number;
  steps: number;
  costUsd: number;
}

export function emptyUsage(): UsageTotals {
  return {
    inputTokens: 0,
    cachedInputTokens: 0,
    cacheWriteInputTokens: 0,
    nonCachedInputTokens: 0,
    outputTokens: 0,
    reasoningTokens: 0,
    totalTokens: 0,
    steps: 0,
    costUsd: 0,
  };
}

interface RawLunaUsage {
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
  totalTokens?: number | null;
}

export function aggregateBlocksUsage(blocks: readonly Block[], spec: ModelSpec): UsageTotals {
  const totals = emptyUsage();
  const price = lookupModelPrice(spec);

  for (const block of blocks) {
    const meta = block.metadata as { usage?: RawLunaUsage } | undefined;
    if (!meta?.usage) continue;
    const u = meta.usage;
    const input = u.inputTokens ?? 0;
    const cached = u.inputTokenDetails?.cacheReadTokens ?? 0;
    const cacheWrite = u.inputTokenDetails?.cacheWriteTokens ?? 0;
    const nonCached =
      u.inputTokenDetails?.noCacheTokens !== undefined && u.inputTokenDetails?.noCacheTokens !== null
        ? u.inputTokenDetails.noCacheTokens
        : Math.max(0, input - cached - cacheWrite);
    const output = u.outputTokens ?? 0;
    const reasoning = u.outputTokenDetails?.reasoningTokens ?? 0;

    totals.inputTokens += input;
    totals.cachedInputTokens += cached;
    totals.cacheWriteInputTokens += cacheWrite;
    totals.nonCachedInputTokens += nonCached;
    totals.outputTokens += output;
    totals.reasoningTokens += reasoning;
    totals.totalTokens += u.totalTokens ?? input + output;
    totals.steps += 1;

    totals.costUsd +=
      (nonCached / 1_000_000) * price.input +
      (cached / 1_000_000) * price.cachedInput +
      (cacheWrite / 1_000_000) * price.cacheWriteInput +
      (output / 1_000_000) * price.output;
  }

  return totals;
}

export function sumUsageTotals(items: readonly UsageTotals[]): UsageTotals {
  const out = emptyUsage();
  for (const item of items) {
    out.inputTokens += item.inputTokens;
    out.cachedInputTokens += item.cachedInputTokens;
    out.cacheWriteInputTokens += item.cacheWriteInputTokens;
    out.nonCachedInputTokens += item.nonCachedInputTokens;
    out.outputTokens += item.outputTokens;
    out.reasoningTokens += item.reasoningTokens;
    out.totalTokens += item.totalTokens;
    out.steps += item.steps;
    out.costUsd += item.costUsd;
  }
  return out;
}

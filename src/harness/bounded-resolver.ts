/**
 * @fileoverview Step-bounded Luna Resolver wrapping DefaultResolver.
 *
 * Fixes the Luna append-lag off-by-one when counting turns and bounds runaway loops
 * via per-turn `maxSteps` plus an optional lifetime `maxTotalSteps` safety cap.
 */

import { Failure, Resolver } from "@luna/core";
import type { Context, ResolverInput, ResolverRuntime } from "@luna/core";
import { DefaultResolver } from "@luna/resolver-default";
import { z } from "zod";

export class BoundedResolver
  extends Resolver.define(
    "bounded",
    z.strictObject({
      /** Maximum LLM generation steps per user-triggered turn (not cumulative across turns). */
      maxSteps: z.number().int().positive().default(24),
      /** Optional hard lifetime safety cap across all turns of a persistent agent. */
      maxTotalSteps: z.number().int().positive().optional(),
    }),
  )
  implements Resolver
{
  private readonly inner = new DefaultResolver();

  constructor(
    readonly maxSteps: number = 24,
    readonly maxTotalSteps?: number,
  ) {
    super();
  }

  async $serialize() {
    return {
      maxSteps: this.maxSteps,
      ...(this.maxTotalSteps !== undefined ? { maxTotalSteps: this.maxTotalSteps } : {}),
    };
  }

  static override async $parse(args: {
    maxSteps?: number;
    maxTotalSteps?: number;
  }): Promise<BoundedResolver> {
    return new BoundedResolver(args.maxSteps ?? 24, args.maxTotalSteps);
  }

  async resolve(
    input: ResolverInput,
    context: Context,
    runtime: ResolverRuntime,
  ): Promise<
    | { readonly type: "continue" }
    | { readonly type: "wait" }
    | { readonly type: "complete" }
    | { readonly type: "fail"; readonly failure: Failure }
  > {
    const decision = await this.inner.resolve(input, context, runtime);
    if (decision.type !== "continue") {
      return decision;
    }

    // Count committed generated blocks in the CURRENT turn (since the latest user message block)
    // so persistent multi-turn swarm teammates get a full step budget on follow-up turns.
    const blocks = await context.blocks();
    let lastUserBlockIdx = -1;
    for (let i = blocks.length - 1; i >= 0; i--) {
      const b = blocks[i]!;
      const hasUserMsg = b.items.some(
        (it) => it.type === "message" && it.data.role === "user",
      );
      if (hasUserMsg) {
        lastUserBlockIdx = i;
        break;
      }
    }

    const isGeneratedBlock = (b: (typeof blocks)[number]): boolean => {
      const meta = b.metadata as { finishReason?: unknown } | undefined;
      return meta?.finishReason !== undefined;
    };

    const currentTurnBlocks = lastUserBlockIdx >= 0 ? blocks.slice(lastUserBlockIdx + 1) : blocks;
    const priorTurnSteps = currentTurnBlocks.filter(isGeneratedBlock).length;
    const currentTurnSteps = priorTurnSteps + (input.type === "generated" ? 1 : 0);

    const lifetimeSteps =
      blocks.filter(isGeneratedBlock).length + (input.type === "generated" ? 1 : 0);
    const lifetimeCap = this.maxTotalSteps ?? Math.max(this.maxSteps * 5, 100);

    if (currentTurnSteps >= this.maxSteps || lifetimeSteps >= lifetimeCap) {
      return { type: "complete" };
    }
    return decision;
  }
}

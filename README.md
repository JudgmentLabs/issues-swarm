# Judgment Issues Swarm (Luna Runtime)

Reference TypeScript implementation of the **2-role Lead Orchestrator/Verifier + Typed Two-Tier Blackboard Swarm** built on [Judgment Labs'](https://judgmentlabs.ai) **Luna** agent runtime and **Sail Research** inference endpoints, benchmarked in the Judgment Labs × Sail Research study on production agent-trace issue discovery.

## Architecture

Instead of letting one long-context frontier agent exhaust its context window scanning thousands of agent trajectories serially, `issues-swarm` splits discovery into two clean roles over a shared SQLite telemetry mirror (`telemetry.traces`, `telemetry.spans`, `telemetry.scores`, `conversations.observations`):

```mermaid
flowchart LR
    Lead["Lead Agent\n(Orchestrator & Verifier)\nGPT-6.2-Astra / Opus 5.5 / Kimi-K3.1 / GLM-5.3"]
    BB["Typed Two-Tier Blackboard\n(finding · ruled_out · open_lead · coverage)\nSQLite trace_id/span_id validation at write time"]
    S1["Subagent 1\n(SQL + Trace Slice)"]
    S2["Subagent 2\n(SQL + Trace Slice)"]
    SN["Subagent N (up to 24)\n(GLM-5.3-Flash / DS-V4.1-Flash)"]
    DB[("SQLite Telemetry DB\n3,169 traces · 220k spans")]
    Store[("Persisted Issues\nbatch_create_issues")]

    Lead -- "spawn_subagent(name, brief)" --> S1 & S2 & SN
    S1 & S2 & SN -- "SQL + read_trace_batch + get_span" --> DB
    S1 & S2 & SN -- "board_publish (proposed)" --> BB
    BB -. "KV-cache-safe <board_delta> tail footer" .-> S1 & S2 & SN
    Lead -- "board_read / board_curate (promote / hard-delete)" --> BB
    Lead -- "batched verification" --> DB
    Lead -- "deduplicated root causes" --> Store
```

### Key Production Mechanics Implemented Here
- **Two-Role Non-Blocking Fan-Out ([`src/swarm/runtime.ts`](src/swarm/runtime.ts)):** Lead spawns up to `N` parallel subagents (`spawn_subagent` / `message_subagent` / `stop_subagent`) and yields its turn immediately; all subagents execute concurrently in isolated Luna agent contexts and wake Lead once together (no polling tools).
- **Typed Two-Tier Trust Blackboard ([`src/swarm/blackboard.ts`](src/swarm/blackboard.ts), [`src/swarm/tools.ts`](src/swarm/tools.ts)):**
  - Typed entries (`finding`, `ruled_out`, `open_lead`, `coverage`) with deterministic `F# / T# / L# / C#` IDs and `offset` pagination (`board_read`).
  - **Write-time SQLite provenance validation:** every `trace_id` and `span_id` cited in `board_publish` is verified against SQLite before persisting — rejecting hallucinated IDs before they can poison sibling subagents.
  - **Two-tier trust + hard-delete curation:** subagents publish `proposed` entries; only Lead promotes to `verified` or hard-deletes rejected noise (`board_curate`).
  - **KV-cache-safe tail deltas:** system prompts stay 100% immutable; agents automatically receive compact (`<= 1,100`-char) `<board_delta v="N">` footers appended to tool returns only when new entries appear since that agent's cursor.
- **Structured Blackboard Handoff & Flush-on-Wrap-Up ([`src/swarm/runtime.ts`](src/swarm/runtime.ts), [`src/swarm/envelope.ts`](src/swarm/envelope.ts)):**
  - Subagents hitting their step budget keep `toolProviders` intact (preserving KV-cache prefix warmth) and receive `3` bounded wrap-up steps to flush all confirmed findings via `board_publish`.
  - Once a subagent has published to the Blackboard, its prose `<subagent_report>` to Lead is tightly clamped (`2,400` chars) so Lead reads clean `F1..FN` records via `board_read` instead of suffering lost-in-the-middle context rot.
- **Fair Single vs. Swarm Parity ([`src/prompts/issues-playbook.ts`](src/prompts/issues-playbook.ts), [`src/harness/run-issues-agent.ts`](src/harness/run-issues-agent.ts)):** Single-agent and Swarm Lead share verbatim identical `<sql_schema>`, `<context_hygiene>`, `<issue_standard>`, `read_trace_batch` compact triage digests, `get_behavior_traces`, and static `memory/project_context.md`.
- **First-Class Sail Research Generator ([`src/generators/sail.ts`](src/generators/sail.ts), [`src/generators/profiles.ts`](src/generators/profiles.ts)):**
  - Supports Sail's `/v1/responses` and `/v1/chat/completions` endpoints across `asap`, `balanced`, and async `flex` (`202` polling) tiers with `reasoning.effort` and cached-token accounting.
  - Client-side `AsyncSemaphore` (`SAIL_MAX_CONCURRENT_REQUESTS`), fresh TCP sockets (`Connection: close` to avoid Node `undici` stale keep-alive pools), SSE idle/total stream timeouts, and fail-fast billing/auth handling.

## Repository Layout

| Path | Purpose |
|---|---|
| [`src/swarm/runtime.ts`](src/swarm/runtime.ts) | 2-role Lead/Subagent scheduler, turn lifecycle, flush-on-wrap-up, and content-filter recovery |
| [`src/swarm/blackboard.ts`](src/swarm/blackboard.ts) | Typed two-tier Blackboard, SQLite provenance checks, hard-delete curation, and `<board_delta>` rendering |
| [`src/swarm/tools.ts`](src/swarm/tools.ts) | Luna `ToolProvider`s for Lead (`spawn_subagent`, `message_subagent`, `board_read`, `board_curate`) and Subagents (`board_publish`, `board_read`) |
| [`src/swarm/envelope.ts`](src/swarm/envelope.ts) | Report envelopes and clamping constants |
| [`src/generators/sail.ts`](src/generators/sail.ts) | `SailGenerator` for Luna (`/v1/responses`, Flex/Balanced/ASAP tiers, semaphore, stream timeouts & retries) |
| [`src/generators/profiles.ts`](src/generators/profiles.ts) | Model specs, December 2026 pricing tables (Direct Frontier, Sail Flex/Balanced/ASAP, Baseten), and arbitrary `(lead, subagent)` resolution |
| [`src/generators/cost.ts`](src/generators/cost.ts) | Token & USD aggregation across cached, cache-write, non-cached input, and output tokens |
| [`src/prompts/issues-playbook.ts`](src/prompts/issues-playbook.ts) | Domain-agnostic Single, Swarm Lead, and Subagent system prompts |
| [`src/harness/run-issues-agent.ts`](src/harness/run-issues-agent.ts) | Unified Single & Swarm harness runner with KV-cache-preserving wrap-up and provider content-filter recovery |
| [`src/store/telemetry-db.ts`](src/store/telemetry-db.ts) | Read-only SQLite telemetry mirror (`sql_query`, `read_trace_batch`, `get_trace`, `get_span`, `search_spans`, `get_behavior_traces`) |
| [`src/store/issues-store.ts`](src/store/issues-store.ts) | Citation-validated persisted issue store (`batch_create_issues`, `update_issue`, `list_issues`) |
| [`src/tools/judgment-tools.ts`](src/tools/judgment-tools.ts) | Read/write Luna tool providers with automatic `<board_delta>` tail injection |
| [`src/cli/run-liveclaw.ts`](src/cli/run-liveclaw.ts) | CLI runner for single & swarm arms over SQLite corpora |
| [`src/__tests__/`](src/__tests__/) | Unit tests covering swarm lifecycle, Blackboard provenance, `SailGenerator` retries/timeouts, telemetry store, and prompt parity (`17` tests) |

## Note on `@luna/*` Dependencies

This package runs inside Judgment's **Luna** pnpm workspace (`@luna/core`, `@luna/harness-local`, `@luna/harness-filesystem`, `@luna/generator-openai`, `@luna/generator-anthropic`, etc., referenced as `workspace:*` in [`package.json`](package.json)). To typecheck and run tests inside a Luna workspace:

```bash
pnpm exec tsc --noEmit
pnpm exec vitest run
```

See [`.env.example`](.env.example) for required provider environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `SAIL_API_KEY`).

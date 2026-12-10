/**
 * @fileoverview Message envelopes and defaults for the 2-role Luna Issues Swarm
 * (Lead Orchestrator/Verifier <-> Parallel Investigation Subagents).
 */

export const LEAD_NAME = "lead";
export const DEFAULT_MAX_CONCURRENT_SUBAGENTS = 24;
export const MAX_MESSAGE_LENGTH = 24_000;
export const MAX_SUBAGENT_REPORT_CHARS = 2_400;

const REPORT_TAG = /<(\/?)(subagent_report)/gi;

export function wrapSubagentReport(name: string, body: string): string {
  const escaped = body.replaceAll(REPORT_TAG, "&lt;$1$2");
  return `<subagent_report from="${name}">\n${escaped}\n</subagent_report>`;
}

import type { QueryResult } from "./api";

/** A percentage is only valid for an explicitly normalized numeric confidence. */
export function confidencePercent(value: unknown): string | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1
    ? `${(value * 100).toFixed(1).replace(/\.0$/, "")}%` : null;
}
export function answerConfidenceLabel(result: QueryResult): string {
  const tier = result.confidence ?? "Unavailable";
  const score = confidencePercent(result.answer_confidence_score);
  return score === null ? tier : `${score} · ${tier}`;
}
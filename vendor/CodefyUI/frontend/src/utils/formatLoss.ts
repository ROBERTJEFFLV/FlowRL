/**
 * The Final loss cell: four decimals, and scientific notation below 1e-3,
 * where four decimals read a still-falling loss as `0.0000` (#841).
 */
export function formatLoss(value: number): string {
  return value !== 0 && Math.abs(value) < 1e-3 ? value.toExponential(2) : value.toFixed(4);
}

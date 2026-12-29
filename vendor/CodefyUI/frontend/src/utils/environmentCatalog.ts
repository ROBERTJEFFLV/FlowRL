// The event and the result summary carry the same small, read-only projection.
// Never treat a report as an instruction to fetch a path or load the full file.
export function environmentCatalog(value: unknown) {
  if (!value || typeof value !== 'object' || !('schema' in value) || value.schema !== 1
    || !('variables' in value) || !Array.isArray(value.variables)) return null;
  const label = (s: unknown) => typeof s === 'string' && s.trim() ? s : '未知';
  const number = (x: unknown) => typeof x === 'number' && Number.isFinite(x) ? x : null;
  const variables = value.variables.flatMap((item) => {
    if (!item || typeof item.name !== 'string' || !item.name) return [];
    const available = item.available === true;
    return [{
      name: item.name as string,
      available,
      reward: available && item.reward_allowed === true,
      source: label(item.source), unit: label(item.unit), frame: label(item.frame),
      dtype: label(item.dtype),
      shape: Array.isArray(item.shape) && item.shape.every(Number.isSafeInteger)
        ? '[' + item.shape.join(', ') + ']' : '未知',
      finite: number(item.finite_count), invalid: number(item.nonfinite_count),
      missing: number(item.missing_count),
      min: number(item.min), max: number(item.max), mean: number(item.mean),
      preview: (Array.isArray(item.preview) ? item.preview : []).slice(0, 8)
        .map((x: unknown, i: number) => item.preview_valid?.[i] === false
          ? '缺失' : typeof x === 'boolean' || number(x) !== null ? String(x) : '非有限'),
    }];
  });
  return {
    variables,
    total: 'partial' in value && value.partial && 'variable_count' in value
      ? number(value.variable_count) ?? variables.length : variables.length,
  };
}

export type EnvironmentCatalog = NonNullable<ReturnType<typeof environmentCatalog>>;

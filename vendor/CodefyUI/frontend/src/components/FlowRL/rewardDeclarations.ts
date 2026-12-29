// Public projection of flowrl.reward_terms. Reject the entire declaration on
// failure: dropping just one term would let a later edit silently remove it.
const keys = new Set(['name', 'source', 'weight', 'op', 'index', 'offset', 'scale', 'subtract']);
const operations = new Set(['identity', 'tanh', 'abs', 'square', 'relu']);
const staticSources = new Set([
  'observation', 'next_observation', 'action', 'env_reward', 'target', 'tracking',
  'done', 'terminated', 'truncated',
]);
const prefixes = new Set(['state', 'next', 'info', 'next_info', 'provider']);
const privateName = /password|passwd|secret|token|credential|auth|api[_-]?key|private|session|cookie|(?:^|[._-])(?:env|environ|system|key|path|file|config|url|home|user)(?:$|[._-])|密码|密钥|(?:^|[^\w])(?:sk-|ghp_|github_pat_)[a-z0-9_-]{8,}/iu;

function identifier(value: unknown): value is string {
  return typeof value === 'string' && value.length <= 64 && !privateName.test(value) &&
    /^[\p{L}\p{N}][\p{L}\p{N}_-]*(?:\.[\p{L}\p{N}][\p{L}\p{N}_-]*)*$/u.test(value);
}

function source(value: unknown) {
  if (typeof value !== 'string' || value.length > 192) return false;
  if (staticSources.has(value)) return true;
  const [prefix, ...parts] = value.split('/');
  return prefixes.has(prefix) && parts.length > 0 && parts.length <= 8 && parts.every(identifier);
}

function finite(value: unknown) {
  return typeof value === 'number' && Number.isFinite(value) &&
    (!Number.isInteger(value) || Number.isSafeInteger(value));
}

export function publicRewardTerms(value: unknown): Record<string, unknown>[] | undefined {
  if (value === undefined) return []; // Older node with no extra terms.
  let terms = value;
  if (typeof value === 'string') {
    if (value.length > 65536) return;
    try {
      terms = JSON.parse(value);
      if (!Array.isArray(terms) || terms.length > 32) return;
      // JSON.parse keeps only the last duplicate key. Count the original keys
      // in this flat schema and check the integer spelling of index as well.
      let count = 0;
      for (const match of value.matchAll(/("(?:[^"\\]|\\.)*")\s*(:?)/gu)) {
        if (!match[2]) continue;
        ++count;
        if (JSON.parse(match[1]) === 'index' &&
            !/^\s*(?:null|-?\d+)\s*[,}]/u.test(value.slice(match.index! + match[0].length))) return;
      }
      if (count !== terms.reduce((n, term) => n + Object.keys(term).length, 0)) return;
    } catch { return; }
  }
  if (!Array.isArray(terms) || terms.length > 32) return;
  const seen = new Set(['base', 'terminated', 'formula']);
  const result = [];
  for (const term of terms) {
    if (!term || typeof term !== 'object' || Object.keys(term).some(k => !keys.has(k)) ||
        !identifier(term.name) || seen.has(term.name) || !source(term.source) || !finite(term.weight) ||
        ('op' in term && !operations.has(term.op)) ||
        (term.index !== undefined && term.index !== null &&
          (!Number.isInteger(term.index) || term.index < 0 || term.index >= 2 ** 31)) ||
        ('offset' in term && !finite(term.offset)) ||
        ('scale' in term && (!finite(term.scale) || term.scale <= 0)) ||
        ('subtract' in term && !source(term.subtract) && !finite(term.subtract))) return;
    seen.add(term.name);
    result.push({ ...term });
  }
  return result;
}

import { useEffect, useState } from 'react';
import { useI18n } from './index';
import { nodeAliases } from './nodeNames';

type Labels = typeof import('./parameterLabels');
let loaded: Labels | undefined;

/** Load only when inspecting a known node in Simplified Chinese. Unknown
 * plugin fields and custom preset labels are never inferred from key names. */
export function useParameterLabels(nodeName: string) {
  const locale = useI18n(s => s.locale);
  const enabled = locale === 'zh-CN' && nodeAliases(nodeName).length > 0;
  const [labels, setLabels] = useState(loaded);
  useEffect(() => {
    if (!enabled || labels) return;
    let active = true;
    import('./parameterLabels').then(module => {
      loaded = module;
      if (active) setLabels(module);
    }).catch(() => { /* Keep the original labels and translated backend descriptions. */ });
    return () => { active = false; };
  }, [enabled, labels]);
  return enabled ? labels : undefined;
}

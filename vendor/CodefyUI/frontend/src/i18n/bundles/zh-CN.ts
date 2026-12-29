import messages from '../locales/zh-CN';
import nodes from '../nodeLocales/zh-CN';
import examples from '../exampleLocales/zh-CN';
import presets from '../presetLocales/zh-CN';
import type { LocaleBundle } from './types';

/**
 * Every zh-CN table in one module, so a Simplified Chinese session fetches one chunk.
 * Loaded through `loadLocale` (../index.ts), never imported statically by
 * app code: the English-only session does not pay for it.
 */
const bundle: LocaleBundle = { messages, nodes, examples, presets };
export default bundle;

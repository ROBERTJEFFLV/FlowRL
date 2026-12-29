import { expect, it } from 'vitest';
import { lt } from './learnStore';

it('uses the supplied locale without changing the original curriculum entry', () => {
  const text = Object.freeze({ en: 'Policy', 'zh-TW': '策略網路', 'zh-CN': '策略网络' });
  expect(lt(text, 'zh-CN')).toBe('策略网络');
  expect(lt(text, 'en')).toBe('Policy');
  expect(lt(text, 'zh-TW')).toBe('策略網路');
});

it('falls back to existing Chinese and then English on legacy or incomplete paths', () => {
  expect(lt({ en: 'Network', 'zh-TW': '網路' }, 'zh-CN')).toBe('網路');
  expect(lt({ en: 'Network', 'zh-TW': '' }, 'zh-CN')).toBe('Network');
  expect(lt(undefined, 'zh-CN')).toBe('');
});

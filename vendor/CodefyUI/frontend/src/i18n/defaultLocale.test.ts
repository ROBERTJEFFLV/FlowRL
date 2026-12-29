import { afterEach, beforeEach, expect, it, vi } from 'vitest';

beforeEach(() => {
  vi.resetModules();
  localStorage.clear();
});
afterEach(() => {
  vi.restoreAllMocks();
  localStorage.clear();
  vi.resetModules();
});

it('migrates implicit Chinese once and keeps a later Traditional Chinese choice on reload', async () => {
  const initial = await import('./index');
  expect(initial.useI18n.getState().locale).toBe('zh-CN');
  expect(document.title).toContain('强化学习');
  expect(localStorage.getItem('flowrl-locale-v2')).toBe('default');
  initial.useI18n.getState().setLocale('zh-TW');
  expect(localStorage.getItem('flowrl-locale-v2')).toBe('explicit');
  vi.resetModules();
  const {useI18n} = await import('./index');
  expect(useI18n.getState().locale).toBe('zh-TW');
  expect(document.title).toContain('強化學習');
  useI18n.getState().setLocale('en');
  expect(document.title).toContain('Reinforcement Learning');
  expect(document.documentElement.lang).toBe('en');
});

it.each(['en','zh-TW','zh-CN'])('preserves an existing explicit %s selection', async locale => {
  localStorage.setItem('codefyui-locale',locale);
  const {useI18n} = await import('./index');
  expect(useI18n.getState().locale).toBe(locale);
  expect(localStorage.getItem('flowrl-locale-v2')).toBe('explicit');
});

it('does not interpret inherited names as supported locales', async () => {
  localStorage.setItem('codefyui-locale', 'constructor');
  const {useI18n} = await import('./index');
  expect(useI18n.getState().locale).toBe('zh-CN');
  expect(useI18n.getState().tn('MyPlugin', 'description', 'my label')).toBe('my label');
});

it('can start when local storage is unavailable', async () => {
  vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => { throw new Error('blocked'); });
  const {useI18n} = await import('./index');
  expect(useI18n.getState().locale).toBe('zh-CN');
});

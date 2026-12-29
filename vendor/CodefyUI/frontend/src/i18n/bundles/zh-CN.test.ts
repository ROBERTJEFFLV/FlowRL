import { expect, it } from 'vitest';
import cn from './zh-CN';
import tw from './zh-TW';
import en from '../locales/en';
import { displayWidth } from '../../utils/localizeExamples';

const slots = (s: string) => (s.match(/\{[a-zA-Z0-9_]+\}/g) ?? []).sort();
const spans = (s: string) => s.match(/\$[^$]+\$|`[^`]+`/g) ?? [];

function compare(reference: unknown, actual: unknown, key: string): void {
  if (typeof reference === 'string') {
    expect(typeof actual, key).toBe('string');
    const value = actual as string;
    expect(value.trim(), key).not.toBe('');
    expect(slots(value), key).toEqual(slots(reference));
    expect(spans(value), key).toEqual(spans(reference));
    return;
  }
  const a = reference as Record<string, unknown>, b = actual as Record<string, unknown>;
  expect(Object.keys(b).sort(), key).toEqual(Object.keys(a).sort());
  for (const field of Object.keys(a)) compare(a[field], b[field], key + '.' + field);
}

it('keeps every locale key, parameter, port, example path, preset, code span and formula', () => {
  compare(tw, cn, 'bundle');
  expect(Object.keys(cn.messages).sort()).toEqual(Object.keys(en).sort());
  for (const [key, original] of Object.entries(en)) {
    const translated = cn.messages[key as keyof typeof en];
    expect(slots(translated), key).toEqual(slots(original));
    expect(translated, key).toBe(translated.trim());
  }
});

it('keeps example cards compact, and distinguishes rows, columns and bypass from skipped nodes', () => {
  for (const [key, example] of Object.entries(cn.examples!)) {
    expect(displayWidth(example.description!), key).toBeLessThanOrEqual(40);
  }
  expect(cn.nodes!.Normalize.params!.axis).toContain('0 = 逐列，1 = 逐行');
  expect(cn.messages['status.bypassed']).toBe('已旁路');
  expect(cn.messages['status.skipped']).toBe('已跳过');
  expect(cn.messages['toolbar.save']).toBe('保存');
  expect(cn.messages['projects.menu.create']).toContain('新建项目');
});

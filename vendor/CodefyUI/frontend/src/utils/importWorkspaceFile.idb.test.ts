import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { IDBFactory, IDBKeyRange } from 'fake-indexeddb';
import type { Node } from '@xyflow/react';
import type { NodeData } from '../types';
import type { ParsedWorkspace } from './workspaceFile';

/**
 * The importer against the IndexedDB tier of tab autosave.
 *
 * Like `store/tabStore.idb.test.ts`, everything is imported through a reset
 * module registry, because `tabStore` starts hydrating the moment it is
 * imported -- and that start is what this file is about.
 */

const SCOPE = 'codefyui-tabs';

const WORKSPACE: ParsedWorkspace = {
  version: 1,
  appVersion: null,
  exportedAt: null,
  active: 0,
  preferences: {},
  tabs: [
    {
      title: 'Imported',
      graph: {
        nodes: [{ id: 'n1', type: 'Add', position: { x: 0, y: 0 }, data: { params: {} } }],
        edges: [],
      },
      run: {},
    },
  ],
};

function flowNode(id: string): Node<NodeData> {
  return { id, type: 'baseNode', position: { x: 0, y: 0 }, data: { label: id, type: 'Add', params: {} } };
}

beforeEach(() => {
  localStorage.clear();
  vi.stubGlobal('indexedDB', new IDBFactory());
  vi.stubGlobal('IDBKeyRange', IDBKeyRange);
});

afterEach(() => {
  vi.doUnmock('../store/tabPersistence');
  vi.doUnmock('../i18n/bundles/preloaded.vitest');
  vi.resetModules();
  vi.unstubAllGlobals();
  localStorage.clear();
});

describe('importWorkspaceFile and tab hydration', () => {
  it('keeps the selected language when restoring tabs and importing a workspace', async () => {
    vi.resetModules();
    const seed = await import('../store/tabPersistence');
    const { useI18n } = await import('../i18n');
    useI18n.getState().setLocale('zh-CN');
    await seed.writeSnapshot(
      SCOPE,
      [{ id: 'p1', name: '實驗 A', nodes: [flowNode('keep')], edges: [] }],
      'p1',
    );

    vi.resetModules();
    // Exercise a lazy import, including the result message, even under Vitest.
    vi.doMock('../i18n/bundles/preloaded.vitest', () => ({ default: {} }));
    const { whenTabsHydrated } = await import('../store/tabStore');
    const { useI18n: restored, isLocaleLoaded } = await import('../i18n');
    const { useToastStore } = await import('../store/toastStore');
    const { collectWorkspaceFile } = await import('./exportWorkspace');
    const { parseWorkspaceFile } = await import('./workspaceFile');
    const { importWorkspaceFile } = await import('./importWorkspaceFile');
    expect(await whenTabsHydrated()).toBe('loaded');
    expect(restored.getState().locale).toBe('zh-CN');
    const file = collectWorkspaceFile().file;
    expect(file?.tabs[0].title).toBe('實驗 A');
    expect(file?.preferences?.locale).toBe('zh-CN');
    const parsed = parseWorkspaceFile(JSON.parse(JSON.stringify(file)));
    if (!parsed.ok) throw new Error(parsed.reason);

    restored.getState().setLocale('en');
    expect(isLocaleLoaded('zh-CN')).toBe(false);
    expect((await importWorkspaceFile(parsed.workspace)).imported).toBe(1);
    expect(isLocaleLoaded('zh-CN')).toBe(true);
    expect(restored.getState().locale).toBe('zh-CN');
    expect(document.documentElement.lang).toBe('zh-CN');
    expect(localStorage.getItem('codefyui-locale')).toBe('zh-CN');
    expect(useToastStore.getState().toasts).toContainEqual(
      expect.objectContaining({ type: 'success', message: '已导入 1 个标签页。' }),
    );
    expect(collectWorkspaceFile().file?.tabs.map(t => t.title)).toEqual(['實驗 A', '實驗 A']);
  });

  it('waits for hydration, so the restored tabs cannot overwrite the imported ones', async () => {
    // A previous session left one tab, holding a graph, in IndexedDB.
    vi.resetModules();
    const seed = await import('../store/tabPersistence');
    await seed.writeSnapshot(
      SCOPE,
      [{ id: 'p1', name: 'Persisted', nodes: [flowNode('keep')], edges: [] }],
      'p1',
    );

    // This session: the read of that tab is held open until the test lets it through.
    vi.resetModules();
    let release: () => void = () => {};
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    vi.doMock('../store/tabPersistence', async (importOriginal) => {
      const actual = await importOriginal<typeof import('../store/tabPersistence')>();
      return {
        ...actual,
        readSnapshot: async (scope: string) => {
          await gate;
          return actual.readSnapshot(scope);
        },
      };
    });
    const { useTabStore } = await import('../store/tabStore');
    const { importWorkspaceFile } = await import('./importWorkspaceFile');
    const names = () => useTabStore.getState().tabs.map((t) => t.name);

    const pending = importWorkspaceFile(WORKSPACE);
    // One macrotask later, an importer that did not wait has run to the end.
    await new Promise<void>((resolve) => {
      setTimeout(resolve, 0);
    });
    // Cleared preferences boot with the Simplified Chinese placeholder.
    expect(names()).toEqual(['标签页 1']);

    release();
    const result = await pending;
    expect(result.imported).toBe(1);
    // Hydration first, the import beside it -- and 'Persisted' holds a graph,
    // so it is not mistaken for a lone empty tab and closed.
    expect(names()).toEqual(['Persisted', 'Imported']);
  });
});

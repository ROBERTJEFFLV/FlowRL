import { create } from 'zustand';
import en from './locales/en';
import type { TranslationKey } from './locales/en';
import type { LocaleBundle } from './bundles/types';
import preloaded from './bundles/preloaded';

export type Locale = 'en' | 'zh-CN' | 'zh-TW';

/**
 * Only English is in the entry chunk: it is the fallback for every lookup.
 * Each other locale is one chunk of its own (`bundles/<code>.ts`), fetched by
 * `loadLocale` -- before the first render for the locale the page starts in
 * (main.tsx), and on demand when the user switches. That keeps ~330 kB of
 * Chinese tables off an English session's first load.
 */
const loaders: Record<Exclude<Locale, 'en'>, () => Promise<{ default: LocaleBundle }>> = {
  'zh-CN': () => import('./bundles/zh-CN'),
  'zh-TW': () => import('./bundles/zh-TW'),
};

const bundles: Partial<Record<Locale, LocaleBundle>> = { ...preloaded };

const pending: Partial<Record<Locale, Promise<void>>> = {};

function isLocale(value: string): value is Locale {
  return value === 'en' || Object.prototype.hasOwnProperty.call(loaders, value);
}

/**
 * Make *locale*'s tables available. Resolves at once for English or a locale
 * already loaded; a failed fetch is forgotten so the next call asks again,
 * and the UI keeps reading English (every lookup falls back to it).
 */
export function loadLocale(locale: Locale): Promise<void> {
  if (locale === 'en' || bundles[locale]) return Promise.resolve();
  const loader = loaders[locale as Exclude<Locale, 'en'>];
  if (!loader) return Promise.resolve();
  pending[locale] ??= loader().then(
    (mod) => {
      bundles[locale] = mod.default;
      // Re-render subscribers that read the store while this locale was
      // active but its tables were not there yet (a direct setState).
      useI18n.setState({ loaded: { ...useI18n.getState().loaded, [locale]: true } });
    },
    (error) => {
      delete pending[locale];
      throw error;
    },
  );
  return pending[locale]!;
}

/** Whether *locale*'s tables are in memory. */
export function isLocaleLoaded(locale: Locale): boolean {
  return locale === 'en' || bundles[locale] !== undefined;
}

// All supported locales — add new ones here
export const SUPPORTED_LOCALES: { code: Locale; label: string; nativeName: string }[] = [
  { code: 'zh-CN', label: '简', nativeName: '简体中文' },
  { code: 'en', label: 'EN', nativeName: 'English' },
  { code: 'zh-TW', label: '中', nativeName: '繁體中文' },
];

const STORAGE_KEY = 'codefyui-locale';

const MIGRATION = 'flowrl-locale-v2';
const titles: Record<Locale, string> = {
  'zh-CN': 'FlowRL · 强化学习计算图编辑器',
  'zh-TW': 'FlowRL · 強化學習計算圖編輯器',
  en: 'FlowRL · Reinforcement Learning Graph Editor',
};

function getInitialLocale(): Locale {
  // In the old store only setLocale wrote STORAGE_KEY. The browser-derived
  // implicit default (including zh-TW) left it absent. Keep all real choices.
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    const explicit = saved && isLocale(saved) ? saved : undefined;
    if (!localStorage.getItem(MIGRATION)) {
      try {
        if (!explicit) localStorage.setItem(STORAGE_KEY, 'zh-CN');
        localStorage.setItem(MIGRATION, explicit ? 'explicit' : 'default');
      } catch { /* A read-only browser can still display the chosen locale. */ }
    }
    return explicit ?? 'zh-CN';
  } catch { return 'zh-CN'; }
}

interface I18nState {
  locale: Locale;
  /** Locales whose tables have arrived since load; changes re-render readers. */
  loaded: Partial<Record<Locale, true>>;
  setLocale: (locale: Locale) => void;
  t: (key: TranslationKey, vars?: Record<string, string | number>) => string;
  /** Translate node field. Falls back to `fallback` (the English backend text) if no translation exists. */
  tn: (
    nodeName: string,
    field:
      | 'description'
      | 'details'
      | `param.${string}`
      | `input.${string}`
      | `output.${string}`,
    fallback: string,
  ) => string;
  /**
   * Translate an example's description, keyed by the `path` from
   * `/api/examples/list`. Falls back to `fallback` (the English text the
   * backend read out of `graph.json`), so an example added since this build
   * -- or one a third-party plugin ships -- still reads, in English.
   */
  te: (examplePath: string, fallback: string) => string;
  /**
   * Translate a preset's description, keyed by its `preset_name`. Falls back
   * to `fallback` (the backend's English text), so a preset a user saved or a
   * plugin ships still reads.
   */
  tp: (presetName: string, fallback: string) => string;
}

export const useI18n = create<I18nState>((set, get) => ({
  locale: getInitialLocale(),
  loaded: {},

  setLocale: (locale: Locale) => {
    localStorage.setItem(STORAGE_KEY, locale);
    try { localStorage.setItem(MIGRATION, 'explicit'); } catch { /* Preference was saved. */ }
    // Switch once the tables are here, so the UI goes straight from one
    // language to the other instead of through English. Already loaded (the
    // usual case after the first switch, and always under test): at once.
    if (isLocaleLoaded(locale)) {
      set({ locale });
      return;
    }
    loadLocale(locale).then(
      () => {
        // The user may have picked another language while this one loaded.
        if (localStorage.getItem(STORAGE_KEY) === locale) set({ locale });
      },
      (error) => {
        console.warn(`[CodefyUI] Could not load the ${locale} translations`, error);
      },
    );
  },

  t: (key: TranslationKey, vars?: Record<string, string | number>) => {
    const { locale } = get();
    let text = bundles[locale]?.messages[key] ?? en[key] ?? key;
    if (vars) {
      // One pass over every `{name}` in the message, so a placeholder the
      // sentence uses twice is filled both times, and a value that itself
      // contains `{other}` is never read as a placeholder. A FUNCTION
      // replacement, so the value goes in verbatim: passed as a string it is
      // a replacement PATTERN, where `$&`, `` $` ``, `$'` and `$$` are
      // substitutions -- and values are arbitrary data now that a graph's
      // parameters reach `git.gdiff.param`.
      text = text.replace(/\{(\w+)\}/g, (match, name: string) =>
        Object.prototype.hasOwnProperty.call(vars, name) ? String(vars[name]) : match,
      );
    }
    return text;
  },

  tn: (nodeName: string, field: string, fallback: string) => {
    const { locale } = get();
    if (locale === 'en') return fallback;

    const nodeT = bundles[locale]?.nodes?.[nodeName];
    if (!nodeT) return fallback;

    if (field === 'description' || field === 'details') {
      return nodeT[field] ?? fallback;
    }

    // field = "param.xxx", "input.xxx" or "output.xxx"
    const dot = field.indexOf('.');
    const name = field.slice(dot + 1);
    const section = { param: nodeT.params, input: nodeT.inputs, output: nodeT.outputs }[
      field.slice(0, dot) as 'param' | 'input' | 'output'
    ];
    return section?.[name] ?? fallback;
  },

  te: (examplePath: string, fallback: string) => {
    const { locale } = get();
    if (locale === 'en') return fallback;
    return bundles[locale]?.examples?.[examplePath]?.description ?? fallback;
  },

  tp: (presetName: string, fallback: string) => {
    const { locale } = get();
    if (locale === 'en') return fallback;
    return bundles[locale]?.presets?.[presetName]?.description ?? fallback;
  },
}));

// The page's language is the UI's (#504). A screen reader picks its voice from
// `<html lang>`, so a page that always said "en" had the Chinese UI read out
// with English pronunciation (WCAG 3.1.1); Chrome also picks its CJK fallback
// font from it. Set here rather than where a locale is chosen, so the first
// load, the language menu, a workspace import and a direct `setState` are all
// covered. The locale code is used as is: `zh-TW` is valid BCP 47 and the
// language-plus-region form screen readers pick a voice by.
function setPageLocale(locale: Locale) {
  document.documentElement.lang = locale;
  document.title = titles[locale] ?? titles.en;
}
setPageLocale(useI18n.getState().locale);
useI18n.subscribe((state, prev) => {
  if (state.locale !== prev.locale) {
    setPageLocale(state.locale);
    // A locale written straight to the store (a workspace import) rather
    // than through setLocale: fetch its tables; English shows until then.
    if (!isLocaleLoaded(state.locale)) {
      loadLocale(state.locale).catch((error) => {
        if (useI18n.getState().locale === state.locale) useI18n.setState({ locale: 'en' });
        console.warn(`[CodefyUI] Could not load the ${state.locale} translations`, error);
      });
    }
  }
});

export type { TranslationKey };

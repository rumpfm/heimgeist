// Open pages as tabs: a project's overview or a run (which remembers its step), kept between sessions.

import { useCallback, useEffect, useState } from 'react'

/** An open page: a project's overview (u), a run (p), which remembers its step, a file of a run (f, id
 *  `<run>/<path>`) in the inspector, the chat window (c, id `chat`), the training monitor (m, id `monitor`;
 *  `step` is the run it shows), a project's tests (t, id the project; `step` is the test set shown) or a plug-in's
 *  window (x, id the plug-in, e.g. `runpod`). */
export interface Tab { kind: 'u' | 'p' | 'f' | 'c' | 'm' | 'x'; id: string; step?: string }

const TABS_KEY = 'heimgeist.tabs'

export const readRoute = () => window.location.hash.replace(/^#\/?/, '').split('/').filter(Boolean)
const routeTab = (parts: string[]): Tab | null =>
  parts[0] === 'chat' ? { kind: 'c', id: 'chat' } : parts[0] === 'monitor' ? { kind: 'm', id: 'monitor', step: parts[1] }
  : parts[0] === 'plugins' && parts[1] ? { kind: 'x', id: parts[1] }
  : parts[0] === 'u' && parts[1] ? { kind: 'u', id: parts[1] }
    : parts[0] === 'p' && parts[1] ? { kind: 'p', id: parts[1], step: parts[2] }
      : parts[0] === 'f' && parts.length > 2 ? { kind: 'f', id: parts.slice(1).map(decodeURIComponent).join('/') } : null
/** Not a file: a step's results, shown as a page among the files it produced (artifacts/<step>/summary). */
export const summaryPath = (step: string) => `artifacts/${step}/summary`
export const summaryStep = (path: string) => /^artifacts\/([^/]+)\/summary$/.exec(path)?.[1] ?? null
/** Not a file either: a checkpoint's info page, among its files (versions/<id>/info). */
export const infoPath = (version: string) => `versions/${version}/info`
export const infoVersion = (path: string) => /^versions\/([^/]+)\/info$/.exec(path)?.[1] ?? null
export const INFO_TITLE = 'Training run info'
const SUMMARY_TITLE: Record<string, string> = { data: 'Dataset summary', tokenizer: 'Tokenizer summary', architecture: 'Model summary' }
export const summaryTitle = (step: string) => SUMMARY_TITLE[step] ?? `${step[0].toUpperCase()}${step.slice(1)} summary`

export const fileHref = (run: string, path: string) => `#/f/${[run, ...path.split('/')].map(encodeURIComponent).join('/')}`
export const tabHref = (t: Tab) => (t.kind === 'x' ? `#/plugins/${t.id}` : t.kind === 'c' ? '#/chat' : t.kind === 'm' ? `#/monitor${t.step ? `/${t.step}` : ''}` : t.kind === 'u' ? `#/u/${t.id}` : t.kind === 'f'
  ? fileHref(t.id.slice(0, t.id.indexOf('/')), t.id.slice(t.id.indexOf('/') + 1)) : `#/p/${t.id}/${t.step ?? 'data'}`)
/** The run and path of a file tab's id. */
export const splitFileId = (id: string) => ({ run: id.slice(0, id.indexOf('/')), path: id.slice(id.indexOf('/') + 1) })
export const same = (a: Tab, b: Tab) => a.kind === b.kind && a.id === b.id

function withRoute(tabs: Tab[], t: Tab | null): Tab[] {
  if (!t) return tabs
  const i = tabs.findIndex((x) => same(x, t))
  if (i < 0) return [...tabs, t]
  if (tabs[i].step === t.step) return tabs
  return tabs.map((x, j) => (j === i ? t : x))
}

export function load<T>(key: string, fallback: T): T {
  try {
    const v = localStorage.getItem(key)
    return v ? (JSON.parse(v) as T) : fallback
  } catch {
    return fallback
  }
}

/** The open tabs: every page the route opens gets one; they are kept between sessions. */
export function useTabs() {
  const [tabs, setTabs] = useState<Tab[]>(() => withRoute(load<Tab[]>(TABS_KEY, []), routeTab(readRoute())))
  useEffect(() => {
    const on = () => setTabs((ts) => withRoute(ts, routeTab(readRoute())))
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  useEffect(() => { localStorage.setItem(TABS_KEY, JSON.stringify(tabs)) }, [tabs])

  const close = useCallback((t: Tab) => {
    setTabs((ts) => {
      const i = ts.findIndex((x) => same(x, t))
      const rest = ts.filter((x) => !same(x, t))
      const active = routeTab(readRoute())
      if (active && same(active, t)) {
        const next = rest[Math.min(i, rest.length - 1)]
        window.location.hash = next ? tabHref(next).slice(1) : '/'
      }
      return rest
    })
  }, [])
  /** Drop tabs of projects and runs that no longer exist. */
  const keep = useCallback((umbrellas: Set<string>, runs: Set<string>) => {
    setTabs((ts) => {
      const left = ts.filter((t) => t.kind === 'c' || t.kind === 'm' || t.kind === 'x' || (t.kind === 'u' ? umbrellas : runs).has(t.kind === 'f' ? splitFileId(t.id).run : t.id))
      return left.length === ts.length ? ts : left
    })
  }, [])
  return { tabs, close, keep }
}


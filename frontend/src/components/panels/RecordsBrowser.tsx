import { useEffect, useState } from 'react'
import { api } from '../../api'
import { fmtInt } from '../../charts/util'

interface Split { id: string; label: string; count: number }
interface Column { key: string; label: string; numeric: boolean }
type Row = Record<string, string | number | null>
interface Page { total: number; more?: boolean; columns: Column[]; rows: Row[]; index_label?: string }

const PAGE = 10
const CLIP_CHARS = 280 // longer texts, or more than CLIP_LINES lines, are clipped until opened
const CLIP_LINES = 4

const isLong = (v: unknown) => typeof v === 'string' && (v.length > CLIP_CHARS || v.split('\n').length > CLIP_LINES)

/** A text cell: clipped to a few lines, opened in a box of limited height that scrolls. */
function TextCell({ value }: { value: string | number | null | undefined }) {
  const [open, setOpen] = useState(false)
  if (!isLong(value)) return <>{show(value)}</>
  return (
    <>
      <div className={open ? 'cell-open' : 'cell-clip'} tabIndex={open ? 0 : undefined}>{show(value)}</div>
      <button type="button" className="link small" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? 'Show less' : `Show all · ${fmtInt((value as string).split(/\s+/).filter(Boolean).length)} words`}
      </button>
    </>
  )
}

function show(v: string | number | null | undefined): string {
  if (v == null) return '–'
  if (typeof v === 'number') return v.toLocaleString('en-US', { maximumFractionDigits: Math.abs(v) >= 100 ? 2 : 4 })
  return v
}

/** Pages through the prepared records of one split, with an optional search. Columns come from the backend. */
export function RecordsBrowser({ projectId, stepId, title, data }: {
  projectId: string; stepId: string; title: string; data: Record<string, unknown>
}) {
  const splits = (data.splits as Split[] | undefined) ?? []
  const queryName = (data.query as string | undefined) ?? 'records'
  const splitParam = (data.split_param as string | undefined) ?? 'split'
  const placeholder = data.search as string | null
  const [split, setSplit] = useState(splits[0]?.id ?? '')
  const [q, setQ] = useState('')
  const [query, setQuery] = useState('')
  const [offset, setOffset] = useState(0)
  const [page, setPage] = useState<Page | null>(null)
  const [error, setError] = useState<string | null>(null)

  // Debounce typing into the search box.
  useEffect(() => {
    const t = window.setTimeout(() => { setQuery(q); setOffset(0) }, 250)
    return () => window.clearTimeout(t)
  }, [q])

  useEffect(() => {
    const ctrl = new AbortController()
    const params = { ...(split ? { [splitParam]: split } : {}), q: query, offset, limit: PAGE }
    api.query<Page>(projectId, stepId, queryName, params, ctrl.signal).then(
      (p) => { setPage(p); setError(null) },
      (e: Error) => e.name !== 'AbortError' && setError(e.message),
    )
    return () => ctrl.abort()
  }, [projectId, stepId, queryName, splitParam, split, query, offset])

  const total = page?.total ?? 0
  const more = page?.more ?? false // a search through a large split stopped early: there may be more matches
  const cols = page?.columns ?? []
  return (
    <section className="card panel">
      <header className="panel-header"><h3>{title}</h3></header>
      <div className="browser-controls">
        {splits.length > 0 && <div className="segmented" role="group" aria-label="Split">
          {splits.map((s) => (
            <button key={s.id} type="button" className={split === s.id ? 'on' : ''}
              onClick={() => { setSplit(s.id); setOffset(0) }}>
              {s.label} <span className="muted">{fmtInt(s.count)}</span>
            </button>
          ))}
        </div>}
        {placeholder && (
          <input type="search" placeholder={placeholder} value={q} onChange={(e) => setQ(e.target.value)}
            aria-label="Search the records" />
        )}
      </div>
      {error && <div className="banner banner-error">{error}</div>}
      <div className="table-scroll">
        <table className="data-table records">
          <thead>
            <tr>
              <th className="num">{page?.index_label ?? '#'}</th>
              {cols.map((c) => <th key={c.key} className={c.numeric ? 'num' : ''}>{c.label}</th>)}
            </tr>
          </thead>
          <tbody>
            {page?.rows.map((r) => (
              <tr key={`${split}-${query}-${String(r['#'])}`}>
                <td className="num muted">{show(r['#'])}</td>
                {cols.map((c) => (
                  <td key={c.key} className={c.numeric ? 'num' : 'pre'}>
                    {c.numeric ? show(r[c.key]) : <TextCell value={r[c.key]} />}</td>
                ))}
              </tr>
            ))}
            {page && page.rows.length === 0 && (
              <tr><td colSpan={cols.length + 1} className="muted">Nothing matches.</td></tr>
            )}
          </tbody>
        </table>
      </div>
      <div className="pager-row">
        <span className="muted">
          {total ? `${fmtInt(offset + 1)}–${fmtInt(Math.min(offset + PAGE, total))} of ${fmtInt(total)}${more ? '+' : ''}` : ''}
          {query && total ? ' matches' : ''}
        </span>
        <button type="button" className="small" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>← Previous</button>
        <button type="button" className="small" disabled={offset + PAGE >= total} onClick={() => setOffset(offset + PAGE)}>Next →</button>
      </div>
    </section>
  )
}

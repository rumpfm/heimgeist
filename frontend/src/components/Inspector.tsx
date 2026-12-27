// The inspector: what is really inside one file a run produced (backend core/inspector.py).

import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { api, type Inspection } from '../api'
import { fmtCompact, fmtPct, niceTicks, topRoundedBar, useElementWidth } from '../charts/util'
import { Breakable } from './Breakable'
import * as I from './icons'
import { JsonText } from './JsonText'

type Params = Record<string, string | number>

function bytes(n: number) {
  if (n >= 1 << 30) return `${(n / (1 << 30)).toFixed(2)} GB`
  if (n >= 1 << 20) return `${(n / (1 << 20)).toFixed(1)} MB`
  if (n >= 1 << 10) return `${(n / (1 << 10)).toFixed(1)} KB`
  return `${n} B`
}
const num = (n: number) => n.toLocaleString('en-US')

export function Inspector({ run, path, runName }: { run: string; path: string; runName: string }) {
  const [data, setData] = useState<Inspection | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [params, setParams] = useState<Params>({})
  const [help, setHelp] = useState(false)
  const [revealError, setRevealError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    api.inspect(run, path, params).then((d) => { if (!cancelled) { setData(d); setError(null) } },
      (e: Error) => { if (!cancelled) setError(e.message) })
    return () => { cancelled = true }
  }, [run, path, params])
  const set = useCallback((p: Params) => setParams((old) => ({ ...old, ...p })), [])

  if (error) return <div className="banner banner-error">{error}</div>
  if (!data) return <p className="muted">Reading {path}…</p>
  return (
    <div className="inspector">
      <header className="insp-head">
        <span className="eyebrow">{data.origin} · {runName}</span>
        <h1 className="mono">{data.name}</h1>
        <p className="insp-about">{data.about.what}
          {data.about.more && <button type="button" className={`help-button${help ? ' on' : ''}`} aria-expanded={help}
            title="What this file is" onClick={() => setHelp(!help)}>?</button>}</p>
        {help && <p className="inline-help small">{data.about.more}</p>}
        <dl className="insp-meta">
          <div><dt>Path</dt><dd className="mono selectable">{run}/{data.path}</dd></div>
          <div><dt>On disk</dt><dd className="insp-ondisk"><span className="mono selectable">{data.absolute}</span>
            <button type="button" className="icon-button" title="Show in Finder" aria-label="Show in Finder"
              onClick={() => { setRevealError(null); api.revealFile(run, path).catch((e: Error) => setRevealError(e.message)) }}>
              <I.RevealInFolder size={14} /></button>
            {revealError && <span className="error-text small">{revealError}</span>}</dd></div>
          <div><dt>Size</dt><dd>{bytes(data.size)} <span className="muted">({num(data.size)} bytes)</span></dd></div>
          <div><dt>Written</dt><dd>{data.modified.slice(0, 19).replace('T', ' ')} UTC</dd></div>
          <div><dt>Read as</dt><dd>{KIND[data.kind]}</dd></div>
          {data.kind === 'tokenizer' && <>
            <div><dt>Algorithm</dt><dd className="mono">{data.algorithm as string}</dd></div>
            <div><dt>Vocabulary</dt><dd>{num(data.vocab_size as number)} tokens</dd></div>
            <div><dt>Specials</dt><dd>{(data.specials as string[]).map((s) => <code key={s} className="insp-chip">{s}</code>)}</dd></div>
            <div><dt>Normalizer</dt><dd className="mono"><JsonText text={JSON.stringify(data.normalizer)} /></dd></div>
          </>}
        </dl>
        {data.note && <p className="muted small">{data.note}</p>}
      </header>
      {data.kind === 'tensors' && <Tensors d={data} set={set} />}
      {data.kind === 'tokenizer' && <TokenizerView d={data} set={set} />}
      {data.kind === 'json' && <section className="card"><JsonTree value={data.value} depth={0} /></section>}
      {data.kind === 'jsonl' && <Lines key={`${run}/${path}`} run={run} path={path} first={data} />}
      {data.kind === 'arrays' && <Arrays d={data} />}
      {data.kind === 'text' && <section className="card"><pre className="raw-text">{data.text as string}</pre>
        {Boolean(data.cut) && <p className="muted small">The first 64 KB are shown.</p>}</section>}
      {data.kind === 'binary' && <section className="card"><pre className="raw-text">
        {(data.hex as string[]).map((l, i) => `${(i * 16).toString(16).padStart(8, '0')}  ${l}`).join('\n')}</pre>
        <p className="muted small">The first 512 bytes, in hexadecimal.</p></section>}
    </div>
  )
}

const KIND: Record<Inspection['kind'], string> = {
  tensors: 'PyTorch tensors (torch.load, weights only)', tokenizer: 'Heimgeist tokenizer (JSON)', json: 'JSON',
  jsonl: 'JSON Lines: one JSON object per line', arrays: 'NumPy arrays', text: 'Text', binary: 'Binary',
}

// ==== tensors =======================================================================================

interface TensorRow { name: string; role: string; shape: number[]; dtype: string; numel: number; bytes: number }
interface Dim { name: string; labels: 'token' | 'head' | null; size: number }
interface TensorView {
  name: string; shape: number[]; dtype: string; role: string; what: string; dims: Dim[]
  stats: { mean: number; std: number; min: number; max: number; abs_mean: number }
  histogram: Hist
  scalar?: number
  layout?: 'matrix' | 'wrapped'
  at?: number[]
  window?: { row: number; col: number; rows: number; cols: number; rows_total: number; cols_total: number }
  values?: number[][]
  row_labels?: string[] | null; col_labels?: string[] | null
  found?: number | null
}

function Tensors({ d, set }: { d: Inspection; set: (p: Params) => void }) {
  const rows = d.tensors as TensorRow[]
  const values = d.values as { name: string; value: unknown }[]
  const view = d.tensor as TensorView | undefined
  return (
    <>
      <section className="card">
        <h3>{rows.length} tensors · {num(d.total as number)} numbers · {bytes(d.bytes as number)}</h3>
        <p className="muted small">Click a tensor to browse its values.</p>
        <div className="table-scroll insp-table">
          <table className="data-table stack">
            <thead><tr><th>Name</th><th>What it is</th><th>Shape</th><th>Type</th><th className="num">Numbers</th><th className="num">Size</th></tr></thead>
            <tbody>
              {rows.map((t) => (
                <tr key={t.name} className={view?.name === t.name ? 'highlight' : 'clickable'}
                  onClick={() => set({ tensor: t.name, row: 0, col: 0, at: '', find: '' })}>
                  <td className="mono"><Breakable text={t.name} /></td>
                  <td className="muted" data-label="What it is">{t.role}</td>
                  <td className="mono" data-label="Shape">[{t.shape.join(', ')}]</td>
                  <td className="mono" data-label="Type">{t.dtype}</td>
                  <td className="num" data-label="Numbers">{num(t.numel)}</td>
                  <td className="num" data-label="Size">{bytes(t.bytes)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {values.length > 0 && (
          <>
            <h4>Other values</h4>
            <JsonTree value={Object.fromEntries(values.map((v) => [v.name, v.value]))} depth={1} />
          </>
        )}
      </section>
      {view && <TensorValues v={view} set={set} />}
    </>
  )
}

function TensorValues({ v, set }: { v: TensorView; set: (p: Params) => void }) {
  const s = v.stats
  return (
    <section className="card tensor-view">
      <h3 className="mono">{v.name} <span className="muted">[{v.shape.join(', ')}] {v.dtype}</span></h3>
      {v.what && <p className="small">{v.what}</p>}
      <p className="dims small">
        {v.dims.map((d, i) => (
          <span key={i} className="dim-chip"><span className="muted">dim {i}</span> {d.name} <span className="muted">· {num(d.size)}</span></span>
        ))}
      </p>
      <dl className="insp-stats">
        {(['mean', 'std', 'min', 'max', 'abs_mean'] as const).map((k) => (
          <div key={k}><dt>{k === 'abs_mean' ? 'mean |x|' : k}</dt><dd className="mono">{s[k].toPrecision(4)}</dd></div>
        ))}
      </dl>
      <ValueHistogram h={v.histogram} name={v.name} />
      {v.scalar !== undefined && <p className="mono">{v.scalar}</p>}
      {v.values && v.window && <ValueBrowser v={v} set={set} />}
    </section>
  )
}

interface Hist { min: number; max: number; counts: number[]; counted?: number; of?: number }

/** Round tick positions inside [lo, hi], about `count` of them. */
function rangeTicks(lo: number, hi: number, count = 5): number[] {
  const span = hi - lo
  if (!(span > 0)) return [lo]
  const raw = span / count
  const mag = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag
  const out = []
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v)
  return out
}
const fmtValue = (v: number) => (v === 0 ? '0' : Math.abs(v) >= 1e4 || Math.abs(v) < 1e-3 ? v.toExponential(1) : `${+v.toPrecision(3)}`)

const HM = { top: 12, right: 12, bottom: 40, left: 58 }
const HH = 200

/** How the values of a tensor are spread: value on the x axis, how many numbers on the y axis. */
function ValueHistogram({ h, name }: { h: Hist; name: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const width = Math.min(useElementWidth(ref, 520), 640)
  const [hover, setHover] = useState<number | null>(null)
  const n = h.counts.length
  const pw = width - HM.left - HM.right
  const ph = HH - HM.top - HM.bottom
  const yTicks = niceTicks(Math.max(1, ...h.counts), 3)
  const yMax = yTicks[yTicks.length - 1]
  const binW = (h.max - h.min) / n
  const x = (v: number) => ((v - h.min) / (h.max - h.min)) * pw
  const y = (c: number) => ph - (c / yMax) * ph
  const bw = pw / n
  const total = h.counts.reduce((a, b) => a + b, 0)
  const sampled = h.counted != null && h.of != null && h.counted < h.of
  return (
    <figure className="value-hist">
      <div className="chart-wrap" ref={ref}>
        <svg width={width} height={HH} role="img"
          aria-label={`Distribution of the values of ${name}, from ${fmtValue(h.min)} to ${fmtValue(h.max)}`}>
          <g transform={`translate(${HM.left},${HM.top})`}>
            {yTicks.map((t) => (
              <g key={t} transform={`translate(0,${y(t)})`}>
                <line className="grid" x2={pw} />
                <text className="tick" x={-8} dy="0.32em" textAnchor="end">{fmtCompact(t)}</text>
              </g>
            ))}
            {h.counts.map((c, i) => (
              <path key={i} d={topRoundedBar(i * bw + 1, y(c), Math.max(1, bw - 2), ph - y(c), 3)}
                className={`bar series-1${hover === i ? ' hot' : ''}`} />
            ))}
            <line className="baseline" x2={pw} y1={ph} y2={ph} />
            {h.min < 0 && h.max > 0 && <line className="zero-line" x1={x(0)} x2={x(0)} y1={0} y2={ph} />}
            {rangeTicks(h.min, h.max).map((t) => (
              <g key={t} transform={`translate(${x(t)},${ph})`}>
                <line className="baseline" y2={4} />
                <text className="tick" y={16} textAnchor="middle">{fmtValue(t)}</text>
              </g>
            ))}
            <text className="axis-title" x={pw / 2} y={ph + 34} textAnchor="middle">Value</text>
            <text className="axis-title" transform={`translate(${-46},${ph / 2}) rotate(-90)`} textAnchor="middle">
              Numbers
            </text>
            {h.counts.map((_, i) => (
              <rect key={i} className="hit" x={i * bw} y={0} width={bw} height={ph}
                onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} />
            ))}
          </g>
        </svg>
        {hover !== null && (
          <div className="tooltip" style={{ left: HM.left + (hover + 0.5) * bw, top: HM.top + y(h.counts[hover]) }}>
            <strong>{fmtValue(h.min + hover * binW)} to {fmtValue(h.min + (hover + 1) * binW)}</strong>
            <span>{num(h.counts[hover])} numbers · {fmtPct(h.counts[hover] / Math.max(1, total))}</span>
          </div>
        )}
      </div>
      {sampled && <figcaption className="muted small">Counted on {num(h.counted!)} of the {num(h.of!)} values, evenly spaced through the tensor.</figcaption>}
    </figure>
  )
}

/** A window of a tensor's values that moves over every dimension: arrows (Shift for a page), the position
 * fields, the map of the whole matrix, and for more than two dimensions the index of each other one. */
function ValueBrowser({ v, set }: { v: TensorView; set: (p: Params) => void }) {
  const w = v.window!
  const values = v.values!
  const wrapped = v.layout === 'wrapped'
  const rowDim = wrapped ? null : v.dims[v.dims.length - 2]
  const colDim = wrapped ? v.dims[0] : v.dims[v.dims.length - 1]
  const lead = wrapped ? [] : v.dims.slice(0, -2)
  const [find, setFind] = useState('')
  const go = (row: number, col: number) => set({
    row: Math.max(0, Math.min(row, w.rows_total - 1)), col: Math.max(0, Math.min(col, w.cols_total - 1)), find: '' })
  const pageR = Math.max(1, w.rows), pageC = Math.max(1, w.cols)
  const onKey = (e: KeyboardEvent) => {
    const r = e.shiftKey ? pageR : 1, c = e.shiftKey ? pageC : 1
    const moves: Record<string, [number, number]> = { ArrowUp: [-r, 0], ArrowDown: [r, 0], ArrowLeft: [0, -c], ArrowRight: [0, c],
      PageUp: [-pageR, 0], PageDown: [pageR, 0], Home: [-w.row, -w.col] }
    const m = moves[e.key]
    if (!m) return
    e.preventDefault()
    go(w.row + m[0], w.col + m[1])
  }
  const rowsName = wrapped ? `${colDim.name} from` : rowDim!.name
  const index = (r: number) => (wrapped ? (w.row + r) * 16 : w.row + r)
  return (
    <div className="value-browser">
      {lead.length > 0 && (
        <p className="lead-dims small">
          Showing the matrix of the last two dimensions at
          {lead.map((d, i) => (
            <label key={i}> {d.name} <input type="number" min={0} max={d.size - 1} value={v.at?.[i] ?? 0}
              onChange={(e) => set({ at: lead.map((_, j) => (j === i ? Number(e.target.value) : v.at?.[j] ?? 0)).join(','), find: '' })} />
              <span className="muted"> / {d.size - 1}</span></label>
          ))}
        </p>
      )}
      <div className="browser-bar">
        <span className="small">
          {wrapped ? <>{colDim.name} <b>{num(w.row * 16)}–{num(Math.min(colDim.size, (w.row + w.rows) * 16) - 1)}</b> of {num(colDim.size)}, 16 per row</>
            : <>{rowDim!.name} <b>{num(w.row)}–{num(w.row + w.rows - 1)}</b> of {num(w.rows_total)} ·{' '}
              {colDim.name} <b>{num(w.col)}–{num(w.col + w.cols - 1)}</b> of {num(w.cols_total)}</>}
        </span>
        <span className="pad">
          <button type="button" className="small" title="Up (↑, Shift for a page)" disabled={w.row === 0} onClick={() => go(w.row - pageR, w.col)}>↑</button>
          <button type="button" className="small" title="Down (↓)" disabled={w.row + w.rows >= w.rows_total} onClick={() => go(w.row + pageR, w.col)}>↓</button>
          <button type="button" className="small" title="Left (←)" disabled={w.col === 0} onClick={() => go(w.row, w.col - pageC)}>←</button>
          <button type="button" className="small" title="Right (→)" disabled={w.col + w.cols >= w.cols_total} onClick={() => go(w.row, w.col + pageC)}>→</button>
        </span>
        {!wrapped && (
          <span className="jump small">
            <label>row <input type="number" min={0} max={w.rows_total - 1} defaultValue={w.row} key={`r${w.row}`}
              onKeyDown={(e) => { if (e.key === 'Enter') go(Number((e.target as HTMLInputElement).value) || 0, w.col) }} /></label>
            <label>column <input type="number" min={0} max={w.cols_total - 1} defaultValue={w.col} key={`c${w.col}`}
              onKeyDown={(e) => { if (e.key === 'Enter') go(w.row, Number((e.target as HTMLInputElement).value) || 0) }} /></label>
          </span>
        )}
        {rowDim?.labels === 'token' && (
          <form className="small" onSubmit={(e) => { e.preventDefault(); if (find) set({ find, col: w.col }) }}>
            <input value={find} onChange={(e) => setFind(e.target.value)} placeholder="Go to a token" aria-label="Go to a token" />
            {v.found === null && <span className="muted"> not in the vocabulary</span>}
          </form>
        )}
        <MiniMap w={w} onGo={go} />
      </div>
      <div className="table-scroll value-scroll" tabIndex={0} onKeyDown={onKey} aria-label="Values: arrow keys move, Shift moves a page">
        <table className="data-table value-grid">
          <thead>
            <tr>
              <th className="corner" colSpan={v.row_labels ? 2 : 1}>
                <span className="muted">{rowsName} ↓</span><br />{wrapped ? '+ offset' : colDim.name} →
              </th>
              {values[0]?.map((_, j) => (
                <th key={j} className="num mono col-head">
                  {wrapped ? `+${w.col + j}` : w.col + j}
                  {v.col_labels && <><br /><span className="muted">{v.col_labels[j]}</span></>}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {values.map((r, i) => (
              <tr key={i}>
                <th className="mono num">{index(i)}</th>
                {v.row_labels && <th className={`mono${rowDim?.labels === 'token' ? ' token-cell' : ''}`}>{v.row_labels[i]}</th>}
                {r.map((x, j) => <td key={j} className="num mono" style={{ background: heat(x, v.stats.abs_mean) }}>{x.toFixed(4)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">Click the table, then move with the arrow keys; Shift moves a page.</p>
    </div>
  )
}

/** Where the window is in the whole matrix; a click moves it there. */
function MiniMap({ w, onGo }: { w: NonNullable<TensorView['window']>; onGo: (row: number, col: number) => void }) {
  const ratio = w.rows_total / w.cols_total
  const W = ratio > 1 ? Math.max(18, 64 / ratio) : 64, H = ratio > 1 ? 64 : Math.max(10, 64 * ratio)
  const x = (w.col / w.cols_total) * W, y = (w.row / w.rows_total) * H
  const bw = Math.max(4, (w.cols / w.cols_total) * W), bh = Math.max(4, (w.rows / w.rows_total) * H)
  return (
    <svg className="minimap" width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img"
      aria-label="Where the shown values are in the whole matrix; click to move there"
      onClick={(e) => {
        const box = e.currentTarget.getBoundingClientRect()
        const fx = (e.clientX - box.left) / box.width, fy = (e.clientY - box.top) / box.height
        onGo(Math.round(fy * w.rows_total - w.rows / 2), Math.round(fx * w.cols_total - w.cols / 2))
      }}>
      <title>Click to move there</title>
      <rect className="minimap-all" x={0.5} y={0.5} width={W - 1} height={H - 1} />
      <rect className="minimap-window" x={Math.min(x, W - bw)} y={Math.min(y, H - bh)} width={bw} height={bh} />
    </svg>
  )
}

/** Blue for negative, orange for positive values, stronger the further from zero (relative to the mean |x|). */
function heat(x: number, scale: number): string {
  const a = Math.min(1, Math.abs(x) / (3 * (scale || 1))) * 0.45
  return x < 0 ? `rgba(37, 125, 224, ${a})` : `rgba(244, 114, 48, ${a})`
}

// ==== tokenizer =====================================================================================

interface VocabEntry { id: number; stored: string; text: string; bytes: string | null; special: boolean; part: string }
interface VocabPart { id: string; label: string; start: number; count: number }

function TokenizerView({ d, set }: { d: Inspection; set: (p: Params) => void }) {
  const vocab = d.vocab as { offset: number; matches: number; query: string; part: string; entries: VocabEntry[] }
  const parts = d.parts as VocabPart[]
  const label = Object.fromEntries(parts.map((p) => [p.id, p.label]))
  const [q, setQ] = useState(vocab.query)
  return (
    <section className="card insp-vocab">
      <header className="panel-header">
        <h3>Vocabulary</h3>
        <form onSubmit={(e) => { e.preventDefault(); set({ q, offset: 0 }) }}>
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Find a token" aria-label="Find a token" />
        </form>
      </header>
      <div className="vocab-parts" role="group" aria-label="Part of the vocabulary">
        {[{ id: '', label: 'All', count: d.vocab_size as number }, ...parts].map((p) => (
          <button key={p.id} type="button" className={`chip${vocab.part === p.id ? ' on' : ''}`} aria-pressed={vocab.part === p.id}
            onClick={() => set({ part: p.id, offset: 0 })}>{p.label} <span className="muted">{num(p.count)}</span></button>
        ))}
      </div>
      <Pager offset={vocab.offset} count={vocab.entries.length} total={vocab.matches} onGo={(o) => set({ offset: o })} />
      <div className="table-scroll">
        <table className="data-table">
          <thead><tr><th className="num">Id</th><th>Text</th><th>Stored as</th><th>Bytes</th><th>Kind</th></tr></thead>
          <tbody>
            {vocab.entries.map((e) => (
              <tr key={e.id} className={e.special ? 'highlight' : ''}>
                <td className="num mono">{e.id}</td>
                <td className="mono token-cell">{e.text}</td>
                <td className="mono muted">{e.stored}</td>
                <td className="mono muted small">{e.bytes ?? '–'}</td>
                <td className="muted small">{label[e.part]}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function Pager({ offset, count, total, onGo }: { offset: number; count: number; total: number; onGo: (o: number) => void }) {
  const page = 100
  return (
    <div className="pager-row">
      <span className="muted">{count ? `${num(offset)}–${num(offset + count - 1)} of ${num(total)}` : 'nothing found'}</span>
      <button type="button" className="small" disabled={offset === 0} onClick={() => onGo(Math.max(0, offset - page))}>← Previous</button>
      <button type="button" className="small" disabled={offset + count >= total} onClick={() => onGo(offset + page)}>Next →</button>
    </div>
  )
}

// ==== JSON ==========================================================================================

function JsonTree({ value, depth, name }: { value: unknown; depth: number; name?: string }) {
  const [open, setOpen] = useState(depth < 2)
  // Keys and values coloured as everywhere JSON is shown (JsonText); array positions are not keys.
  const label = name !== undefined && (/^\d+$/.test(name) && depth > 0
    ? <span className="muted">{name}: </span> : <span className="json-k">{JSON.stringify(name)}<span className="json-p">: </span></span>)
  if (value === null || typeof value !== 'object') {
    if (typeof value === 'string' && value.startsWith('… ')) return <div className="json-line">{label}<span className="json-more">{value}</span></div>
    return <div className="json-line">{label}<JsonText text={JSON.stringify(value)} /></div>
  }
  const entries = Array.isArray(value) ? value.map((v, i) => [String(i), v] as const) : Object.entries(value)
  const summary = Array.isArray(value) ? `[${entries.length}]` : `{${entries.length}}`
  return (
    <div className="json-node">
      <button type="button" className="json-toggle" onClick={() => setOpen(!open)} aria-expanded={open}>
        <span className="chevron" aria-hidden>{open ? '▾' : '▸'}</span>{label}<span className="muted">{summary}</span>
      </button>
      {open && <div className="json-children">{entries.map(([k, v]) => <JsonTree key={k} name={k} value={v} depth={depth + 1} />)}</div>}
    </div>
  )
}

// ==== lines and arrays ==============================================================================

interface LinePage { lines: { number: number; text: string; cut: number }[]; total_lines: number; exact: boolean;
  next: { cursor: number; line: number } | null }

function Lines({ run, path, first }: { run: string; path: string; first: Inspection }) {
  const start = first as unknown as LinePage
  const [lines, setLines] = useState(start.lines)
  const [next, setNext] = useState(start.next)
  const more = () => next && api.inspect(run, path, { cursor: next.cursor, line: next.line }).then((d) => {
    const p = d as unknown as LinePage
    setLines((l) => [...l, ...p.lines])
    setNext(p.next)
  })
  return (
    <section className="card">
      <h3>{start.exact ? '' : '≈ '}{num(start.total_lines)} lines <span className="muted small">· raw, as stored</span></h3>
      <div className="raw-lines">
        {lines.map((l) => (
          <div key={l.number} className="raw-line-row">
            <span className="line-no">{l.number}</span>
            <code><JsonText text={l.text} />{l.cut > 0 && <span className="muted"> … {num(l.cut)} more characters</span>}</code>
          </div>
        ))}
      </div>
      {next && <button type="button" onClick={more}>Next 100 lines</button>}
    </section>
  )
}

function Arrays({ d }: { d: Inspection }) {
  const arrays = d.arrays as { name: string; shape: number[]; dtype: string; numel: number; first: unknown[] }[]
  return (
    <section className="card">
      <table className="data-table stack">
        <thead><tr><th>Name</th><th>Shape</th><th>Type</th><th className="num">Values</th><th>First values</th></tr></thead>
        <tbody>
          {arrays.map((a) => (
            <tr key={a.name}>
              <td className="mono"><Breakable text={a.name} /></td><td className="mono" data-label="Shape">[{a.shape.join(', ')}]</td>
              <td className="mono" data-label="Type">{a.dtype}</td>
              <td className="num" data-label="Values">{num(a.numel)}</td><td className="mono small" data-label="First values">{a.first.join(', ')}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}


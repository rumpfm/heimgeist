// A line chart to explore: drag a box to zoom (a flat drag zooms only along x), pinch or ⌘/Ctrl + scroll to zoom
// around the pointer, Shift + drag to pan, double-click to see everything again. The axes can be set by hand,
// y can be logarithmic and every series can be hidden.

import { useEffect, useMemo, useRef, useState } from 'react'
import { useElementWidth } from './util'

export interface XY { x: number; y: number }
export interface Series {
  id: string
  label: string
  color: string // a CSS colour, e.g. var(--series-1)
  points: XY[]
  dots?: boolean // measurements: drawn as dots joined by a thin line
  dashed?: boolean
  hidden?: boolean // hidden at first (can be shown from the legend)
  fmt?: (v: number) => string // the value in the tooltip, if not the chart's y format
}
export interface Rule { at: number; label: string; color?: string; dashed?: boolean }
export interface Domain { x0: number; x1: number; y0: number; y1: number }

const M = { top: 12, right: 18, bottom: 30, left: 58 }

/** About `n` round numbers from a to b. */
function linearTicks(a: number, b: number, n = 5): number[] {
  if (!(b > a)) return [a]
  const raw = (b - a) / n
  const mag = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw
  const out: number[] = []
  for (let v = Math.ceil(a / step) * step; v <= b + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)))
  return out
}

/** Powers of ten between a and b (and 2× and 5× when few). */
function logTicks(a: number, b: number): number[] {
  const out: number[] = []
  for (let e = Math.floor(Math.log10(a)); e <= Math.ceil(Math.log10(b)); e++) {
    for (const m of [1, 2, 5]) {
      const v = m * 10 ** e
      if (v >= a && v <= b) out.push(v)
    }
  }
  const pow = out.filter((v) => Math.abs(Math.log10(v) % 1) < 1e-9)
  return pow.length >= 3 ? pow : out.length > 8 ? out.filter((_, i) => i % 2 === 0) : out
}

function nearest(points: XY[], x: number): XY | undefined {
  let lo = 0
  let hi = points.length - 1
  if (hi < 0) return undefined
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if (points[mid].x < x) lo = mid
    else hi = mid
  }
  return Math.abs(points[lo].x - x) <= Math.abs(points[hi].x - x) ? points[lo] : points[hi]
}

export function InteractiveChart({ series, height = 300, fmtX, fmtY, xLabel, yLabel, rules = [], vrules = [],
  xFull, logAllowed = true, xDomain, onXDomain, initialLog = false, compact = false }: {
  series: Series[]
  height?: number
  fmtX: (v: number) => string
  fmtY: (v: number) => string
  xLabel?: string
  yLabel?: string
  rules?: Rule[] // horizontal lines (e.g. uniform guessing)
  vrules?: Rule[] // vertical lines (e.g. checkpoints)
  xFull?: [number, number] // the whole x range to show when not zoomed (e.g. 0 … all steps)
  logAllowed?: boolean
  xDomain?: [number, number] | null // a shared x zoom (charts that move together)
  onXDomain?: (d: [number, number] | null) => void
  initialLog?: boolean
  compact?: boolean // a small chart: no legend for a single series, no hint under it
}) {
  const box = useRef<HTMLDivElement>(null)
  const svg = useRef<SVGSVGElement>(null)
  const width = useElementWidth(box)
  const [hidden, setHidden] = useState<Set<string>>(() => new Set(series.filter((s) => s.hidden).map((s) => s.id)))
  const [log, setLog] = useState(initialLog)
  const [ownX, setOwnX] = useState<[number, number] | null>(null)
  const [yZoom, setYZoom] = useState<[number, number] | null>(null)
  const [drag, setDrag] = useState<{ x: number; y: number; x2: number; y2: number; pan: boolean; d: Domain } | null>(null)
  const [hover, setHover] = useState<number | null>(null) // data x under the pointer
  const [axes, setAxes] = useState(false)
  const xZoom = xDomain !== undefined ? xDomain : ownX
  const setXZoom = (d: [number, number] | null) => (onXDomain ? onXDomain(d) : setOwnX(d))

  const pw = Math.max(50, width - M.left - M.right)
  const ph = height - M.top - M.bottom
  const shown = useMemo(() => series.filter((s) => !hidden.has(s.id)).map((s) => ({
    ...s, points: s.points.filter((p) => Number.isFinite(p.y) && (!log || p.y > 0)),
  })), [series, hidden, log])

  // What is shown when not zoomed: all x, and y from the lowest to the highest value in view (with a margin).
  const all = shown.flatMap((s) => s.points)
  const fx: [number, number] = xFull ?? [Math.min(...all.map((p) => p.x), 0), Math.max(...all.map((p) => p.x), 1)]
  const [x0, x1] = xZoom ?? fx
  const inView = all.filter((p) => p.x >= x0 && p.x <= x1).map((p) => p.y)
  const ruleYs = rules.map((r) => r.at).filter((v) => !log || v > 0)
  let lo = Math.min(...(inView.length ? inView : [0]), ...ruleYs)
  let hi = Math.max(...(inView.length ? inView : [1]), ...ruleYs)
  if (log) {
    lo = Math.max(lo, 1e-9)
    hi = Math.max(hi, lo * 1.01)
    ;[lo, hi] = [lo / 1.08, hi * 1.08]
  } else {
    const pad = (hi - lo || Math.abs(hi) || 1) * 0.06
    ;[lo, hi] = [lo >= 0 && lo - pad < 0 ? 0 : lo - pad, hi + pad]
  }
  const [y0, y1] = yZoom ?? [lo, hi]
  const d: Domain = { x0, x1: x1 > x0 ? x1 : x0 + 1, y0, y1: y1 > y0 ? y1 : y0 + 1 }

  const sx = (v: number) => ((v - d.x0) / (d.x1 - d.x0)) * pw
  const ty = (v: number) => (log ? Math.log10(Math.max(v, 1e-12)) : v)
  const sy = (v: number) => ph - ((ty(v) - ty(d.y0)) / (ty(d.y1) - ty(d.y0))) * ph
  const ix = (px: number) => d.x0 + (px / pw) * (d.x1 - d.x0)
  const iy = (py: number) => {
    const t = ty(d.y0) + ((ph - py) / ph) * (ty(d.y1) - ty(d.y0))
    return log ? 10 ** t : t
  }
  const xTicks = linearTicks(d.x0, d.x1, Math.max(2, Math.round(pw / 110)))
  const yTicks = (log ? logTicks(d.y0, d.y1) : linearTicks(d.y0, d.y1, 5)).filter((v) => v >= d.y0 && v <= d.y1)

  const path = (pts: XY[]) => {
    let out = ''
    let started = false
    for (const p of pts) {
      out += `${started ? 'L' : 'M'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`
      started = true
    }
    return out
  }

  // Pinch / ⌘-scroll zooms x around the pointer (with Shift: y). A listener of our own, so the page does not scroll.
  const { x0: dx0, x1: dx1, y0: dy0, y1: dy1 } = d
  useEffect(() => {
    const el = svg.current
    if (!el) return
    const tf = (v: number) => (log ? Math.log10(Math.max(v, 1e-12)) : v)
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return
      e.preventDefault()
      const r = el.getBoundingClientRect()
      const f = Math.exp(Math.max(-0.5, Math.min(0.5, e.deltaY * 0.01)))
      if (e.shiftKey) {
        const t = tf(dy0) + ((ph - (e.clientY - r.top - M.top)) / ph) * (tf(dy1) - tf(dy0))
        const c = log ? 10 ** t : t
        setYZoom([c - (c - dy0) * f, c + (dy1 - c) * f])
      } else {
        const c = dx0 + ((e.clientX - r.left - M.left) / pw) * (dx1 - dx0)
        const next: [number, number] = [c - (c - dx0) * f, c + (dx1 - c) * f]
        if (onXDomain) onXDomain(next)
        else setOwnX(next)
      }
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [dx0, dx1, dy0, dy1, log, pw, ph, onXDomain])

  const local = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect()
    return { x: Math.max(0, Math.min(pw, e.clientX - r.left - M.left)), y: Math.max(0, Math.min(ph, e.clientY - r.top - M.top)) }
  }
  const onDown = (e: React.PointerEvent) => {
    if (e.button !== 0) return
    try { (e.target as Element).setPointerCapture(e.pointerId) } catch { /* not a real pointer */ }
    const p = local(e)
    setDrag({ x: p.x, y: p.y, x2: p.x, y2: p.y, pan: e.shiftKey, d })
  }
  const onMove = (e: React.PointerEvent) => {
    const p = local(e)
    setHover(ix(p.x))
    if (!drag) return
    if (drag.pan) {
      const dx = ((p.x - drag.x) / pw) * (drag.d.x1 - drag.d.x0)
      setXZoom([drag.d.x0 - dx, drag.d.x1 - dx])
      if (!log) {
        const dy = ((p.y - drag.y) / ph) * (drag.d.y1 - drag.d.y0)
        setYZoom([drag.d.y0 + dy, drag.d.y1 + dy])
      }
    }
    setDrag({ ...drag, x2: p.x, y2: p.y })
  }
  const onUp = () => {
    if (drag && !drag.pan) {
      const w = Math.abs(drag.x2 - drag.x)
      const h = Math.abs(drag.y2 - drag.y)
      if (w > 6) setXZoom([ix(Math.min(drag.x, drag.x2)), ix(Math.max(drag.x, drag.x2))])
      if (h > 12 && w > 6) setYZoom([iy(Math.max(drag.y, drag.y2)), iy(Math.min(drag.y, drag.y2))])
    }
    setDrag(null)
  }
  const reset = () => { setXZoom(null); setYZoom(null) }
  const zoomed = xZoom !== null || yZoom !== null

  const tip = hover !== null && hover >= d.x0 && hover <= d.x1 ? shown
    .map((s) => ({ s, p: nearest(s.points, hover) }))
    .filter((t): t is { s: typeof shown[number]; p: XY } => t.p !== undefined && Math.abs(sx(t.p.x) - sx(hover)) < 40) : []
  const tipX = tip.length ? tip[0].p.x : null

  return (
    <div className={`ichart${compact ? ' compact' : ''}`} ref={box}>
      <div className="ichart-tools">
        <div className="ichart-legend" role="group" aria-label="Series" hidden={compact && series.length < 2}>
          {series.map((s) => (
            <button key={s.id} type="button" className={`ichart-chip${hidden.has(s.id) ? ' off' : ''}`} aria-pressed={!hidden.has(s.id)}
              onClick={() => setHidden((h) => { const n = new Set(h); if (n.has(s.id)) n.delete(s.id); else n.add(s.id); return n })}>
              <span className={`ichart-key${s.dots ? ' dots' : ''}${s.dashed ? ' dashed' : ''}`} style={{ color: s.color }} />{s.label}
            </button>
          ))}
        </div>
        <div className="ichart-controls">
          {logAllowed && (
            <div className="segmented" role="group" aria-label="y scale">
              <button type="button" className={log ? '' : 'on'} onClick={() => { setLog(false); setYZoom(null) }}>Linear</button>
              <button type="button" className={log ? 'on' : ''} onClick={() => { setLog(true); setYZoom(null) }}>Log</button>
            </div>
          )}
          <button type="button" className={`small${axes ? ' on' : ''}`} aria-expanded={axes} onClick={() => setAxes(!axes)}>Axes</button>
          {zoomed && <button type="button" className="small" onClick={reset}>Reset zoom</button>}
        </div>
      </div>
      {axes && (
        <div className="ichart-axes">
          <AxisRange label={xLabel ?? 'x'} lo={d.x0} hi={d.x1} auto={xZoom === null} fmt={fmtX}
            onSet={(a, b) => setXZoom([a, b])} onAuto={() => setXZoom(null)} />
          <AxisRange label={yLabel ?? 'y'} lo={d.y0} hi={d.y1} auto={yZoom === null} fmt={fmtY} positive={log}
            onSet={(a, b) => setYZoom([a, b])} onAuto={() => setYZoom(null)} />
        </div>
      )}
      <svg ref={svg} width={width} height={height} className="ichart-svg" role="img"
        aria-label={`${yLabel ?? ''} over ${xLabel ?? ''}`} onDoubleClick={reset}>
        <defs><clipPath id={`clip-${series.map((s) => s.id).join('-')}`}><rect width={pw} height={ph} /></clipPath></defs>
        <g transform={`translate(${M.left},${M.top})`}>
          {yTicks.map((t) => (
            <g key={`y${t}`}>
              <line className="grid-line" x1={0} x2={pw} y1={sy(t)} y2={sy(t)} />
              <text className="axis-label" x={-8} y={sy(t)} dy="0.32em" textAnchor="end">{fmtY(t)}</text>
            </g>
          ))}
          {xTicks.map((t) => (
            <text key={`x${t}`} className="axis-label" x={sx(t)} y={ph + 18} textAnchor="middle">{fmtX(t)}</text>
          ))}
          <line className="axis-line" x1={0} x2={pw} y1={ph} y2={ph} />
          <g clipPath={`url(#clip-${series.map((s) => s.id).join('-')})`}>
            {rules.filter((r) => !log || r.at > 0).map((r) => (
              <g key={`r${r.label}`} className="ichart-rule">
                <line x1={0} x2={pw} y1={sy(r.at)} y2={sy(r.at)} style={{ stroke: r.color }} strokeDasharray={r.dashed === false ? undefined : '5 4'} />
                <text x={pw - 4} y={sy(r.at) - 4} textAnchor="end">{r.label}</text>
              </g>
            ))}
            {vrules.filter((r) => r.at >= d.x0 && r.at <= d.x1).map((r, i) => (
              <g key={`v${i}`} className="ichart-vrule">
                <line x1={sx(r.at)} x2={sx(r.at)} y1={0} y2={ph} style={{ stroke: r.color }} strokeDasharray={r.dashed ? '3 3' : undefined} />
                <title>{r.label}</title>
              </g>
            ))}
            {shown.map((s) => (
              <g key={s.id} style={{ color: s.color }}>
                <path className={`ichart-line${s.dots ? ' thin' : ''}`} d={path(s.points)} strokeDasharray={s.dashed ? '6 4' : undefined} />
                {s.dots && s.points.filter((p) => p.x >= d.x0 && p.x <= d.x1).map((p, i) => (
                  <circle key={i} className="ichart-dot" cx={sx(p.x)} cy={sy(p.y)} r={3} />
                ))}
              </g>
            ))}
            {tipX !== null && <line className="ichart-cross" x1={sx(tipX)} x2={sx(tipX)} y1={0} y2={ph} />}
            {tip.map((t) => <circle key={t.s.id} className="ichart-hover" cx={sx(t.p.x)} cy={sy(t.p.y)} r={4} style={{ color: t.s.color }} />)}
            {drag && !drag.pan && (
              <rect className="ichart-box" x={Math.min(drag.x, drag.x2)} width={Math.abs(drag.x2 - drag.x)}
                y={Math.abs(drag.y2 - drag.y) > 12 ? Math.min(drag.y, drag.y2) : 0}
                height={Math.abs(drag.y2 - drag.y) > 12 ? Math.abs(drag.y2 - drag.y) : ph} />
            )}
          </g>
          <rect className="ichart-hit" width={pw} height={ph} onPointerDown={onDown} onPointerMove={onMove}
            onPointerUp={onUp} onPointerLeave={() => { if (!drag) setHover(null) }} />
        </g>
      </svg>
      <div className="ichart-foot">
        <span className="ichart-tip" aria-live="off">
          {tip.length > 0 && tipX !== null ? (
            <>
              <span className="muted">{xLabel ? `${xLabel} ` : ''}{fmtX(tipX)}</span>
              {tip.map((t) => (
                <span key={t.s.id}><span className="ichart-key" style={{ color: t.s.color }} />{t.s.label}{' '}
                  <strong className="mono">{(t.s.fmt ?? fmtY)(t.p.y)}</strong></span>
              ))}
            </>
          ) : !compact && <span className="muted">Drag to zoom · ⌘/Ctrl + scroll or pinch to zoom · Shift + drag to move · double-click to reset</span>}
        </span>
      </div>
    </div>
  )
}

/** A from–to pair for one axis, typed in; "auto" fits the data. */
function AxisRange({ label, lo, hi, auto, fmt, positive, onSet, onAuto }: {
  label: string; lo: number; hi: number; auto: boolean; fmt: (v: number) => string; positive?: boolean
  onSet: (lo: number, hi: number) => void; onAuto: () => void
}) {
  const show = (v: number) => String(Number(v.toPrecision(4)))
  const [a, setA] = useState(show(lo))
  const [b, setB] = useState(show(hi))
  const [was, setWas] = useState(`${lo}|${hi}`)
  if (`${lo}|${hi}` !== was) { setWas(`${lo}|${hi}`); setA(show(lo)); setB(show(hi)) }
  const ok = (s: string) => s.trim() !== '' && Number.isFinite(Number(s)) && (!positive || Number(s) > 0)
  const apply = () => { if (ok(a) && ok(b) && Number(b) > Number(a)) onSet(Number(a), Number(b)) }
  return (
    <form className="ichart-range" onSubmit={(e) => { e.preventDefault(); apply() }}>
      <span className="ichart-range-label">{label}</span>
      <input aria-label={`${label} from`} value={a} onChange={(e) => setA(e.target.value)} onBlur={apply}
        aria-invalid={!ok(a)} style={{ width: `${Math.max(6, a.length + 2)}ch` }} />
      <span className="muted">to</span>
      <input aria-label={`${label} to`} value={b} onChange={(e) => setB(e.target.value)} onBlur={apply}
        aria-invalid={!ok(b)} style={{ width: `${Math.max(6, b.length + 2)}ch` }} />
      <span className="muted small">({fmt(lo)} – {fmt(hi)})</span>
      <button type="button" className="link small" disabled={auto} onClick={onAuto}>Fit to data</button>
    </form>
  )
}

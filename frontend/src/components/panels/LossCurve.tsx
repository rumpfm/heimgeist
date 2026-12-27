import { Help } from '../../help'
import { useRef, useState } from 'react'
import { fmtCompact, fmtInt, niceTicks, useElementWidth } from '../../charts/util'
import { ChartFrame } from './ChartFrame'

interface Point { step: number; train: number; lr: number; grad_norm: number }
interface Eval { step: number; train: number; valid: number }

const H = 280
const LR_H = 70
const GAP = 26 // between the loss chart and the learning-rate strip
const M = { top: 14, right: 24, bottom: 34, left: 52 }

const fmtLoss = (v: number) => v.toFixed(3)
const fmtLr = (v: number) => (v === 0 ? '0' : v.toExponential(1).replace('e-', 'e−'))

/** Training loss (every logged step), validation loss (every measurement) and the learning rate below. */
export function LossCurve({ title, help, data }: { title: string; help: string | null; data: Record<string, unknown> }) {
  const points = data.points as Point[]
  const evals = data.evals as Eval[]
  const uniform = data.uniform as number
  const steps = data.steps as number
  const reference = data.reference as { label: string; value: number } | null | undefined
  const bestStep = data.best_step as number | null | undefined
  const best = bestStep != null ? evals.find((e) => e.step === bestStep) : undefined
  const mark = data.mark as { step: number; label: string } | null | undefined // a step to point out, e.g. a checkpoint
  const ref = useRef<HTMLDivElement>(null)
  const width = useElementWidth(ref)
  const [hover, setHover] = useState<number | null>(null)

  const pw = width - M.left - M.right
  const ph = H - M.top - M.bottom
  const yMax = Math.max(uniform * 1.05, ...points.map((p) => p.train), ...evals.map((e) => e.valid))
  const yTicks = niceTicks(yMax, 5)
  const top = yTicks[yTicks.length - 1]
  const x = (s: number) => (s / Math.max(1, steps)) * pw
  const y = (v: number) => ph - (Math.min(v, top) / top) * ph
  const xTicks = niceTicks(steps, 5).filter((t) => t <= steps)
  const lrMax = Math.max(1e-12, ...points.map((p) => p.lr))
  const lrY = (v: number) => LR_H - 8 - (v / lrMax) * (LR_H - 16)

  const line = (pts: { step: number; v: number }[]) => pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.step)},${y(p.v)}`).join('')
  const nearest = <T extends { step: number }>(arr: T[], s: number) =>
    arr.reduce<T | undefined>((b, p) => (!b || Math.abs(p.step - s) < Math.abs(b.step - s) ? p : b), undefined)

  function onMove(e: React.MouseEvent<SVGRectElement>) {
    const box = e.currentTarget.getBoundingClientRect()
    const s = ((e.clientX - box.left) / pw) * steps
    setHover(nearest(points, s)?.step ?? nearest(evals, s)?.step ?? null)
  }
  const hp = hover !== null ? nearest(points, hover) : undefined
  const he = hover !== null ? nearest(evals, hover) : undefined

  const table = (
    <table className="data-table">
      <thead><tr><th className="num">Step</th><th className="num">Training loss</th><th className="num">Validation loss</th></tr></thead>
      <tbody>
        {evals.map((e) => (
          <tr key={e.step}><td className="num">{fmtInt(e.step)}</td><td className="num">{fmtLoss(e.train)}</td>
            <td className="num">{fmtLoss(e.valid)}{best?.step === e.step ? ' (kept)' : ''}</td></tr>
        ))}
      </tbody>
    </table>
  )

  return (
    <ChartFrame title={title} help={help} table={table}>
      <div className="legend">
        <span><span className="swatch series-1" />Training loss</span>
        <span><span className="swatch series-2" />Validation loss</span>
        <span><span className="swatch dashed" />Uniform guessing ({uniform.toFixed(2)})</span>
        {reference && <span><span className="swatch ref-dashed" />{reference.label} ({reference.value.toFixed(2)})</span>}
        {best && <span><span className="swatch best-mark" />Kept: best validation loss (step {fmtInt(best.step)})</span>}
        {mark && <span><span className="swatch mark-swatch" />{mark.label} (step {fmtInt(mark.step)})</span>}
      </div>
      <div ref={ref} className="chart-wrap">
        <svg width={width} height={H + LR_H + GAP} role="img" aria-label="Loss and learning rate over the training steps">
          <g transform={`translate(${M.left},${M.top})`}>
            {yTicks.map((t) => (
              <g key={t} transform={`translate(0,${y(t)})`}>
                <line className="grid" x2={pw} />
                <text className="tick" x={-8} dy="0.32em" textAnchor="end">{+t.toFixed(2)}</text>
              </g>
            ))}
            <line className="uniform-line" x1={0} x2={pw} y1={y(uniform)} y2={y(uniform)} />
            {reference && (
              <g>
                <line className="reference-line" x1={0} x2={pw} y1={y(reference.value)} y2={y(reference.value)} />
                <text className="ref-label" x={pw - 4} y={y(reference.value) - 6} textAnchor="end">{reference.label}</text>
              </g>
            )}
            {best && <line className="best-line" x1={x(best.step)} x2={x(best.step)} y1={0} y2={ph} />}
            {mark && <line className="mark-line" x1={x(mark.step)} x2={x(mark.step)} y1={0} y2={ph} />}
            {points.length > 1 && (
              <path className="line series-1" fill="none" d={line(points.map((p) => ({ step: p.step, v: p.train })))} />
            )}
            {evals.length > 0 && (
              <path className="line series-2" fill="none" d={line(evals.map((e) => ({ step: e.step, v: e.valid })))} />
            )}
            {evals.map((e) => <circle key={e.step} className="marker series-2" cx={x(e.step)} cy={y(e.valid)} r={3} />)}
            {best && <circle className="marker best-marker" cx={x(best.step)} cy={y(best.valid)} r={6} />}
            {hover !== null && (
              <g>
                <line className="crosshair" x1={x(hover)} x2={x(hover)} y2={ph + GAP + LR_H - 8} />
                {hp && <circle className="marker series-1" cx={x(hp.step)} cy={y(hp.train)} r={4} />}
              </g>
            )}
            <text className="axis-title" x={-M.left + 4} y={-2}>loss</text>
          </g>
          <g transform={`translate(${M.left},${M.top + ph + GAP})`}>
            <line className="grid" x2={pw} y1={LR_H - 8} y2={LR_H - 8} />
            {points.length > 1 && (
              <path className="line lr-line" fill="none"
                d={points.map((p, i) => `${i ? 'L' : 'M'}${x(p.step)},${lrY(p.lr)}`).join('')} />
            )}
            <text className="tick" x={-8} y={lrY(lrMax)} dy="0.32em" textAnchor="end">{fmtLr(lrMax)}</text>
            <text className="axis-title" x={-M.left + 4} y={lrY(lrMax) - 14}>learning rate</text>
            {xTicks.map((t) => (
              <text key={t} className="tick" x={x(t)} y={LR_H + 8} textAnchor="middle">{fmtCompact(t)}</text>
            ))}
            <text className="axis-title" x={pw / 2} y={LR_H + 24} textAnchor="middle">training step</text>
          </g>
          <rect className="hit" x={M.left} y={M.top} width={pw} height={ph + GAP + LR_H} onMouseMove={onMove}
            onMouseLeave={() => setHover(null)} />
        </svg>
        {hover !== null && (
          <div className="tooltip" style={{ left: M.left + x(hover), top: M.top + 8 }}>
            <strong>Step {fmtInt(hover)}</strong>
            {hp && <span>Training loss: {fmtLoss(hp.train)}</span>}
            {he && he.step === hover && <span>Validation loss: {fmtLoss(he.valid)}</span>}
            {best && he && he.step === hover && hover === best.step && <span>Kept: best validation loss</span>}
            {reference && <span>{reference.label}: {fmtLoss(reference.value)}</span>}
            {hp && <span>Learning rate: {fmtLr(hp.lr)}</span>}
            {hp && <span>Gradient length: {hp.grad_norm.toFixed(2)}</span>}
          </div>
        )}
      </div>
    </ChartFrame>
  )
}

/** The learning rate the schedule will use at every step (shown before training). */
export function LrSchedule({ title, help, data }: { title: string; help: string | null; data: Record<string, unknown> }) {
  const points = data.points as { step: number; lr: number }[]
  const steps = data.steps as number
  const warmup = data.warmup as number
  const ref = useRef<HTMLDivElement>(null)
  const width = useElementWidth(ref)
  const h = 150
  const pw = width - M.left - M.right
  const ph = h - M.top - M.bottom
  const max = Math.max(1e-12, ...points.map((p) => p.lr))
  const x = (s: number) => (s / Math.max(1, steps)) * pw
  const y = (v: number) => ph - (v / max) * ph
  return (
    <section className="card panel">
      <header className="panel-header"><h3>{title}<Help title={title} text={help} /></h3></header>
      <div ref={ref} className="chart-wrap">
        <svg width={width} height={h} role="img" aria-label="Learning rate over the training steps">
          <g transform={`translate(${M.left},${M.top})`}>
            {warmup > 0 && <rect className="warmup-zone" width={x(warmup)} height={ph} />}
            {warmup > 0 && <text className="zone-label" x={4} y={12}>warm-up</text>}
            <line className="grid" x2={pw} y1={ph} y2={ph} />
            <path className="line lr-line" fill="none"
              d={points.map((p, i) => `${i ? 'L' : 'M'}${x(p.step)},${y(p.lr)}`).join('')} />
            <text className="tick" x={-8} y={y(max)} dy="0.32em" textAnchor="end">{fmtLr(max)}</text>
            <text className="tick" x={-8} y={ph} dy="0.32em" textAnchor="end">0</text>
            {niceTicks(steps, 5).filter((t) => t <= steps).map((t) => (
              <text key={t} className="tick" x={x(t)} y={ph + 18} textAnchor="middle">{fmtCompact(t)}</text>
            ))}
            <text className="axis-title" x={pw / 2} y={ph + 32} textAnchor="middle">training step</text>
          </g>
        </svg>
      </div>
    </section>
  )
}

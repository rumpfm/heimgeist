import { useRef, useState } from 'react'
import { fmtInt, fmtPct, niceTicks, topRoundedBar, useElementWidth } from '../../charts/util'
import { ChartFrame } from './ChartFrame'

interface Series {
  key: string
  label: string
  bin_width: number
  overflow_from: number
  counts: number[]
}

const H = 190

/** About six round x positions from 0 to the overflow bin. */
function xTicks(max: number): number[] {
  const raw = max / 6
  const mag = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((v) => v >= raw) ?? 10 * mag
  const out = []
  for (let v = 0; v < max - step / 3; v += step) out.push(v)
  return [...out, max]
}
const M = { top: 22, right: 8, bottom: 24, left: 46 }

function binLabel(s: Series, i: number, unit: string): string {
  const lo = i * s.bin_width
  return lo >= s.overflow_from ? `${lo}+ ${unit}` : `${lo}–${lo + s.bin_width - 1} ${unit}`
}

function Histogram({ s, slot, yMax, cutoff, cutoffLabel, width, unit, countLabel, series1 }: {
  s: Series; slot: number; yMax: number; cutoff: number | null; cutoffLabel: string | null; width: number
  unit: string; countLabel: string; series1: boolean
}) {
  const [hover, setHover] = useState<number | null>(null)
  const total = s.counts.reduce((a, b) => a + b, 0)
  const pw = width - M.left - M.right
  const ph = H - M.top - M.bottom
  const n = s.counts.length
  const bw = pw / n
  const y = (v: number) => ph - (v / yMax) * ph
  const ticks = niceTicks(yMax, 3)
  // Records with more than `cutoff` words are removed: shade from cutoff+1 onwards.
  const cutX = cutoff != null && cutoff < s.overflow_from ? ((cutoff + 1) / s.bin_width) * bw : null
  const removed = (i: number) => cutX !== null && (i + 1) * bw > cutX + 0.5

  return (
    <figure className="small-multiple">
      {series1 ? null : <figcaption><span className={`swatch series-${slot}`} />{s.label}</figcaption>}
      <div className="chart-wrap">
        <svg width={width} height={H} role="img"
          aria-label={`${s.label}: length distribution, ${fmtInt(total)} ${countLabel}`}>
          <g transform={`translate(${M.left},${M.top})`}>
            {ticks.map((t) => (
              <g key={t} transform={`translate(0,${y(t)})`}>
                <line className="grid" x2={pw} />
                <text className="tick" x={-8} dy="0.32em" textAnchor="end">{t >= 1000 ? `${t / 1000}k` : t}</text>
              </g>
            ))}
            {cutX !== null && cutX < pw && (
              <g>
                <rect className="removed-zone" x={cutX} y={0} width={pw - cutX} height={ph} />
                <text className="zone-label" x={Math.min(cutX + 6, pw - 4)} y={-8}
                  textAnchor={cutX + 6 > pw - 90 ? 'end' : 'start'}>{cutoffLabel ? `over ${cutoff} ${unit}` : `removed: over ${cutoff} ${unit}`}</text>
              </g>
            )}
            {s.counts.map((c, i) => (
              <path key={i} d={topRoundedBar(i * bw + 1, y(c), Math.max(1, bw - 2), ph - y(c), 3)}
                className={`bar series-${slot}${removed(i) ? ' faded' : ''}${hover === i ? ' hot' : ''}`} />
            ))}
            <line className="baseline" x2={pw} y1={ph} y2={ph} />
            {xTicks(s.overflow_from).map((w) => (
              <text key={w} className="tick" x={(w / s.bin_width) * bw + (w === s.overflow_from ? bw / 2 : 0)}
                y={ph + 16} textAnchor="middle">{w === s.overflow_from ? `${w}+` : w}</text>
            ))}
            {s.counts.map((_, i) => (
              <rect key={i} className="hit" x={i * bw} y={0} width={bw} height={ph}
                onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} />
            ))}
          </g>
        </svg>
        {hover !== null && (
          <div className="tooltip" style={{ left: M.left + (hover + 0.5) * bw, top: M.top + y(s.counts[hover]) }}>
            <strong>{binLabel(s, hover, unit)}</strong>
            <span>{fmtInt(s.counts[hover])} {countLabel} · {fmtPct(s.counts[hover] / Math.max(1, total))}</span>
            {removed(hover) && <span className="muted">{cutoffLabel ?? 'removed by the length filter'}</span>}
          </div>
        )}
      </div>
    </figure>
  )
}

export function Histograms({ title, help, data }: { title: string; help: string | null; data: Record<string, unknown> }) {
  const series = data.series as Series[]
  const cutoff = (data.cutoff as number | null | undefined) ?? null
  const unit = (data.unit as string | undefined) ?? 'words'
  const countLabel = (data.count_label as string | undefined) ?? 'records'
  const cutoffLabel = (data.cutoff_label as string | undefined) ?? null
  const ref = useRef<HTMLDivElement>(null)
  const width = useElementWidth(ref)
  const cols = width >= 640 && series.length > 1 ? 2 : 1
  const each = Math.floor((width - (cols - 1) * 24) / cols)
  const yMax = Math.max(...series.flatMap((s) => s.counts)) * 1.05

  const table = (
    <table className="data-table">
      <thead><tr><th>Length</th>{series.map((s) => <th key={s.key} className="num">{s.label}</th>)}</tr></thead>
      <tbody>
        {series[0].counts.map((_, i) => (
          <tr key={i}><td>{binLabel(series[0], i, unit)}</td>
            {series.map((s) => <td key={s.key} className="num">{fmtInt(s.counts[i])}</td>)}</tr>
        ))}
      </tbody>
    </table>
  )

  return (
    <ChartFrame title={title} help={help} table={table}>
      <div ref={ref} className="multiples" style={{ gridTemplateColumns: `repeat(${cols}, 1fr)` }}>
        {series.map((s, i) => <Histogram key={s.key} s={s} slot={i + 1} yMax={yMax} cutoff={cutoff} cutoffLabel={cutoffLabel} width={each}
          unit={unit} countLabel={countLabel} series1={series.length === 1} />)}
      </div>
    </ChartFrame>
  )
}

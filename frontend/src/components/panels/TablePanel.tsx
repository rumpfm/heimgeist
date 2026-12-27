import { Help } from '../../help'
import { fmtInt } from '../../charts/util'

interface Column { key: string; label: string; numeric: boolean }

function show(v: unknown): string {
  if (v == null) return '–'
  if (typeof v === 'number') return Number.isInteger(v) ? fmtInt(v) : v.toLocaleString('en-US', { maximumFractionDigits: 2 })
  return String(v)
}

/** A plain table from the backend: columns plus rows; rows with `highlight` are emphasised. */
export function TablePanel({ title, help, data }: { title: string; help: string | null; data: Record<string, unknown> }) {
  const columns = data.columns as Column[]
  const rows = data.rows as Record<string, unknown>[]
  return (
    <section className="card panel">
      <header className="panel-header"><h3>{title}<Help title={title} text={help} /></h3></header>
      <div className="table-scroll">
        <table className="data-table stack">
          <thead><tr>{columns.map((c) => <th key={c.key} className={c.numeric ? 'num' : ''}>{c.label}</th>)}</tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i} className={r.highlight ? 'highlight' : ''}>
                {columns.map((c) => <td key={c.key} className={c.numeric ? 'num' : ''} data-label={c.label}>{show(r[c.key])}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {typeof data.note === 'string' && <p className="muted small">{data.note}</p>}
    </section>
  )
}

import { Help } from '../../help'
import { useState } from 'react'
import { fmtInt, fmtPct } from '../../charts/util'

interface StageData {
  key: string
  label: string
  help: string
  removed: number
  remaining: number
  examples: string[][]
}

export function Funnel({ title, help, data }: { title: string; help: string | null; data: Record<string, unknown> }) {
  const start = data.start as number
  const stages = data.stages as StageData[]
  const columns = (data.columns as string[] | undefined) ?? []
  const notes = (data.notes as string[] | undefined) ?? []
  const [open, setOpen] = useState<string | null>(null)
  const maxRemoved = Math.max(1, ...stages.map((s) => s.removed))
  const final = stages.length ? stages[stages.length - 1].remaining : start

  return (
    <section className="card panel">
      <header className="panel-header"><h3>{title}<Help title={title} text={help} /></h3></header>
      <table className="funnel">
        <thead>
          <tr><th>Filter</th><th className="num">Removed</th><th aria-hidden /><th className="num">Remaining</th></tr>
        </thead>
        <tbody>
          <tr className="funnel-start"><td>Before cleaning</td><td /><td /><td className="num">{fmtInt(start)}</td></tr>
          {stages.map((s) => {
            const expandable = s.examples.length > 0
            const isOpen = open === s.key
            return [
              <tr key={s.key} className={expandable ? 'clickable' : ''}
                onClick={() => expandable && setOpen(isOpen ? null : s.key)}>
                <td>
                  {expandable ? (
                    <button type="button" className="link" aria-expanded={isOpen}>
                      {isOpen ? '▾' : '▸'} {s.label}
                    </button>
                  ) : <span className="no-examples">{s.label}</span>}
                  {isOpen && <div className="stage-help">{s.help}</div>}
                </td>
                <td className="num removed">{s.removed ? `−${fmtInt(s.removed)}` : '0'}</td>
                <td className="minibar-cell" aria-hidden>
                  <span className="minibar" style={{ width: `${(s.removed / maxRemoved) * 100}%` }} />
                  <span className="muted small">{s.removed ? fmtPct(s.removed / start, 2) : ''}</span>
                </td>
                <td className="num">{fmtInt(s.remaining)}</td>
              </tr>,
              isOpen && (
                <tr key={`${s.key}-ex`} className="examples-row">
                  <td colSpan={4}>
                    <p className="muted small">{s.examples.length} random examples of what was removed:</p>
                    <table className="data-table examples">
                      {columns.length > 1 && <thead><tr>{columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>}
                      <tbody>
                        {s.examples.map((ex, i) => (
                          <tr key={i}>
                            {ex.map((v, j) => <td key={j}>{v || <em className="muted">(empty)</em>}</td>)}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </td>
                </tr>
              ),
            ]
          })}
          <tr className="funnel-end"><td>After cleaning</td><td className="num removed">{start - final ? `−${fmtInt(start - final)}` : '0'}</td>
            <td className="muted small">{fmtPct((start - final) / Math.max(1, start), 1)} removed</td><td className="num">{fmtInt(final)}</td></tr>
        </tbody>
      </table>
      {notes.length > 0 && <ul className="facts">{notes.map((n) => <li key={n}>{n}</li>)}</ul>}
    </section>
  )
}

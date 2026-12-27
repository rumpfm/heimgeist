import { Help } from '../../help'
import { useState, type ReactNode } from 'react'

/** Card around a chart with a title, explanation and a chart/table switch (every chart has a table view). */
export function ChartFrame({ title, help, table, children }: {
  title: string
  help?: string | null
  table?: ReactNode
  children: ReactNode
}) {
  const [asTable, setAsTable] = useState(false)
  return (
    <section className="card panel">
      <header className="panel-header">
        <h3>{title}<Help title={title} text={help} /></h3>
        {table && (
          <div className="segmented" role="group" aria-label="View">
            <button type="button" className={asTable ? '' : 'on'} onClick={() => setAsTable(false)}>Chart</button>
            <button type="button" className={asTable ? 'on' : ''} onClick={() => setAsTable(true)}>Table</button>
          </div>
        )}
      </header>
      {/* The chart stays in place (only hidden) under the table: both views have the same size, and the chart
          keeps measuring its real width. */}
      <div className="chart-body">
        <div className={asTable ? 'chart-hidden' : undefined} aria-hidden={asTable || undefined}>{children}</div>
        {asTable && <div className="chart-table">{table}</div>}
      </div>
    </section>
  )
}

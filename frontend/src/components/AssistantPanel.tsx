import { useContext, useEffect, useRef } from 'react'
import { Help } from '../help'
import { HelpContext } from '../helpContext'
import { RichText } from './RichText'
import type { Finding, Metric, Option, Recommendation, StepInfo, Values } from '../api'
import { formatMetric, humanize } from '../format'

const LEVEL_LABEL = { error: 'Problem', warning: 'Warning', info: 'Note', tip: 'Tip' } as const
const LEVEL_ORDER = { error: 0, warning: 1, info: 2, tip: 3 } as const

export function AssistantPanel({ step, findings, recommendations, metrics, options = {}, onApply, busy }: {
  step: StepInfo
  findings: Finding[]
  recommendations: Recommendation[]
  metrics: Metric[]
  options?: Record<string, Option[]> // a value is named as in its field's choices
  onApply: (patch: Values) => void
  busy: boolean
}) {
  const props = step.config_schema?.properties ?? {}
  const label = (p: string) => props[p]?.title ?? p
  const valueLabel = (p: string, v: unknown) => options[p]?.find((o) => o.value === v)?.label ?? humanize(v)
  const sorted = [...findings].sort((a, b) => LEVEL_ORDER[a.level] - LEVEL_ORDER[b.level])
  const [headline, ...details] = metrics
  const { topic, show } = useContext(HelpContext)
  const panel = useRef<HTMLElement>(null)
  useEffect(() => { if (topic) panel.current?.scrollTo({ top: 0, behavior: 'smooth' }) }, [topic])

  return (
    <aside ref={panel} className={`assistant${busy ? ' busy' : ''}`} aria-live="polite">
      {topic && (
        <section className="card explanation">
          <header>
            <h3>{topic.title}</h3>
            <button type="button" className="link small" onClick={() => show(null)}>Close</button>
          </header>
          <RichText text={topic.text} />
        </section>
      )}
      {headline && (
        <section className="card metrics">
          <h3>At a glance</h3>
          <div className="headline">
            <span className="headline-value">{formatMetric(headline)}</span>
            <span className="headline-label">{headline.label}<Help title={headline.label} text={headline.help} /></span>
            {headline.formula && <span className="metric-formula">{headline.formula}</span>}
          </div>
          <dl>
            {details.map((m) => (
              <div key={m.key}>
                <dt>{m.label}<Help title={m.label} text={m.help} /></dt>
                <dd>{formatMetric(m)}</dd>
                {m.formula && <dd className="metric-formula">{m.formula}</dd>}
              </div>
            ))}
          </dl>
        </section>
      )}

      <section className="card">
        <h3>Assistant</h3>
        {sorted.length === 0 && recommendations.length === 0 && (
          <p className="muted">These settings look good. Every change is checked right away.</p>
        )}
        <ul className="findings">
          {sorted.map((f, i) => (
            <li key={i} className={`finding finding-${f.level}`}>
              <span className="badge">{LEVEL_LABEL[f.level]}</span>
              <p>{f.message}</p>
              {f.fix && (
                <button type="button" className="small" onClick={() => onApply(f.fix!)}>
                  Fix: {Object.entries(f.fix).map(([k, v]) => `${label(k)}: ${valueLabel(k, v)}`).join(', ')}
                </button>
              )}
            </li>
          ))}
        </ul>
        {recommendations.length > 0 && (
          <>
            <h4>Suggestions</h4>
            <ul className="findings">
              {recommendations.map((r) => (
                <li key={r.param} className="finding finding-suggestion">
                  <p><strong>{label(r.param)}: {valueLabel(r.param, r.value)}</strong>. {r.reason}</p>
                  <button type="button" className="small" onClick={() => onApply({ [r.param]: r.value })}>Apply</button>
                </li>
              ))}
            </ul>
          </>
        )}
      </section>
    </aside>
  )
}

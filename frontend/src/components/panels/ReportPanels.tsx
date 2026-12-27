import { TokenWindows } from './TokenWindows'
import { StartFrom, type StartPoint } from './StartFrom'
import { Help } from '../../help'
import { useState } from 'react'
import type { Panel } from '../../api'
import { fmtInt } from '../../charts/util'
import { ArchitectureDiagram } from './ArchitectureDiagram'
import { Funnel } from './Funnel'
import { Histograms } from './Histograms'
import { Learned } from './Learned'
import { LossCurve } from './LossCurve'
import { Playground } from './Playground'
import { TablePanel } from './TablePanel'
import { RecordsBrowser } from './RecordsBrowser'

interface KeySeries { key: string; label: string }

function MetricsPanel({ title, help, data }: { title: string; help: string | null; data: Record<string, unknown> }) {
  const items = data.items as { label: string; value: number | string; formula?: string }[]
  return (
    <section className="card panel">
      <header className="panel-header"><h3>{title}<Help title={title} text={help} /></h3></header>
      <div className="tiles">
        {items.map((m) => (
          <div key={m.label} className="tile">
            <span className="tile-value">{typeof m.value === 'number' ? m.value.toLocaleString('en-US') : m.value}</span>
            <span className="tile-label">{m.label}</span>
            {m.formula && <span className="metric-formula">{m.formula}</span>}
          </div>
        ))}
      </div>
      {typeof data.note === 'string' && <p className="muted small">{data.note}</p>}
    </section>
  )
}

function TopWords({ title, help, data }: { title: string; help: string | null; data: Record<string, unknown> }) {
  const series = data.series as (KeySeries & { words: [string, number][] })[]
  return (
    <section className="card panel">
      <header className="panel-header"><h3>{title}<Help title={title} text={help} /></h3></header>
      <div className="columns">
        {series.map((s, i) => {
          const max = s.words[0]?.[1] ?? 1
          return (
            <div key={s.key}>
              <h4 className="column-title"><span className={`swatch series-${i + 1}`} />{s.label}</h4>
              <ol className="word-bars">
                {s.words.slice(0, 15).map(([w, c]) => (
                  <li key={w}>
                    <span className="word">{w}</span>
                    <span className="bar-track"><span className={`hbar series-${i + 1}`} style={{ width: `${(c / max) * 100}%` }} /></span>
                    <span className="num muted">{fmtInt(c)}</span>
                  </li>
                ))}
              </ol>
            </div>
          )
        })}
      </div>
    </section>
  )
}

const RARE = 10
const VISIBLE_CHARS = 90

function charName(c: string): string {
  const cp = c.codePointAt(0) ?? 0
  return `U+${cp.toString(16).toUpperCase().padStart(4, '0')}`
}

function Chars({ title, help, data }: { title: string; help: string | null; data: Record<string, unknown> }) {
  const series = data.series as (KeySeries & { chars: [string, number][] })[]
  const [all, setAll] = useState(false)
  return (
    <section className="card panel">
      <header className="panel-header"><h3>{title}<Help title={title} text={help} /></h3></header>
      <div className="columns">
        {series.map((s, i) => {
          const rare = s.chars.filter(([, n]) => n < RARE).length
          const shown = all ? s.chars : s.chars.slice(0, VISIBLE_CHARS)
          return (
            <div key={s.key}>
              <h4 className="column-title"><span className={`swatch series-${i + 1}`} />{s.label}</h4>
              <p className="muted small">{s.chars.length} distinct characters, {rare} of them appear fewer than {RARE} times (dashed).</p>
              <div className="chips">
                {shown.map(([c, n]) => (
                  <span key={c} className={`chip${n < RARE ? ' rare' : ''}`} title={`${charName(c)} · ${fmtInt(n)}×`}>
                    {/\s|\p{C}/u.test(c) ? charName(c) : c}
                  </span>
                ))}
              </div>
            </div>
          )
        })}
      </div>
      {series.some((s) => s.chars.length > VISIBLE_CHARS) && (
        <button type="button" className="link" onClick={() => setAll(!all)}>{all ? 'Show fewer' : 'Show all characters'}</button>
      )}
    </section>
  )
}

function Note({ title, data }: { title: string; data: Record<string, unknown> }) {
  return (
    <section className="card panel note">
      <h3>{title}</h3>
      {(data.text as string).split('\n\n').map((t, i) => <p key={i}>{t}</p>)}
      {typeof data.license === 'string' && <p className="muted small">License: {data.license}</p>}
      {typeof data.url === 'string' && (
        <p className="small"><a href={data.url} target="_blank" rel="noreferrer">{data.url}</a></p>
      )}
    </section>
  )
}

const SAMPLES_SHOWN = 4

/** Text written by the model: a prompt from the data and what the model made of it. */
function Samples({ title, help, data }: { title: string; help: string | null; data: Record<string, unknown> }) {
  const all = data.samples as { prompt: string; continuation: string; label?: string }[]
  const [showAll, setShowAll] = useState(false)
  const samples = showAll ? all : all.slice(0, SAMPLES_SHOWN)
  return (
    <section className="card panel">
      <header className="panel-header"><h3>{title}<Help title={title} text={help} /></h3></header>
      {samples.map((s, i) => (
        <div key={i} className={`sample-row${s.label ? ' labelled' : ''}`}>
          {s.label && <span className="sample-label muted small">{s.label}</span>}
          <p className="sample">
            <span className="sample-prompt">{s.prompt}</span>
            <span className="sample-continuation">{s.continuation}</span>
          </p>
        </div>
      ))}
      {all.length > SAMPLES_SHOWN && (
        <button type="button" className="link" onClick={() => setShowAll((v) => !v)}>
          {showAll ? 'Show only the latest' : `Show all ${all.length}`}
        </button>
      )}
      <p className="muted small"><span className="sample-prompt">Prompt from your data</span> · written by the model</p>
    </section>
  )
}

/** Panels for the curious, folded away until opened. */
function Group({ title, help, data, projectId, stepId }: {
  title: string; help: string | null; data: Record<string, unknown>; projectId: string; stepId: string
}) {
  const [open, setOpen] = useState(false)
  return (
    <details className="panel-group" open={open} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary><h3>{title}<Help title={title} text={help} /></h3></summary>
      {open && <ReportPanels panels={data.panels as Panel[]} projectId={projectId} stepId={stepId} />}
    </details>
  )
}

export function ReportPanels({ panels, projectId, stepId }: { panels: Panel[]; projectId: string; stepId: string }) {
  return (
    <div className="report">
      {panels.map((p, i) => {
        const key = `${p.type}-${i}`
        switch (p.type) {
          case 'metrics': return <MetricsPanel key={key} title={p.title} help={p.help} data={p.data} />
          case 'funnel': return <Funnel key={key} title={p.title} help={p.help} data={p.data} />
          case 'histograms': return <Histograms key={key} title={p.title} help={p.help} data={p.data} />
          case 'top_words': return <TopWords key={key} title={p.title} help={p.help} data={p.data} />
          case 'chars': return <Chars key={key} title={p.title} help={p.help} data={p.data} />
          case 'records': return <RecordsBrowser key={key} projectId={projectId} stepId={stepId} title={p.title} data={p.data} />
          case 'playground': return <Playground key={key} projectId={projectId} stepId={stepId} title={p.title} help={p.help} data={p.data} />
          case 'table': return <TablePanel key={key} title={p.title} help={p.help} data={p.data} />
          case 'learned': return <Learned key={key} title={p.title} help={p.help} data={p.data} />
          case 'note': return <Note key={key} title={p.title} data={p.data} />
          case 'loss_curve': return <LossCurve key={key} title={p.title} help={p.help} data={p.data} />
          case 'architecture': return <ArchitectureDiagram key={key} title={p.title} help={p.help} data={p.data} />
          case 'group': return <Group key={key} title={p.title} help={p.help} data={p.data} projectId={projectId} stepId={stepId} />
          case 'samples': return <Samples key={key} title={p.title} help={p.help} data={p.data} />
          case 'start_from': return <StartFrom key={key} data={p.data as unknown as StartPoint} />
          case 'token_windows': return <TokenWindows key={key} title={p.title} help={p.help} data={p.data} />
          default: return null
        }
      })}
    </div>
  )
}

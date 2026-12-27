// Where the model's parameters are: each part with its share of the model, and inside each part every weight
// matrix and vector with its dimensions named (vocabulary, d_model, d_ff, heads × head size, …).

import { Fragment, useState } from 'react'
import { Help } from '../../help'
import { Breakable } from '../Breakable'
import { ChevronRight } from '../icons'

interface Dim { size: number; label: string }
interface Weight { name: string; shape: string; params: number; times: number; total: number; role: string; share: number; dims: Dim[] }
interface Group { name: string; detail: string; params: number; share: number; weights: Weight[] }

const int = (n: number) => n.toLocaleString('en-US')
const pct = (x: number) => (x === 0 ? '0%' : x < 0.001 ? '<0.1%' : `${(x * 100).toFixed(1)}%`)

function Shape({ dims }: { dims: Dim[] }) {
  return (
    <span className="p-shape">
      {dims.map((d, i) => (
        <Fragment key={i}>
          {i > 0 && <span className="p-times">×</span>}
          <span className="p-dim"><span className="p-dim-size">{int(d.size)}</span><span className="p-dim-label">{d.label}</span></span>
        </Fragment>
      ))}
    </span>
  )
}

export function ParametersPanel({ title, help, data }: { title: string; help: string | null; data: Record<string, unknown> }) {
  const groups = data.groups as Group[]
  const total = data.total as number
  const layers = data.layers as number
  const [open, setOpen] = useState<Set<string>>(new Set())
  const all = groups.filter((g) => g.weights.length).every((g) => open.has(g.name))
  const toggle = (name: string) => setOpen((o) => { const n = new Set(o); if (n.has(name)) n.delete(name); else n.add(name); return n })

  return (
    <section className="card panel params-panel">
      <header className="panel-header">
        <h3>{title}<Help title={title} text={help} /></h3>
        <button type="button" className="link small" onClick={() => setOpen(all ? new Set() : new Set(groups.map((g) => g.name)))}>
          {all ? 'Close all' : 'Open all'}
        </button>
      </header>
      <div className="table-scroll">
        <table className="data-table params-table">
          <thead>
            <tr><th>Part</th><th className="num">Parameters</th><th className="p-share-col">Share of the model</th></tr>
          </thead>
          <tbody>
            {groups.map((g) => {
              const expanded = open.has(g.name)
              const can = g.weights.length > 0
              return (
                <Fragment key={g.name}>
                  <tr className={`p-group${can ? ' can-open' : ''}${expanded ? ' open' : ''}`} onClick={() => can && toggle(g.name)}>
                    <td>
                      <button type="button" className="p-toggle" disabled={!can} aria-expanded={expanded}
                        onClick={(e) => { e.stopPropagation(); toggle(g.name) }}>
                        {can && <ChevronRight size={13} className={`chevron${expanded ? ' open' : ''}`} />}
                        <strong>{g.name}</strong>
                        {!can && <span className="muted small">· {g.detail}</span>}
                        {can && !expanded && <span className="muted small p-count">· {g.weights.length} weight{g.weights.length === 1 ? '' : 's'}</span>}
                      </button>
                    </td>
                    <td className="num">{int(g.params)}</td>
                    <td className="p-share-col">
                      <span className="p-bar"><span style={{ width: `${Math.max(g.share > 0 ? 0.5 : 0, g.share * 100)}%` }} /></span>
                      <span className="p-pct">{pct(g.share)}</span>
                    </td>
                  </tr>
                  {expanded && (
                    <tr className="p-detail">
                      <td colSpan={3}>
                        <table className="data-table p-weights stack">
                          <thead>
                            <tr><th>Weight</th><th title="As PyTorch stores a weight: outputs × inputs">Shape</th><th className="num">Numbers</th>
                              <th className="num">×</th><th className="num">In all</th><th className="num">Share</th><th>What it does</th></tr>
                          </thead>
                          <tbody>
                            {g.weights.map((w) => (
                              <tr key={w.name}>
                                <td className="mono p-name"><Breakable text={w.name} /></td>
                                <td data-label="Shape"><Shape dims={w.dims} /></td>
                                <td className="num" data-label="Numbers">{int(w.params)}</td>
                                <td className="num" data-label="×">{w.times > 1 ? `${w.times} blocks` : 'once'}</td>
                                <td className="num" data-label="In all">{int(w.total)}</td>
                                <td className="num muted" data-label="Share">{pct(w.share)}</td>
                                <td className="p-role" data-label="What it does">{w.role}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </td>
                    </tr>
                  )}
                </Fragment>
              )
            })}
            <tr className="highlight"><td><strong>Total</strong></td><td className="num">{int(total)}</td><td className="p-share-col"><span className="p-pct">100%</span></td></tr>
          </tbody>
        </table>
      </div>
      <p className="muted small">Open a part to see its weights. block.… stands for each of the {layers} blocks: they have
        the same shapes, each with its own values.</p>
    </section>
  )
}

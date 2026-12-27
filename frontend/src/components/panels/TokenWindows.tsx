import { useState } from 'react'
import { Help } from '../../help'

/** A token of a window: its text, whether the model learns it (1) or only reads it (0), whether it is special. */
type Token = [string, number, number]
interface Window { tokens: Token[]; learned: number; total: number }

/** Real training windows, token by token: learned tokens highlighted, read-only tokens grey, special tokens boxed. */
export function TokenWindows({ title, help, data }: { title: string; help: string | null; data: Record<string, unknown> }) {
  const windows = data.windows as Window[]
  const [index, setIndex] = useState(0)
  const [boundaries, setBoundaries] = useState(false)
  const w = windows[Math.min(index, windows.length - 1)]
  const learnedLabel = typeof data.learned_label === 'string' ? data.learned_label : 'learned'
  return (
    <section className="card panel">
      <header className="panel-header">
        <h3>{title}<Help title={title} text={help} /></h3>
        {windows.length > 1 && (
          <div className="segmented" role="group" aria-label="Which window">
            {windows.map((_, i) => (
              <button key={i} type="button" className={i === index ? 'on' : ''} onClick={() => setIndex(i)}>
                Window {i + 1}
              </button>
            ))}
          </div>
        )}
      </header>
      <p className="small window-legend">
        <span><mark className="tw-learned">{learnedLabel}</mark> {w.learned.toLocaleString()}</span>
        <span><span className="tw-read">only read</span> {(w.total - w.learned).toLocaleString()}</span>
        <span><span className="tw-special">special</span> one token</span>
        <label className="muted">
          <input type="checkbox" checked={boundaries} onChange={(e) => setBoundaries(e.target.checked)} /> Show where tokens split
        </label>
      </p>
      <pre className={`token-window${boundaries ? ' bounded' : ''}`} tabIndex={0}>
        {w.tokens.map(([text, learned, special], i) => (
          <span key={i} className={`${learned ? 'tw-learned' : 'tw-read'}${special ? ' tw-special' : ''}`}>{text}</span>
        ))}
      </pre>
      <p className="muted small">
        {typeof data.caption === 'string' ? data.caption : <>
          {w.total.toLocaleString()} tokens, cut the way training cuts them.{' '}
          {data.whole
            ? 'Taken from the training text as training reads it.'
            : 'Taken from the first records of the training text; training turns all of it into tokens when it starts.'}
        </>}
      </p>
    </section>
  )
}

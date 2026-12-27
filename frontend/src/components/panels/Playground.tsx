import { Help } from '../../help'
import { useEffect, useState } from 'react'
import { api } from '../../api'
import { fmtInt } from '../../charts/util'

interface FieldInfo { key: string; label: string; tokenizer: string }
interface Token { id: number; text: string; unk: boolean }
interface Encoded { tokens: Token[]; n_chars: number; n_pieces: number; roundtrip: boolean; decoded: string }

/** Live tokenisation of any text with the trained tokenizer. */
export function Playground({ projectId, stepId, title, help, data }: {
  projectId: string; stepId: string; title: string; help: string | null; data: Record<string, unknown>
}) {
  const fields = data.fields as FieldInfo[]
  const example = (data.example as Record<string, string>) ?? {}
  const [field, setField] = useState(fields[0])
  const [text, setText] = useState(example[fields[0].key] ?? '')
  const [result, setResult] = useState<Encoded | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [showIds, setShowIds] = useState(false)
  const [seed, setSeed] = useState(1)

  useEffect(() => {
    const ctrl = new AbortController()
    const t = window.setTimeout(() => {
      api.query<Encoded>(projectId, stepId, 'encode', { text, tokenizer: field.tokenizer }, ctrl.signal).then(
        (r) => { setResult(r); setError(null) },
        (e: Error) => e.name !== 'AbortError' && setError(e.message),
      )
    }, 200)
    return () => { window.clearTimeout(t); ctrl.abort() }
  }, [projectId, stepId, text, field])

  function randomExample() {
    const next = seed + 1
    setSeed(next)
    api.query<{ record: Record<string, string> }>(projectId, stepId, 'example', { seed: next }).then(
      (r) => setText(r.record[field.key] ?? ''),
      (e: Error) => setError(e.message),
    )
  }

  const n = result?.tokens.length ?? 0
  return (
    <section className="card panel playground">
      <header className="panel-header">
        <h3>{title}<Help title={title} text={help} /></h3>
        {fields.length > 1 && (
          <div className="segmented" role="group" aria-label="Text">
            {fields.map((f) => (
              <button key={f.key} type="button" className={f.key === field.key ? 'on' : ''}
                onClick={() => { setField(f); setText(example[f.key] ?? text) }}>{f.label}</button>
            ))}
          </div>
        )}
      </header>
      <textarea value={text} onChange={(e) => setText(e.target.value)} rows={3} aria-label="Text to tokenize"
        placeholder="Type something…" />
      <div className="playground-bar">
        <button type="button" className="small" onClick={randomExample}>Random validation example</button>
        <label className="switch small">
          <input type="checkbox" checked={showIds} onChange={(e) => setShowIds(e.target.checked)} /> Show ids
        </label>
        {result && (
          <span className="muted small">
            {fmtInt(n)} tokens · {fmtInt(result.n_pieces)} words and symbols · {fmtInt(result.n_chars)} characters
            {result.n_pieces > 0 && <> · {(n / result.n_pieces).toFixed(2)} tokens per word or symbol</>}
          </span>
        )}
      </div>
      {error && <div className="banner banner-error">{error}</div>}
      <div className="token-strip" aria-live="polite">
        {result?.tokens.map((t, i) => (
          <span key={i} className={`token${t.unk ? ' unk' : ''}${i % 2 ? ' alt' : ''}`} title={`id ${t.id}`}>
            {showIds ? t.id : t.text}
          </span>
        ))}
        {result && n === 0 && <span className="muted small">No tokens.</span>}
      </div>
      {result && !result.roundtrip && (
        <p className="small muted">
          Decoding the ids gives <q>{result.decoded}</q>: not exactly your text, because of
          {result.tokens.some((t) => t.unk) ? ' unknown tokens' : ' normalisation (e.g. lowercasing)'}.
        </p>
      )}
    </section>
  )
}

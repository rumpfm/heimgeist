// Actual JSON as it is written, coloured the same way everywhere in the app: keys, strings (with their escapes
// such as \n), numbers, true/false/null and punctuation. Tolerates a cut-off line (an unfinished string).

import { isValue, jsonSpans, layoutJson, type JsonKind, type MarkedPiece } from '../json'

const cls = (k: JsonKind) => (k === 'w' ? undefined : `json-${k}`)

/** One piece of JSON text, coloured. */
export function JsonText({ text }: { text: string }) {
  return <>{jsonSpans(text).map((s, i) => <span key={i} className={cls(s.kind)}>{text.slice(s.start, s.end)}</span>)}</>
}

/** Marked JSON shown as code: laid out one key per line with line numbers. Marked text gets a soft tint of its
 *  mark exactly where it is, and a bar in the gutter of its lines; values outside every mark are dimmed. */
export function JsonCode({ pieces, label }: { pieces: MarkedPiece[]; label?: string }) {
  const lines = layoutJson(pieces)
  const anyMark = pieces.some((p) => p.mark)
  return (
    <div className="json-code" role="figure" aria-label={label}>
      {lines.map((line, n) => {
        const mark = line.find((t) => t.mark && t.text.trim())?.mark
        return (
          <div key={n} className="jc-line">
            <span className={`jc-gutter${mark ? ` jc-bar-${mark}` : ''}`} aria-hidden>{n + 1}</span>
            <span className="jc-text">
              {line.map((t, i) => {
                if (t.kind === 'gap') return <span key={i} className="json-gap">{t.text}</span>
                const value = isValue(t)
                const classes = [cls(t.kind), t.mark ? `jc-mark jc-${t.mark}` : '', anyMark && !t.mark && value ? 'jc-out' : '']
                return <span key={i} className={classes.filter(Boolean).join(' ') || undefined}>{t.text}</span>
              })}
            </span>
          </div>
        )
      })}
    </div>
  )
}

// Panels of the Dataset step. They stay lean: the explanations are behind the "?" of the fields.

import { CodeBlock } from '../RichText'
import { JsonCode } from '../JsonText'
import { isValue, layoutJson, type MarkedPiece } from '../../json'
import { Help } from '../../help'
import type { Panel } from '../../api'

type Mark = 'learned' | 'read' | 'split' | null
/** A stretch of the line, or characters left out of a long one. */
interface Segment { text?: string; gap?: number; mark: Mark }

/** Whether the line has values that no mark covers (fields training does not use). */
const hasUnused = (pieces: MarkedPiece[]) => pieces.some((p) => p.mark)
  && layoutJson(pieces).some((l) => l.some((t) => !t.mark && isValue(t)))

/** One line of the user's file as written, with what training uses marked. */
export function RecordPreview({ panel }: { panel: Panel }) {
  const d = panel.data as { where: string | null; segments: Segment[] }
  const marks = new Set(d.segments.map((s) => s.mark))
  const pieces = d.segments.map((s) => ({
    text: s.text ?? '', mark: s.mark, gap: s.gap ? ` … ${s.gap.toLocaleString()} characters … ` : undefined,
  }))
  return (
    <div className="line-preview">
      <JsonCode label="One line of the data, as written" pieces={pieces} />
      <p className="mark-legend small">
        {d.where && <span>{d.where}</span>}
        {(['learned', 'read', 'split'] as const).filter((m) => marks.has(m)).map((m) => (
          <span key={m}><span className={`jc-swatch jc-${m}`} />{m}</span>
        ))}
        {hasUnused(pieces) && <span><span className="jc-swatch jc-out-swatch" />not used</span>}
      </p>
    </div>
  )
}

/** The kinds of line Heimgeist reads, and how to name files for a split of your own. */
export function FormatGuide({ panel }: { panel: Panel }) {
  const d = panel.data as { examples: { label: string; code: string }[]; split_files: string[] }
  return (
    <div className="format-example">
      <h4>{panel.title}<Help title="Your files" text={panel.help} /></h4>
      <CodeBlock code={d.examples.map((e) => e.code).join('\n')} />
      <p className="muted small">Own validation and test set: {d.split_files.map((f, i) => (
        <span key={f}>{i > 0 && ', '}<code>{f}</code></span>))}</p>
    </div>
  )
}

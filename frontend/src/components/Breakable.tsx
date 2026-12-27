import { Fragment } from 'react'

/** A long name (block.attn.q.weight, a/path/file.jsonl) that may wrap after its dots, slashes and underscores
 *  instead of inside a word, so a table cell can be narrow and stay readable. */
export function Breakable({ text }: { text: string }) {
  const parts = text.split(/(?<=[./_])/)
  return <>{parts.map((p, i) => <Fragment key={i}>{i > 0 && <wbr />}{p}</Fragment>)}</>
}

// The small markup used in explanations: "## " headings, "- " and "1. " lists, ``` code blocks, `code`, **bold**
// and paragraphs.

import type { ReactNode } from 'react'
import { looksLikeJson } from '../json'
import { JsonText } from './JsonText'

/** A block that is JSON throughout (an object over several lines, or JSON Lines). */
const JSON_LINE = /^\s*([[\]{}"]|-?\d|true|false|null|…)/
const allJson = (lines: string[]) => lines.some((l) => /^\s*[[{]/.test(l)) && lines.every((l) => !l.trim() || JSON_LINE.test(l))

/** Code with one box row per line, so a long line that wraps is still visibly one line (indented). Lines of
 *  JSON are coloured as JSON everywhere in the app. */
export function CodeBlock({ code }: { code: string }) {
  const lines = code.split('\n')
  const json = allJson(lines)
  return (
    <pre className="code-block">
      {lines.map((line, i) => <span key={i}>{!line ? ' ' : json || looksLikeJson(line) ? <JsonText text={line} /> : line}</span>)}
    </pre>
  )
}

/** `code` and **bold** spans inside a line. */
function inline(text: string): ReactNode[] {
  return text.split('`').flatMap((part, i) => (i % 2 ? [<code key={i}>{part}</code>]
    : part.split('**').map((t, j) => (j % 2 ? <strong key={`${i}.${j}`}>{t}</strong> : t))))
}

const NUMBERED = /^\d+\. /

export function RichText({ text }: { text: string }) {
  const out: ReactNode[] = []
  let para: string[] = []
  let items: string[] = []
  let numbered = false
  let code: string[] | null = null
  const flush = () => {
    // Lines of a paragraph are joined: the source wraps them only for readability.
    if (para.length) out.push(<p key={out.length}>{inline(para.join(' '))}</p>)
    if (items.length) {
      const list = items.map((t) => <li key={t}>{inline(t)}</li>)
      out.push(numbered ? <ol key={out.length}>{list}</ol> : <ul key={out.length}>{list}</ul>)
    }
    para = []
    items = []
  }
  for (const line of text.split('\n')) {
    if (line.startsWith('```')) {
      if (code) {
        out.push(<CodeBlock key={out.length} code={code.join('\n')} />)
        code = null
      } else {
        flush()
        code = []
      }
    } else if (code) code.push(line)
    else if (line.startsWith('## ')) {
      flush()
      out.push(<h4 key={out.length}>{line.slice(3)}</h4>)
    } else if (line.startsWith('- ') || NUMBERED.test(line)) {
      const isNumbered = !line.startsWith('- ')
      if (para.length || (items.length && isNumbered !== numbered)) flush()
      numbered = isNumbered
      items.push(line.replace(isNumbered ? NUMBERED : '- ', ''))
    } else if (line.trim() && items.length) items[items.length - 1] += ` ${line.trim()}`
    else if (line.trim()) para.push(line.trim())
    else flush()
  }
  flush()
  return <div className="rich-text">{out}</div>
}

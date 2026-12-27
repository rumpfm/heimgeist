// A model's answer in the chat window, as text with code: ```fenced``` blocks become code blocks (Python with its colours),
// `inline code` is set as code. A block whose closing fence has not been written yet still shows as code.

import { useEffect, useRef, useState, type ReactNode } from 'react'
import { api } from '../api'
import { JsonText } from './JsonText'

export function ChatText({ text }: { text: string }) {
  const parts: ReactNode[] = []
  const fence = /```([\w+#.-]*)[^\S\n]*\n?/g
  let at = 0
  let m: RegExpExecArray | null
  while ((m = fence.exec(text))) {
    if (m.index > at) parts.push(<Prose key={at} text={text.slice(at, m.index)} />)
    const lang = m[1].toLowerCase()
    const close = text.indexOf('```', fence.lastIndex)
    const code = text.slice(fence.lastIndex, close < 0 ? undefined : close).replace(/\n$/, '')
    parts.push(<CodeBlock key={m.index} lang={lang} code={code} />)
    if (close < 0) { at = text.length; break }
    at = close + 3
    fence.lastIndex = at
  }
  if (at < text.length) parts.push(<Prose key={at} text={text.slice(at)} />)
  return <>{parts}</>
}

/** Text with `inline code`. */
function Prose({ text }: { text: string }) {
  const bits = text.replace(/^\n+|\n+$/g, '').split(/(`[^`\n]+`)/g) // code blocks bring their own spacing
  return (
    <span className="rich-prose">
      {bits.map((b, i) => (b.length > 2 && b.startsWith('`') && b.endsWith('`')
        ? <code key={i} className="rich-inline">{b.slice(1, -1)}</code> : b))}
    </span>
  )
}

const PYTHON = new Set(['python', 'py', 'python3', ''])
const JSON_LANGS = new Set(['json', 'jsonl', 'jsonc'])

function CodeBlock({ lang, code }: { lang: string; code: string }) {
  const [copied, setCopied] = useState(false)
  const python = PYTHON.has(lang)
  const run = useRun(code)
  const copy = () => {
    const done = () => { setCopied(true); setTimeout(() => setCopied(false), 1200) }
    if (navigator.clipboard) navigator.clipboard.writeText(code).then(done, () => fallbackCopy(code, done))
    else fallbackCopy(code, done)
  }
  return (
    <div className="rich-code">
      <div className="rich-code-head">
        <span>{lang || (python ? 'python' : 'code')}</span>
        <span className="rich-code-actions">
          {python && <RunButton run={run} />}
          <button type="button" className="link small" onClick={copy}>{copied ? 'Copied' : 'Copy'}</button>
        </span>
      </div>
      <pre><code>{python ? highlightPython(code) : JSON_LANGS.has(lang) ? <JsonText text={code} /> : code}</code></pre>
      {run.state && <RunOutput run={run} />}
    </div>
  )
}

// ==== running a block ===============================================================================

interface RunState { output: string; running: boolean; exit?: number; seconds?: number; cut?: number
  timedOut?: boolean; error?: string; executable?: string }

/** Run the block in a fresh python3 process (nothing is kept between runs); Stop ends the process. */
function useRun(code: string) {
  const [state, setState] = useState<RunState | null>(null)
  const abort = useRef<AbortController | null>(null)
  const runId = useRef<string | null>(null)
  // Stop ends the process on the backend (also when it prints nothing), then stops listening.
  const stop = () => {
    if (runId.current) api.stopPython(runId.current).catch(() => {})
    runId.current = null
    abort.current?.abort()
  }
  useEffect(() => () => {
    if (runId.current) api.stopPython(runId.current).catch(() => {})
    abort.current?.abort()
  }, [])
  const start = () => {
    stop()
    const controller = new AbortController()
    abort.current = controller
    setState({ output: '', running: true })
    api.runPython(code, (item) => {
      if (item.start) { runId.current = String(item.id); setState((s) => s && { ...s, executable: String(item.executable) }) }
      if (typeof item.text === 'string') setState((s) => s && { ...s, output: s.output + item.text })
      if (item.done) setState((s) => s && { ...s, running: false, exit: Number(item.exit_code), seconds: Number(item.seconds),
        cut: Number(item.cut), timedOut: Boolean(item.timed_out) })
    }, controller.signal)
      .catch((e: Error) => setState((s) => s && { ...s, running: false,
        error: e.name === 'AbortError' ? 'Stopped.' : e.message }))
      .finally(() => { if (abort.current === controller) { abort.current = null; runId.current = null } })
  }
  const clear = () => { stop(); setState(null) }
  return { state, start, stop, clear }
}
type Run = ReturnType<typeof useRun>

function RunButton({ run }: { run: Run }) {
  return run.state?.running
    ? <button type="button" className="link small run-stop" onClick={run.stop}>■ Stop</button>
    : <button type="button" className="link small run-go" title="Run in a fresh python3 process" onClick={run.start}>▶ Run</button>
}

function RunOutput({ run }: { run: Run }) {
  const s = run.state!
  const status = s.running ? 'running…' : s.error ? s.error
    : s.timedOut ? `stopped after ${s.seconds} s (time limit)`
      : `${s.exit === 0 ? 'finished' : `exit code ${s.exit}`} · ${s.seconds} s`
  return (
    <div className={`run-output${!s.running && (s.exit || s.error) ? ' failed' : ''}`}>
      <div className="run-output-head">
        <span>Output · {status}</span>
        {!s.running && <button type="button" className="link small" onClick={run.clear}>Clear</button>}
      </div>
      <pre>{s.output || (s.running ? '' : '(no output)')}{s.running && <span className="chat-caret" aria-hidden />}</pre>
      {Boolean(s.cut) && <p className="muted small">{s.cut!.toLocaleString('en-US')} more characters not shown.</p>}
    </div>
  )
}

/** The window's web view may not allow the clipboard API: copy through a hidden text field. */
function fallbackCopy(text: string, done: () => void) {
  const t = document.createElement('textarea')
  t.value = text
  t.style.position = 'fixed'
  t.style.opacity = '0'
  document.body.appendChild(t)
  t.select()
  try { if (document.execCommand('copy')) done() } finally { t.remove() }
}

// ==== Python colours ================================================================================

const KEYWORDS = new Set(('False None True and as assert async await break class continue def del elif else except ' +
  'finally for from global if import in is lambda nonlocal not or pass raise return try while with yield match case').split(' '))
const BUILTINS = new Set(('print len range open str int float list dict set tuple bool type isinstance enumerate zip map ' +
  'filter sorted reversed sum min max abs any all input super object Exception ValueError TypeError KeyError IndexError ' +
  'self cls').split(' '))

// One pass over the code: strings (also triple-quoted and with prefixes), comments, decorators, numbers, names.
const TOKEN = new RegExp([
  String.raw`(?<str>[rRbBuUfF]{0,2}(?:"""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?))`,
  String.raw`(?<comment>#[^\n]*)`,
  String.raw`(?<deco>@[\w.]+)`,
  String.raw`(?<num>\b(?:0[xXoObB][\da-fA-F_]+|\d[\d_]*\.?[\d_]*(?:[eE][+-]?\d+)?j?)\b)`,
  String.raw`(?<name>[A-Za-z_]\w*)`,
].join('|'), 'g')

function highlightPython(code: string): ReactNode[] {
  const out: ReactNode[] = []
  let at = 0, prev = ''
  for (const m of code.matchAll(TOKEN)) {
    const i = m.index ?? 0
    if (i > at) out.push(code.slice(at, i))
    const g = m.groups ?? {}
    const t = m[0]
    let cls: string | null = null
    if (g.str) cls = 'tok-str'
    else if (g.comment) cls = 'tok-comment'
    else if (g.deco) cls = 'tok-deco'
    else if (g.num) cls = 'tok-num'
    else if (g.name) {
      if (prev === 'def' || prev === 'class') cls = 'tok-def'
      else if (KEYWORDS.has(t)) cls = 'tok-kw'
      else if (BUILTINS.has(t)) cls = 'tok-builtin'
      else if (code[i + t.length] === '(') cls = 'tok-call'
      prev = t
    }
    out.push(cls ? <span key={i} className={cls}>{t}</span> : t)
    at = i + t.length
  }
  if (at < code.length) out.push(code.slice(at))
  return out
}

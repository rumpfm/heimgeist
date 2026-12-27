// Reading JSON text for colouring: the spans of keys, strings, escapes, numbers, literals and punctuation.

export type JsonKind = 'k' | 's' | 'e' | 'n' | 'l' | 'p' | 'w' // key, string, escape, number, literal, punctuation, space
interface Span { start: number; end: number; kind: JsonKind }

/** The text cut into coloured spans, in order and without gaps. */
export function jsonSpans(text: string): Span[] {
  const out: Span[] = []
  const push = (start: number, end: number, kind: JsonKind) => { if (end > start) out.push({ start, end, kind }) }
  let i = 0
  const n = text.length
  while (i < n) {
    const c = text[i]
    if (c === '"') {
      const start = i
      const parts: Span[] = []
      let j = i + 1
      let run = start
      while (j < n && text[j] !== '"') {
        if (text[j] === '\\') {
          parts.push({ start: run, end: j, kind: 's' })
          const len = text[j + 1] === 'u' ? 6 : 2
          parts.push({ start: j, end: Math.min(n, j + len), kind: 'e' })
          j += len
          run = j
        } else j++
      }
      j = Math.min(n, j + 1) // the closing quote, if the line is not cut
      parts.push({ start: run, end: j, kind: 's' })
      let k = j
      while (k < n && /\s/.test(text[k])) k++
      const key = text[k] === ':'
      for (const p of parts) push(p.start, p.end, key && p.kind === 's' ? 'k' : p.kind)
      i = j
    } else if (/[-\d]/.test(c)) {
      const m = /^-?\d+(\.\d+)?([eE][+-]?\d+)?/.exec(text.slice(i))
      const len = m ? m[0].length : 1
      push(i, i + len, m ? 'n' : 'p')
      i += len
    } else if (/[a-z]/.test(c)) {
      const m = /^(true|false|null)\b/.exec(text.slice(i))
      const len = m ? m[0].length : 1
      push(i, i + len, m ? 'l' : 'p')
      i += len
    } else if (/\s/.test(c)) {
      let j = i
      while (j < n && /\s/.test(text[j])) j++
      push(i, j, 'w')
      i = j
    } else {
      push(i, i + 1, 'p')
      i += 1
    }
  }
  return out
}

/** Whether a line of text is JSON (an object or an array), so it is shown coloured. */
export const looksLikeJson = (line: string) => /^\s*[[{]/.test(line) && /[\]}]\s*,?\s*$|"\s*$|…\s*$/.test(line)

/** A piece of a marked line: text in order, a mark (e.g. 'learned') or none, or a gap for text left out. */
export interface MarkedPiece { text: string; mark?: string | null; gap?: string }
/** A run of text on one laid-out line: coloured by `kind`, tinted by `mark`; a gap is shown as a note. */
export interface CodeToken { text: string; kind: JsonKind | 'gap'; mark: string | null }

/** Marked JSON laid out as an editor shows it: one key per line, nested values indented by two spaces. The
 *  colours are read from the whole text; every character keeps the mark of the piece it came from. */
export function layoutJson(pieces: MarkedPiece[]): CodeToken[][] {
  const whole = pieces.map((p) => (p.gap ? '' : p.text)).join('')
  const starts = pieces.reduce<number[]>((acc, p, i) => [...acc, acc[i] + (p.gap ? 0 : p.text.length)], [0])
  const spans = jsonSpans(whole)
  const lines: CodeToken[][] = [[]]
  const push = (t: CodeToken) => { if (t.text) lines[lines.length - 1].push(t) }
  const newline = (depth: number) => { lines.push([]); push({ text: '  '.repeat(depth), kind: 'w', mark: null }) }
  let depth = 0
  let shownGaps = 0 // pieces before this index have had their gaps shown
  const gapsUpTo = (offset: number) => {
    for (; shownGaps < pieces.length && starts[shownGaps] <= offset; shownGaps++) {
      const p = pieces[shownGaps]
      if (p.gap) push({ text: p.gap, kind: 'gap', mark: p.mark ?? null })
    }
  }
  // The pieces a span covers, as [from, to, mark].
  const cut = (from: number, to: number): [number, number, string | null][] => {
    const out: [number, number, string | null][] = []
    pieces.forEach((p, i) => {
      if (p.gap) return
      const a = Math.max(from, starts[i])
      const b = Math.min(to, starts[i + 1])
      if (b > a) out.push([a, b, p.mark ?? null])
    })
    return out
  }
  for (let i = 0; i < spans.length; i++) {
    const s = spans[i]
    if (s.kind === 'w') continue // the layout sets the spacing between tokens
    for (const [a, b, mark] of cut(s.start, s.end)) {
      gapsUpTo(a)
      const text = whole.slice(a, b)
      if (s.kind === 'p' && (text === '}' || text === ']')) {
        depth = Math.max(0, depth - 1)
        const prev = spans.slice(0, i).reverse().find((x) => x.kind !== 'w')
        const empty = prev && (whole[prev.start] === '{' || whole[prev.start] === '[')
        if (!empty) newline(depth)
      }
      push({ text, kind: s.kind, mark })
    }
    if (s.kind !== 'p') continue
    const c = whole[s.start]
    const next = spans.slice(i + 1).find((x) => x.kind !== 'w')
    if (c === '{' || c === '[') {
      depth++
      const closes = next && (whole[next.start] === '}' || whole[next.start] === ']')
      if (!closes) newline(depth)
    } else if (c === ',') newline(depth)
    else if (c === ':') push({ text: ' ', kind: 'w', mark: null })
  }
  gapsUpTo(whole.length)
  return lines.filter((l) => l.some((t) => t.text.trim()))
}

/** A value's text (not a key, punctuation or the bare quotes around a marked value). */
export const isValue = (t: CodeToken) => ['s', 'e', 'n', 'l'].includes(t.kind) && /[^"]/.test(t.text)

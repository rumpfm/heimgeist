import type { Metric } from './api'

export function humanize(v: unknown): string {
  if (typeof v === 'number') return v.toLocaleString('en-US')
  if (typeof v !== 'string') return String(v)
  const known: Record<string, string> = {
    bpe: 'BPE', byte_bpe: 'Byte-level BPE', wordpiece: 'WordPiece', relu: 'ReLU', gelu: 'GELU',
    swiglu: 'SwiGLU', layernorm: 'LayerNorm', rmsnorm: 'RMSNorm', rope: 'RoPE (rotary)', alibi: 'ALiBi',
    nfc: 'NFC', nfkc: 'NFKC', char: 'Characters', word: 'Words', unigram: 'Unigram', catalog: 'Example dataset', upload: 'My own files', auto: 'Automatic',
    jsonl: 'JSON Lines (.jsonl)',
    lines: 'One record per line', paragraphs: 'One record per paragraph', document: 'The whole file is one text',
    ffill: 'Repeat last value', drop: 'Drop rows', interpolate: 'Interpolate', tab: 'Tab',
    provided: 'Provided with the data', random: 'Random', chronological: 'Chronological',
  }
  if (known[v]) return known[v]
  const s = v.replace(/_/g, ' ')
  return s.charAt(0).toUpperCase() + s.slice(1)
}

export function formatMetric(m: Metric): string {
  if (typeof m.value === 'string') return m.value
  if (m.unit) return `${m.value.toLocaleString()} ${m.unit}`
  const v = m.value
  if (Math.abs(v) >= 1e9) return `${(v / 1e9).toFixed(2)} B`
  if (Math.abs(v) >= 1e6) return `${(v / 1e6).toFixed(1)} M`
  if (Math.abs(v) >= 1e4) return `${(v / 1e3).toFixed(1)} k`
  return v.toLocaleString()
}

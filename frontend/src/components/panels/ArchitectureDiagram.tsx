import { Help } from '../../help'
import type { ReactNode } from 'react'

interface ModelConfig {
  vocab_size: number
  d_model: number
  n_layers: number
  n_heads: number
  d_ff: number
  max_seq_len: number
  positional: 'rope' | 'alibi' | 'learned' | 'sinusoidal'
  norm: 'rmsnorm' | 'layernorm'
  norm_position: 'pre' | 'post'
  activation: 'relu' | 'gelu' | 'swiglu'
  bias: boolean
  dropout: number
  tie_embeddings: boolean
}

interface Params { tokens: number; positions: number; attention: number; feed_forward: number; norm: number; head: number }

// Figure geometry (viewBox units; the SVG scales to the card's width).
const W = 760
const CX = 330 // centre of the main column
const BW = 250 // box width
const BH = 44 // box height
const R = 11 // radius of the ⊕ nodes
const GAP = 28 // vertical space between nodes (holds the arrow)
const LANE = CX + BW / 2 + 26 // where residual connections run
const NOTE_X = LANE + 34 // parameter counts
const TIE_X = W - 14 // where the tied-weights link runs
const SIDE_W = 160 // boxes that feed in from the left
const SIDE_X = 10

type Kind = 'io' | 'embed' | 'norm' | 'attn' | 'ffn' | 'linear' | 'softmax'

interface Box { kind: 'box'; id: string; style: Kind; y: number; title: string; sub?: string; note?: string }
interface Add { kind: 'add'; id: string; y: number }
type Node = Box | Add

const NORM = { rmsnorm: 'RMSNorm', layernorm: 'LayerNorm' }
const ACT = { relu: 'ReLU', gelu: 'GELU', swiglu: 'SwiGLU' }
const fmt = (n: number) => n.toLocaleString('en-US')
const params = (n: number) => `${fmt(n)} parameters`

const top = (n: Node) => (n.kind === 'add' ? n.y - R : n.y)
const bottom = (n: Node) => (n.kind === 'add' ? n.y + R : n.y + BH)
const middle = (n: Node) => (n.kind === 'add' ? n.y : n.y + BH / 2)

/** The model as a figure in the style of the papers: data flows from the tokens (top) to the prediction (bottom). */
export function ArchitectureDiagram({ title, help, data }: { title: string; help: string | null; data: Record<string, unknown> }) {
  const c = data.config as ModelConfig
  const p = data.params as Params
  const dh = c.d_model / c.n_heads
  const L = c.n_layers

  // ---- lay out the main column, top to bottom ----
  const nodes: Node[] = []
  let y = 14
  const box = (id: string, style: Kind, t: string, sub?: string, note?: string) => {
    nodes.push({ kind: 'box', id, style, y, title: t, sub, note })
    y += BH + GAP
  }
  const add = (id: string) => {
    nodes.push({ kind: 'add', id, y: y + R })
    y += 2 * R + GAP
  }

  box('input', 'io', 'Input tokens', `up to ${fmt(c.max_seq_len)} token ids`)
  box('embed', 'embed', 'Token embedding', `${fmt(c.vocab_size)} × ${c.d_model} lookup table`, params(p.tokens))
  const additivePositions = c.positional === 'learned' || c.positional === 'sinusoidal'
  if (additivePositions) add('pos-add')

  y += 20 // room for the shape label above the block frame
  const blockTop = y - GAP / 2 - 8
  const residuals: { from: number; to: string }[] = [] // branch point (y) → ⊕ node it joins
  const branch = () => y - GAP / 2
  const attnSub = `${c.n_heads} head${c.n_heads === 1 ? '' : 's'} × ${dh} dims, causal mask`
  const ffnSub = `${c.d_model} → ${c.d_ff} → ${c.d_model}, ${ACT[c.activation]}`
  const perLayer = (n: number) => `${params(n / Math.max(1, L))} per layer`
  if (c.norm_position === 'pre') {
    residuals.push({ from: branch(), to: 'add1' })
    box('norm1', 'norm', NORM[c.norm])
    box('attn', 'attn', 'Multi-head self-attention', attnSub, perLayer(p.attention))
    add('add1')
    residuals.push({ from: branch(), to: 'add2' })
    box('norm2', 'norm', NORM[c.norm])
    box('ffn', 'ffn', 'Feed-forward', ffnSub, perLayer(p.feed_forward))
    add('add2')
  } else {
    residuals.push({ from: branch(), to: 'add1' })
    box('attn', 'attn', 'Multi-head self-attention', attnSub, perLayer(p.attention))
    add('add1')
    box('norm1', 'norm', NORM[c.norm])
    residuals.push({ from: branch(), to: 'add2' })
    box('ffn', 'ffn', 'Feed-forward', ffnSub, perLayer(p.feed_forward))
    add('add2')
    box('norm2', 'norm', NORM[c.norm])
  }
  const blockBottom = y - GAP / 2 - 4

  if (c.norm_position === 'pre') box('final-norm', 'norm', `Final ${NORM[c.norm]}`)
  box('head', 'linear', 'Linear (output layer)', `${c.d_model} → ${fmt(c.vocab_size)} scores`,
    c.tie_embeddings ? 'shares the token embedding' : params(p.head))
  box('softmax', 'softmax', 'Softmax')
  box('output', 'io', 'Next-token probabilities', `one per token in the vocabulary`)
  const height = y - GAP + 14

  const byId = Object.fromEntries(nodes.map((n) => [n.id, n]))
  const arrows: ReactNode[] = []
  for (let i = 1; i < nodes.length; i++) {
    arrows.push(<line key={`a${i}`} className="arch-arrow" x1={CX} y1={bottom(nodes[i - 1])} x2={CX} y2={top(nodes[i]) - 1} markerEnd="url(#arch-head)" />)
  }

  // Shapes written beside a few arrows, so the reader can follow the numbers.
  const shapeAt = (afterId: string, text: string) => {
    const n = byId[afterId]
    return <text key={`s-${afterId}`} className="arch-shape" x={CX - 8} y={bottom(n) + 14} textAnchor="end">{text}</text>
  }
  const embedTail = additivePositions ? 'pos-add' : 'embed'

  const sideBox = (key: string, atY: number, t: string, sub: string, dashed = false) => (
    <g key={key}>
      <rect className={`arch-box arch-side${dashed ? ' dashed' : ''}`} x={SIDE_X} y={atY - BH / 2} width={SIDE_W} height={BH} rx={6} />
      <text className="arch-title" x={SIDE_X + SIDE_W / 2} y={atY - 3} textAnchor="middle">{t}</text>
      <text className="arch-sub" x={SIDE_X + SIDE_W / 2} y={atY + 13} textAnchor="middle">{sub}</text>
    </g>
  )

  const attn = byId.attn
  const blockH = blockBottom - blockTop

  return (
    <section className="card panel">
      <header className="panel-header"><h3>{title}<Help title={title} text={help} /></h3></header>
      <svg className="arch" viewBox={`0 0 ${W} ${height}`} role="img" aria-label="Diagram of the model architecture">
        <defs>
          <marker id="arch-head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" className="arch-arrowhead" />
          </marker>
        </defs>

        {L > 0 && (
          <g>
            <rect className="arch-block" x={CX - BW / 2 - 22} y={blockTop} width={BW + 44 + 26} height={blockH} rx={14} />
            <text className="arch-repeat" x={CX - BW / 2 - 34} y={blockTop + blockH / 2} textAnchor="end">{L} ×</text>
            <text className="arch-sub" x={CX - BW / 2 - 34} y={blockTop + blockH / 2 + 18} textAnchor="end">
              decoder block{L === 1 ? '' : 's'}
            </text>
          </g>
        )}

        {arrows}

        {residuals.map((r) => {
          const to = byId[r.to]
          return (
            <g key={`res-${r.to}`}>
              <circle className="arch-dot" cx={CX} cy={r.from} r={2.5} />
              <path className="arch-residual" d={`M${CX},${r.from} H${LANE} V${to.y} H${CX + R + 1}`} markerEnd="url(#arch-head)" />
            </g>
          )
        })}

        {nodes.map((n) =>
          n.kind === 'add' ? (
            <g key={n.id}>
              <circle className="arch-add" cx={CX} cy={n.y} r={R} />
              <path className="arch-plus" d={`M${CX - 6},${n.y} H${CX + 6} M${CX},${n.y - 6} V${n.y + 6}`} />
            </g>
          ) : (
            <g key={n.id}>
              <rect className={`arch-box arch-${n.style}`} x={CX - BW / 2} y={n.y} width={BW} height={BH} rx={n.style === 'io' ? BH / 2 : 6} />
              <text className="arch-title" x={CX} y={n.sub ? n.y + 18 : n.y + BH / 2 + 5} textAnchor="middle">{n.title}</text>
              {n.sub && <text className="arch-sub" x={CX} y={n.y + 34} textAnchor="middle">{n.sub}</text>}
              {n.note && <text className="arch-note" x={NOTE_X} y={n.y + BH / 2 + 4}>{n.note}</text>}
            </g>
          ),
        )}

        {shapeAt('input', `T tokens (T ≤ ${fmt(c.max_seq_len)})`)}
        {shapeAt(embedTail, `T × ${c.d_model}`)}
        {shapeAt('head', `T × ${fmt(c.vocab_size)}`)}

        {additivePositions && (() => {
          const a = byId['pos-add'] as Add
          return (
            <g>
              {sideBox('pos', a.y, c.positional === 'learned' ? 'Position embedding' : 'Sinusoidal positions',
                c.positional === 'learned' ? `${fmt(c.max_seq_len)} × ${c.d_model}, learned` : 'fixed sine/cosine waves',
                c.positional === 'sinusoidal')}
              <line className="arch-arrow" x1={SIDE_X + SIDE_W} y1={a.y} x2={CX - R - 1} y2={a.y} markerEnd="url(#arch-head)" />
              {c.positional === 'learned' && <text className="arch-note" x={SIDE_X + SIDE_W / 2} y={a.y + BH / 2 + 16} textAnchor="middle">{params(p.positions)}</text>}
            </g>
          )
        })()}

        {(c.positional === 'rope' || c.positional === 'alibi') && attn && (
          <g>
            {sideBox('pos', middle(attn), c.positional === 'rope' ? 'RoPE' : 'ALiBi',
              c.positional === 'rope' ? 'rotates queries and keys' : 'distance penalty on scores', true)}
            <line className="arch-arrow dashed" x1={SIDE_X + SIDE_W} y1={middle(attn)} x2={CX - BW / 2 - 1} y2={middle(attn)} markerEnd="url(#arch-head)" />
          </g>
        )}

        {c.tie_embeddings && (() => {
          const e = byId.embed, h = byId.head
          const right = CX + BW / 2
          return (
            <g>
              <path className="arch-tie" d={`M${right},${h.y + BH - 8} H${TIE_X} V${e.y + BH - 8} H${right + 1}`} markerEnd="url(#arch-head)" />
              <text className="arch-sub" transform={`translate(${TIE_X - 6},${(middle(e) + middle(h)) / 2}) rotate(-90)`} textAnchor="middle">
                output layer uses the token embedding (tied)
              </text>
            </g>
          )
        })()}
      </svg>
      <p className="muted small arch-caption">
        T is the number of tokens in the input, at most {fmt(c.max_seq_len)} (the context length). Every token is
        represented by {c.d_model} numbers between the blocks.
        {c.dropout > 0 && ` During training, ${Math.round(c.dropout * 100)}% of the attention and feed-forward outputs are dropped at random (dropout).`}
        {c.bias ? ' The layers have bias terms.' : ' The layers have no bias terms.'}
        {' '}In total {params(data.n_params as number)}.
      </p>
    </section>
  )
}

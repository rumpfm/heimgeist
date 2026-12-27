import { Help } from '../../help'
interface Item { parts?: string[]; result: string; detail?: string }

/** The first merges (BPE, WordPiece) or most probable pieces (Unigram), in order. */
export function Learned({ title, help, data }: { title: string; help: string | null; data: Record<string, unknown> }) {
  const items = data.items as Item[]
  return (
    <section className="card panel">
      <header className="panel-header"><h3>{title}<Help title={title} text={help} /></h3></header>
      <ol className="learned">
        {items.map((it, i) => (
          <li key={i}>
            <span className="learned-rank">{i + 1}</span>
            {it.parts && <><span className="token">{it.parts[0]}</span>+<span className="token">{it.parts[1]}</span>→</>}
            <span className="token strong">{it.result}</span>
            {it.detail && <span className="muted small">{it.detail}</span>}
          </li>
        ))}
      </ol>
    </section>
  )
}

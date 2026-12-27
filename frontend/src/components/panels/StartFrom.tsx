// The checkpoint an annealing or SFT run starts from: fixed when the run was created, so shown, not chosen
// (backend steps/base_model.py start_point).

import type { Phase } from '../../api'
import { compact } from '../../phases'
import { fileHref, INFO_TITLE, infoPath } from '../../tabs'
import * as I from '../icons'

export interface StartPoint {
  run: string; run_name: string | null; phase: Phase | null; phase_name: string; umbrella: string | null
  exists: boolean; trained: boolean; current_model?: boolean
  version?: string; number?: number; label?: string; description?: string
  params?: number; tokens_seen?: number | null; valid_loss?: number | null; trained_at?: string
}

export function StartFrom({ data: d }: { data: StartPoint }) {
  if (!d.exists) return <section className="card start-from"><p>The run this one started from no longer exists.</p></section>
  const name = `${d.run_name}${d.number != null ? ` · v${d.number}` : ''}`
  return (
    <section className="card start-from">
      <header className="start-from-head">
        <span className={`lane-icon lane-icon-${d.phase}`}><I.PhaseIcon phase={d.phase ?? undefined} size={20} /></span>
        <div>
          <h3>{name}</h3>
          <span className="muted small">{d.phase_name}{d.description ? ` · ${d.description}` : ''}
            {d.trained && d.current_model ? ' · its current model' : ''}</span>
        </div>
        <span className="start-from-links small">
          <a className="link" href={`#/p/${d.run}/training`}>Open run</a>
          {d.umbrella && <a className="link" href={`#/u/${d.umbrella}`}>Project overview</a>}
          {d.version && <a className="link" href={fileHref(d.run, infoPath(d.version))}>{INFO_TITLE}</a>}
        </span>
      </header>
      {d.trained ? (
        <dl className="ck-stats">
          <div><dt>Parameters</dt><dd>{compact(d.params)}</dd></div>
          <div><dt>Tokens seen</dt><dd>{compact(d.tokens_seen ?? undefined)}</dd></div>
          <div><dt>Validation loss</dt><dd>{d.valid_loss != null ? d.valid_loss.toFixed(3) : '–'}</dd></div>
          <div><dt>Trained</dt><dd>{d.trained_at?.slice(0, 10) ?? '–'}</dd></div>
        </dl>
      ) : (
        <p className="muted">Not trained yet: this run takes over its model once {d.run_name} has trained.</p>
      )}
      <p className="muted small">Set when this run was created. To start from another checkpoint, create a new run from it in the project overview.</p>
    </section>
  )
}

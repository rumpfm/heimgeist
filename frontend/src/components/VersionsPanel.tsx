import { useEffect, useState } from 'react'
import { api, type Phase, type Project, type Version } from '../api'
import { nextPhases } from '../phases'
import { Help } from '../help'
import { ConfirmDialog } from './ConfirmDialog'

const HELP = `Every training run is saved as a version. A run over several epochs also saves the model at the end of an epoch, so an earlier point of the run can be picked later: at most every 5 minutes of training and 10 times a run. A run that trains in a few minutes keeps only its result, since it is quicker to train again than to keep copies.

Versions are kept when the model trains again or is discarded. Each one is a full copy of the model.

## What can be done with a version
- **Restore** makes it the current model again, together with the training settings it was trained with. The model it replaces stays saved.
- **Anneal from it**, **SFT from it** start the next run of the project from it, e.g. to try other data from the same starting point.
- **Rename** gives it a name, e.g. "after annealing".

## The numbers
- **Validation loss** is measured during training, on the validation text.`

type Asking = { kind: 'restore' | 'delete'; version: Version } | null

/** The saved versions of the project's trained model, with what can be done with each. */
export function VersionsPanel({ projectId, phase, umbrella, refresh, onRestored, onOpenProject, busy }: {
  projectId: string
  phase: Phase | null
  umbrella: string | null
  refresh: string // changes when versions may have changed (a run ended, a measurement was made)
  onRestored: () => void
  onOpenProject: (p: Project) => void
  busy: boolean // a step of the project is running: the current model must not be replaced
}) {
  const [versions, setVersions] = useState<Version[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [asking, setAsking] = useState<Asking>(null)
  const [working, setWorking] = useState(false)
  const [editing, setEditing] = useState<{ id: string; name: string } | null>(null)
  const [reload, setReload] = useState(0)

  useEffect(() => {
    let cancelled = false
    api.versions(projectId).then(
      (vs) => { if (!cancelled) { setVersions(vs); setError(null) } },
      (e: Error) => { if (!cancelled) setError(e.message) },
    )
    return () => { cancelled = true }
  }, [projectId, refresh, reload])

  if (!versions || versions.length === 0) return error ? <p className="run-error small">{error}</p> : null

  const confirm = () => {
    if (!asking) return
    setWorking(true)
    const done = asking.kind === 'restore'
      ? api.restoreVersion(projectId, asking.version.id).then(() => onRestored())
      : api.deleteVersion(projectId, asking.version.id)
    done.then(
      () => { setAsking(null); setWorking(false); setReload((n) => n + 1) },
      (e: Error) => { setError(e.message); setWorking(false) },
    )
  }

  const saveName = () => {
    if (!editing) return
    api.renameVersion(projectId, editing.id, editing.name).then(
      () => { setEditing(null); setReload((n) => n + 1) },
      (e: Error) => setError(e.message),
    )
  }

  const follow = phase && umbrella ? nextPhases(phase) : []
  const startFrom = (v: Version, next: Phase) => api.createRun(umbrella!, next, { run: projectId, version: v.id })
    .then(onOpenProject, (e: Error) => setError(e.message))
  const current = versions.find((v) => v.current)

  return (
    <section className="card panel versions">
      <header className="panel-header"><h3>Saved versions<Help title="Saved versions" text={HELP} /></h3></header>
      <div className="table-scroll">
        <table className="data-table stack">
          <thead>
            <tr>
              <th>Version</th>
              <th className="num">Validation loss</th>
              <th>Saved</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {versions.map((v) => (
              <tr key={v.id} className={v.current ? 'highlight' : v.kind === 'epoch' ? 'snapshot' : ''}>
                <td>
                  {editing?.id === v.id ? (
                    <form className="version-rename" onSubmit={(e) => { e.preventDefault(); saveName() }}>
                      <input autoFocus value={editing.name} maxLength={100} placeholder={v.description}
                        aria-label={`Name of v${v.number}`}
                        onChange={(e) => setEditing({ id: v.id, name: e.target.value })}
                        onKeyDown={(e) => { if (e.key === 'Escape') setEditing(null) }} />
                      <button type="submit" className="link small">Save</button>
                    </form>
                  ) : (
                    <>
                      <strong>v{v.number}</strong>{v.name && ` · ${v.name}`}
                      {v.current && <span className="version-tag">current</span>}
                      <div className="muted small">{v.description}{v.base && ` · from ${v.base}`}</div>
                      {v.config && <div className="muted small">{v.config}</div>}
                    </>
                  )}
                </td>
                <td className="num" data-label="Validation loss">{v.valid_loss == null ? '–' : v.valid_loss.toFixed(3)}</td>
                <td className="muted small" data-label="Saved">{v.created_at.slice(0, 16).replace('T', ' ')}</td>
                <td className="version-actions">
                  {!v.current && (
                    <button type="button" className="link small" disabled={busy}
                      title={busy ? 'Wait until the running step ends.' : undefined}
                      onClick={() => { setError(null); setAsking({ kind: 'restore', version: v }) }}>Restore</button>
                  )}
                  {follow.map((ph) => (
                    <button key={ph.id} type="button" className="link small" onClick={() => startFrom(v, ph.id)}>
                      {ph.id === 'annealing' ? 'Anneal' : ph.title} from it
                    </button>
                  ))}
                  <button type="button" className="link small"
                    onClick={() => setEditing({ id: v.id, name: v.name })}>Rename</button>
                  <button type="button" className="link small"
                    onClick={() => { setError(null); setAsking({ kind: 'delete', version: v }) }}>Delete</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {error && !asking && <p className="run-error small">{error}</p>}
      {asking?.kind === 'restore' && (
        <ConfirmDialog title={`Restore v${asking.version.number}?`} confirmLabel={working ? 'Restoring…' : 'Restore'}
          busy={working} error={error} onCancel={() => setAsking(null)} onConfirm={confirm}>
          <p>v{asking.version.number} ({asking.version.description}) becomes the current model, and the training
            settings change back to the ones it was trained with.</p>
          <p className="muted small">{current
            ? `The current model stays saved as v${current.number}.`
            : 'Nothing is lost: every version stays saved.'} Evaluation and export then work with the restored model.</p>
        </ConfirmDialog>
      )}
      {asking?.kind === 'delete' && (
        <ConfirmDialog title={`Delete v${asking.version.number}?`} confirmLabel={working ? 'Deleting…' : 'Delete version'}
          busy={working} error={error} onCancel={() => setAsking(null)} onConfirm={confirm}>
          <p>The saved copy of v{asking.version.number} ({asking.version.description}) is removed.
            {' '}<strong>This cannot be undone.</strong></p>
          <p className="muted small">{asking.version.current
            ? 'It is the current model: the current model itself stays until it is trained again or discarded.'
            : 'The current model and the other versions are not touched. Projects already fine-tuned from it keep their own copy.'}</p>
        </ConfirmDialog>
      )}
    </section>
  )
}

import { useEffect, useState } from 'react'
import { api, type ConfigSchema, type Values } from '../api'
import { ConfirmDialog } from './ConfirmDialog'

const shown = (v: unknown) => v === null || v === undefined ? 'automatic' : typeof v === 'boolean' ? (v ? 'on' : 'off')
  : typeof v === 'number' ? v.toLocaleString('en-US') : String(v)

/** A change to a setting that is fixed with the project's model: offered as a new project with every other
 *  setting of the run, its uploaded files (shared) and its test sets. */
export function ForkDialog({ projectId, stepId, schema, values, change, onCancel, onCreated }: {
  projectId: string
  stepId: string
  schema: ConfigSchema
  values: Values // the run's values now
  change: Values // the locked fields and their new values
  onCancel: () => void
  onCreated: (runId: string) => void
}) {
  const label = (f: string) => schema.properties[f]?.title ?? f
  const fields = Object.keys(change)
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => { // a name from the project's: "Story model · Layers 3"
    let alive = true
    const what = fields.map((f) => `${label(f)} ${shown(change[f])}`).join(', ')
    api.project(projectId).then((d) => { if (alive) setName(`${d.umbrella?.name ?? 'Project'} · ${what}`) },
      () => { if (alive) setName(what) })
    return () => { alive = false }
  }, [projectId]) // eslint-disable-line react-hooks/exhaustive-deps

  const create = () => {
    setBusy(true)
    setError(null)
    api.forkRun(projectId, { name: name.trim() || 'New project', step: stepId, values: change }).then(
      (run) => onCreated(run.id),
      (e: Error) => { setError(e.message); setBusy(false) },
    )
  }

  return (
    <ConfirmDialog title="Change the model in a new project?" confirmLabel={busy ? 'Creating…' : 'Create project'}
      busy={busy} error={error} onCancel={onCancel} onConfirm={create}>
      <p>{fields.length === 1 ? 'This setting defines' : 'These settings define'} the model and{' '}
        {fields.length === 1 ? 'is' : 'are'} fixed since the first training of this project. A different model is
        made in a new project.</p>
      {fields.map((f) => (
        <p key={f} className="fork-change">{label(f)}: {shown(values[f])} → {shown(change[f])}</p>
      ))}
      <p className="muted small">Every other setting of this run comes along, the uploaded files are shared (no extra
        space) and the test sets are copied. Its steps then run again, from the data on.</p>
      <label className="fork-name">
        <span className="small">Name of the new project</span>
        <input value={name} maxLength={100} onChange={(e) => setName(e.target.value)} disabled={busy} />
      </label>
    </ConfirmDialog>
  )
}

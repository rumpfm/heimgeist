// A project's overview: its runs drawn as a tree of checkpoints (which checkpoint each run started from), with
// the details of the chosen checkpoint.

import { useCallback, useEffect, useMemo, useState } from 'react'
import { api, type Checkpoint, type CheckpointRef, type Phase, type Project, type Run, type UmbrellaDetail } from '../api'
import { bytes, compact, nextPhases, PHASE_BY_ID } from '../phases'
import { humanize } from '../format'
import { ConfirmDialog } from './ConfirmDialog'
import * as I from './icons'
import { OptionsMenu } from './Menu'
import { fileHref, INFO_TITLE, infoPath } from '../tabs'

type Selected = { run: string; version: string | null } | null // version null: a run not trained yet
type Starting = { phase: Phase; start?: CheckpointRef; name: string } | null

const key = (run: string, version: string | null) => `${run}:${version ?? ''}`

/** The checkpoint a run's own work is best summed up by: its current model, else its newest checkpoint. */
const headOf = (r: Run) => r.checkpoints.find((c) => c.current) ?? r.checkpoints[0]

// ==== the tree's layout ==============================================================================

const COL = 58 // px between two checkpoints
const ROW = 52 // px per run
const PAD = 26 // px left of the first column
const DOT = 7 // radius of a checkpoint

interface Dot { ck: Checkpoint | null; col: number } // ck null: the run is not trained yet
interface Lane {
  run: Run
  row: number
  depth: number
  dots: Dot[]
  from: { run: Run; row: number; col: number; ck: Checkpoint | null } | null // the checkpoint it started from
}

/** One row per run, in the order of the tree: a run below the run it started from, its line beginning one column
 *  right of the checkpoint it started from. Runs that start from later checkpoints come first, so no branch
 *  line crosses another run. */
function treeLayout(runs: Run[]): { lanes: Lane[]; cols: number } {
  const byId = new Map(runs.map((r) => [r.id, r]))
  const parentOf = (r: Run) => (r.start ? byId.get(r.start.run) : undefined)
  const children = new Map<string, Run[]>()
  for (const r of runs) {
    const p = parentOf(r)
    if (p && p.id !== r.id) children.set(p.id, [...(children.get(p.id) ?? []), r])
  }
  const lanes: Lane[] = []
  const placed = new Set<string>()
  const place = (r: Run, col: number, depth: number, from: Lane['from']) => {
    if (placed.has(r.id)) return
    placed.add(r.id)
    const cks = [...r.checkpoints].sort((a, b) => a.number - b.number)
    const lane: Lane = { run: r, row: lanes.length, depth, from,
      dots: cks.length ? cks.map((ck, i) => ({ ck, col: col + i })) : [{ ck: null, col }] }
    lanes.push(lane)
    // Where each child branches off: its checkpoint, or the end of the line (a run planned from the model
    // this run has once trained).
    const branch = (k: Run) => {
      const d = lane.dots.find((x) => x.ck && x.ck.id === k.start?.version)
      return d ?? lane.dots[lane.dots.length - 1]
    }
    const kids = (children.get(r.id) ?? []).sort((a, b) => branch(b).col - branch(a).col || a.created_at.localeCompare(b.created_at))
    for (const k of kids) {
      const d = branch(k)
      place(k, d.col + 1, depth + 1, { run: r, row: lane.row, col: d.col, ck: d.ck && d.ck.id === k.start?.version ? d.ck : null })
    }
  }
  const roots = runs.filter((r) => !parentOf(r)).sort((a, b) => a.created_at.localeCompare(b.created_at))
  roots.forEach((r) => place(r, 0, 0, null))
  runs.forEach((r) => place(r, 0, 0, null)) // runs in a loop of links, which should never happen
  const cols = Math.max(1, ...lanes.flatMap((l) => l.dots.map((d) => d.col + 1)))
  return { lanes, cols }
}

// ==== the page =======================================================================================

export function Overview({ umbrellaId, onOpenRun, onChanged, onDeleted }: {
  umbrellaId: string
  onOpenRun: (runId: string, step?: string) => void
  onChanged: () => void // name or goal changed, or a run was added
  onDeleted: () => void
}) {
  const [detail, setDetail] = useState<UmbrellaDetail | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [selected, setSelected] = useState<Selected>(null)
  const [starting, setStarting] = useState<Starting>(null)
  const [working, setWorking] = useState(false)
  const [editing, setEditing] = useState<{ name: string; goal: string; description: string } | null>(null)
  const [deleting, setDeleting] = useState<'ask' | 'busy' | null>(null)
  const [removing, setRemoving] = useState<{ run: Run; cks: Checkpoint[]; busy: boolean } | null>(null)

  const load = useCallback(() => api.umbrella(umbrellaId).then(
    (d) => { setDetail(d); setError(null) },
    (e: Error) => setError(e.message),
  ), [umbrellaId])
  useEffect(() => { load() }, [load])

  const runs = useMemo(() => detail?.runs ?? [], [detail])
  const runById = useMemo(() => new Map(runs.map((r) => [r.id, r])), [runs])

  // Show the checkpoint of the latest work unless one is chosen.
  const shown = useMemo(() => {
    const run = selected && runById.get(selected.run)
    if (run) {
      const ck = run.checkpoints.find((c) => c.id === selected!.version) ?? (selected!.version ? undefined : null)
      if (ck !== undefined && (ck || !run.checkpoints.length)) return { run, ck }
    }
    const latest = [...runs].filter((r) => r.checkpoints.length)
      .sort((a, b) => headOf(b).created_at.localeCompare(headOf(a).created_at))[0]
    return latest ? { run: latest, ck: headOf(latest) as Checkpoint | null } : null
  }, [selected, runs, runById])

  if (error && !detail) return <div className="banner banner-error">{error}</div>
  if (!detail) return <p className="muted">Loading…</p>
  const { umbrella } = detail

  const startRun = () => {
    if (!starting) return
    setWorking(true)
    api.createRun(umbrella.id, starting.phase, starting.start, starting.name.trim() || undefined).then(
      (run: Project) => { setStarting(null); onChanged(); onOpenRun(run.id) },
      (e: Error) => setError(e.message),
    ).finally(() => setWorking(false))
  }
  const ask = (phase: Phase, start?: CheckpointRef) => {
    setError(null)
    setStarting({ phase, start, name: `${PHASE_BY_ID[phase].title} ${runs.filter((r) => r.phase === phase).length + 1}` })
  }
  const saveEdit = () => {
    if (!editing) return
    api.changeUmbrella(umbrella.id, editing).then(() => { setEditing(null); load(); onChanged() },
      (e: Error) => setError(e.message))
  }
  const remove = () => {
    setDeleting('busy')
    api.deleteUmbrella(umbrella.id).then(onDeleted, (e: Error) => { setError(e.message); setDeleting('ask') })
  }

  const removeCheckpoints = async () => {
    if (!removing) return
    setRemoving({ ...removing, busy: true })
    setError(null)
    try {
      for (const ck of removing.cks) await api.deleteVersion(removing.run.id, ck.id)
    } catch (e) {
      setError((e as Error).message)
    }
    setRemoving(null)
    setSelected(null)
    await load()
    onChanged()
  }
  const used = runs.reduce((acc, r) => {
    for (const k of ['total', 'checkpoints', 'uploads', 'steps'] as const) acc[k] += r.storage[k]
    return acc
  }, { total: 0, checkpoints: 0, uploads: 0, steps: 0 })

  const shownKey = shown && key(shown.run.id, shown.ck?.id ?? null)
  return (
    <>
      <div className="overview">
        <header className="overview-head">
          {editing ? (
            <form className="card overview-edit" onSubmit={(e) => { e.preventDefault(); saveEdit() }}>
              <label className="field-label" htmlFor="u-name">Name</label>
              <input id="u-name" value={editing.name} maxLength={100}
                onChange={(e) => setEditing({ ...editing, name: e.target.value })} />
              <label className="field-label" htmlFor="u-goal">Goal</label>
              <input id="u-goal" value={editing.goal} maxLength={300} placeholder="What the finished model does"
                onChange={(e) => setEditing({ ...editing, goal: e.target.value })} />
              <label className="field-label" htmlFor="u-desc">Description</label>
              <textarea id="u-desc" rows={3} value={editing.description} maxLength={4000}
                onChange={(e) => setEditing({ ...editing, description: e.target.value })} />
              <div className="actions">
                <button type="submit" className="primary" disabled={!editing.name.trim()}>Save</button>
                <button type="button" onClick={() => setEditing(null)}>Cancel</button>
              </div>
            </form>
          ) : (
            <>
              <div className="overview-title">
                <h1>{umbrella.name}</h1>
                <OptionsMenu label="Project options" items={[
                  { label: 'Edit name and goal', icon: <I.Pencil size={14} />,
                    onClick: () => setEditing({ name: umbrella.name, goal: umbrella.goal, description: umbrella.description }) },
                  { label: 'Delete project…', icon: <I.Trash size={14} />, danger: true, onClick: () => setDeleting('ask') },
                ]} />
              </div>
              {umbrella.goal ? <p className="overview-goal">{umbrella.goal}</p> : (
                <button type="button" className="link small overview-add-goal"
                  onClick={() => setEditing({ name: umbrella.name, goal: '', description: umbrella.description })}>+ Add a goal</button>
              )}
              {umbrella.description && <p className="muted overview-desc">{umbrella.description}</p>}
              {runs.length > 0 && (
                <p className="overview-storage small" title="Disk space of all runs of this project">
                  <I.Archive size={14} /> <strong>{bytes(used.total)}</strong> on disk
                  <span className="muted"> · checkpoints {bytes(used.checkpoints)} · uploaded files {bytes(used.uploads)}
                    {' '}· step outputs {bytes(used.steps)}</span>
                </p>
              )}
            </>
          )}
        </header>
        {error && <div className="banner banner-error">{error}</div>}

        <section className="card tree-card">
          <header className="graph-head">
            <h3>Runs and checkpoints</h3>
            <span className="muted small">Click a checkpoint to see it below</span>
            <button type="button" className="small" onClick={() => ask('pretraining')}>
              <I.PhaseIcon phase="pretraining" size={14} /> New pre-training run</button>
          </header>
          {runs.length ? (
            <Tree runs={runs} shown={shownKey} onSelect={(run, version) => setSelected({ run, version })} onOpenRun={onOpenRun} />
          ) : (
            <p className="muted">No runs yet: start with a pre-training run.</p>
          )}
        </section>

        {shown && (shown.ck ? (
          <CheckpointDetails key={shownKey} run={shown.run} ck={shown.ck} runs={runs} runById={runById} onOpenRun={onOpenRun}
            onSelect={(run, version) => setSelected({ run, version })}
            onStart={(phase) => ask(phase, { run: shown.run.id, version: shown.ck!.id })}
            onDelete={(cks) => { setError(null); setRemoving({ run: shown.run, cks, busy: false }) }} />
        ) : (
          <PlannedRun key={shownKey} run={shown.run} runById={runById} onOpenRun={onOpenRun}
            onSelect={(run, version) => setSelected({ run, version })}
            onStart={(phase) => ask(phase, { run: shown.run.id, version: null })} />
        ))}
      </div>

      {starting && (
        <ConfirmDialog title={`New ${PHASE_BY_ID[starting.phase].title.toLowerCase()} run`}
          confirmLabel={working ? 'Creating…' : 'Create run'} busy={working} error={error}
          onCancel={() => setStarting(null)} onConfirm={startRun}>
          {starting.start && (() => {
            const from = runById.get(starting.start.run)
            const ck = from?.checkpoints.find((c) => c.id === starting.start!.version)
            return ck
              ? <p>Starts from <strong>{from!.name} · v{ck.number}</strong>: its tokenizer, design and weights.</p>
              : <p>Starts from the model of <strong>{from?.name}</strong> once it is trained: its tokenizer, design and
                weights. Until then the new run can already be set up.</p>
          })()}
          <label className="field-label" htmlFor="run-name">Name</label>
          <input id="run-name" autoFocus value={starting.name} maxLength={100}
            onChange={(e) => setStarting({ ...starting, name: e.target.value })}
            onKeyDown={(e) => { if (e.key === 'Enter') startRun() }} />
        </ConfirmDialog>
      )}
      {removing && (() => {
        const { run, cks } = removing
        const one = cks.length === 1 ? cks[0] : null
        const ids = new Set(cks.map((c) => c.id))
        const children = runs.filter((r) => r.start?.run === run.id && r.start.version && ids.has(r.start.version))
        const freed = cks.reduce((n, c) => n + c.size, 0)
        return (
          <ConfirmDialog title={one ? `Delete ${run.name} · v${one.number}?` : `Delete ${cks.length} epoch snapshots of ${run.name}?`}
            confirmLabel={removing.busy ? 'Deleting…' : one ? 'Delete checkpoint' : 'Delete snapshots'}
            busy={removing.busy} error={error} onCancel={() => setRemoving(null)} onConfirm={removeCheckpoints}>
            <p>{one ? <>The saved copy of v{one.number} ({one.description}) is removed</>
              : <>The snapshots {[...cks].sort((a, b) => a.number - b.number).map((c) => `v${c.number}`).join(', ')} are removed</>}, which frees {bytes(freed)}.
              {' '}<strong>This cannot be undone.</strong></p>
            {children.length > 0 && <p className="muted small">
              {children.map((r) => r.name).join(', ')} started from {one ? 'it' : 'one of them'} and keep{children.length === 1 ? 's' : ''} working
              with {children.length === 1 ? 'its' : 'their'} own copy.</p>}
            {cks.some((c) => c.current) && <p className="muted small">The run's current model stays in the run until it is trained again.</p>}
          </ConfirmDialog>
        )
      })()}
      {deleting && (
        <ConfirmDialog title={`Delete “${umbrella.name}”?`} confirmLabel={deleting === 'busy' ? 'Deleting…' : 'Delete project'}
          busy={deleting === 'busy'} error={error} onCancel={() => setDeleting(null)} onConfirm={remove} typeToConfirm="delete">
          <p>This removes all {runs.length} run{runs.length === 1 ? '' : 's'} of the project with their settings, the copies of
            your uploaded files, the prepared data and every checkpoint. <strong>This cannot be undone.</strong></p>
          <p className="muted small">Your original files and packages you saved elsewhere are not touched.</p>
        </ConfirmDialog>
      )}
    </>
  )
}

// ==== the tree ======================================================================================

function Tree({ runs, shown, onSelect, onOpenRun }: {
  runs: Run[]
  shown: string | null
  onSelect: (run: string, version: string | null) => void
  onOpenRun: (run: string, step?: string) => void
}) {
  const { lanes, cols } = useMemo(() => treeLayout(runs), [runs])
  const laneOf = useMemo(() => new Map(lanes.map((l) => [l.run.id, l])), [lanes])
  // The runs the shown checkpoint came from, back to the first: their lines and branches are marked.
  const lineage = useMemo(() => {
    const up = new Set<string>()
    let l = shown ? laneOf.get(shown.slice(0, shown.indexOf(':'))) : undefined
    while (l && !up.has(l.run.id)) { up.add(l.run.id); l = l.from ? laneOf.get(l.from.run.id) : undefined }
    return up
  }, [laneOf, shown])

  const x = (col: number) => PAD + col * COL
  const y = (row: number) => ROW / 2 + row * ROW
  const width = x(cols - 1) + PAD + 30
  const height = lanes.length * ROW

  return (
    <>
    <div className="tree" style={{ '--row': `${ROW}px` } as React.CSSProperties}>
      <ol className="tree-labels" style={{ height }}>
        {lanes.map((l) => {
          const ph = l.run.phase ? PHASE_BY_ID[l.run.phase] : null
          return (
            <li key={l.run.id} className={`tree-label${lineage.has(l.run.id) ? ' in-lineage' : ''}`} style={{ height: ROW }}>
              <span className={`lane-icon lane-icon-${l.run.phase}`}><I.PhaseIcon phase={l.run.phase} size={15} /></span>
              <span className="tree-label-text">
                <button type="button" className="link run-name" title="Open this run" onClick={() => onOpenRun(l.run.id)}>{l.run.name}</button>
                <span className="muted small">{ph?.title ?? 'Run'}
                  {l.from ? <> · from {l.from.run.name}{l.from.ck ? ` · v${l.from.ck.number}` : ' (once trained)'}</>
                    : l.run.phase === 'pretraining' ? ' · from scratch' : l.run.base_name ? ` · from ${l.run.base_name}` : ''}
                  {' · '}{bytes(l.run.storage.total)}</span>
              </span>
            </li>
          )
        })}
      </ol>
      <div className="tree-scroll">
        <svg className="tree-svg" width={width} height={height} role="img" aria-label="Runs and the checkpoints they started from">
          {/* Branches: from the checkpoint a run started from, down to its row and on to its first checkpoint. */}
          {lanes.filter((l) => l.from).map((l) => {
            const f = l.from!
            const x1 = x(f.col), y1 = y(f.row), x2 = x(l.dots[0].col), y2 = y(l.row)
            const r = Math.min(10, (y2 - y1) / 2)
            const d = `M ${x1} ${y1 + DOT} V ${y2 - r} Q ${x1} ${y2} ${x1 + r} ${y2} H ${x2 - DOT - 1}`
            return (
              <path key={`b${l.run.id}`} d={d}
                className={`tree-branch phase-${l.run.phase}${f.ck ? '' : ' planned'}${lineage.has(l.run.id) ? ' on' : ''}`} />
            )
          })}
          {/* Each run's line through its checkpoints. */}
          {lanes.filter((l) => l.dots.length > 1).map((l) => (
            <line key={`l${l.run.id}`} className={`tree-line phase-${l.run.phase}${lineage.has(l.run.id) ? ' on' : ''}`}
              x1={x(l.dots[0].col)} x2={x(l.dots[l.dots.length - 1].col)} y1={y(l.row)} y2={y(l.row)} />
          ))}
          {lanes.map((l) => l.dots.map((d) => {
            const k = key(l.run.id, d.ck?.id ?? null)
            const on = shown === k
            const cx = x(d.col), cy = y(l.row)
            const title = d.ck
              ? `${l.run.name} · ${d.ck.label}${d.ck.step != null ? `\nstep ${d.ck.step.toLocaleString('en-US')}` : ''}`
                + `${d.ck.valid_loss != null ? ` · validation loss ${d.ck.valid_loss.toFixed(3)}` : ''}${d.ck.current ? '\nthe run’s current model' : ''}`
              : `${l.run.name}: not trained yet`
            return (
              <g key={k} className={`tree-dot phase-${l.run.phase}${on ? ' on' : ''}${d.ck ? '' : ' planned'}${d.ck?.kind === 'epoch' ? ' epoch' : ''}`}
                role="button" tabIndex={0} aria-pressed={on} aria-label={title}
                onClick={() => onSelect(l.run.id, d.ck?.id ?? null)}
                onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(l.run.id, d.ck?.id ?? null) } }}>
                <title>{title}</title>
                <circle cx={cx} cy={cy} r={DOT + 7} className="tree-hit" />
                {d.ck?.current && <circle cx={cx} cy={cy} r={DOT + 3.5} className="tree-current" />}
                <circle cx={cx} cy={cy} r={d.ck?.kind === 'epoch' ? DOT - 2 : DOT} className="tree-node" />
                <text x={cx} y={cy - DOT - 6} textAnchor="middle" className="tree-text">{d.ck ? `v${d.ck.number}` : 'not trained'}</text>
              </g>
            )
          }))}
        </svg>
      </div>
    </div>
      <p className="tree-legend muted small">
        <span><span className="legend-dot" /> checkpoint</span>
        <span><span className="legend-dot small" /> epoch snapshot</span>
        <span><span className="legend-dot current" /> current model of its run</span>
        <span><span className="legend-line" /> started from that checkpoint</span>
      </p>
    </>
  )
}

// ==== details of a checkpoint =======================================================================

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return <div><dt>{label}</dt><dd>{children}</dd></div>
}

function CheckpointDetails({ run, ck, runs, runById, onOpenRun, onSelect, onStart, onDelete }: {
  run: Run
  runs: Run[]
  ck: Checkpoint
  runById: Map<string, Run>
  onOpenRun: (run: string, step?: string) => void
  onSelect: (run: string, version: string) => void
  onStart: (phase: Phase) => void
  onDelete: (cks: Checkpoint[]) => void
}) {
  const av = ck.data.available
  const snapshots = run.checkpoints.filter((c) => c.kind === 'epoch')
  const m = ck.model
  const t = m?.training
  const from = ck.from && runById.get(ck.from.run)
  const fromCk = from?.checkpoints.find((c) => c.id === ck.from!.version)
  const perStep = t?.batch_size && t.seq_len ? t.batch_size * (t.accumulation ?? 1) * t.seq_len : null
  const passes = ck.tokens_seen && ck.data.train_tokens ? ck.tokens_seen / ck.data.train_tokens : null
  const lines = av ? Object.entries(av.lines) : []
  const results = ck.results
  const [all, setAll] = useState(false)
  const followers = runs.filter((r) => r.start?.run === run.id && r.start.version === ck.id)
  const stats: [string, React.ReactNode][] = [
    ['Validation loss', ck.valid_loss != null ? ck.valid_loss.toFixed(3) : '–'],
    ...(results.bits_per_char != null ? [['Bits per character', results.bits_per_char.toFixed(3)] as [string, React.ReactNode]] : []),
    ['Parameters', compact(m?.params)],
    ['Tokenizer', m?.tokenizer ? `${humanize(m.tokenizer)} · ${compact(m.vocab_size)}` : '–'],
    ['Tokens seen', compact(ck.tokens_seen)],
    ['Trained', (ck.trained_at ?? ck.created_at).slice(0, 10)],
    ['On disk', bytes(ck.size)],
  ]
  return (
    <section className="card ck-details">
      <header className="ck-details-head">
        <div className="ck-title">
          <span className={`lane-icon lane-icon-${run.phase}`}><I.PhaseIcon phase={run.phase} size={18} /></span>
          <div>
            <h3>{run.name} · v{ck.number}{ck.name && ` · ${ck.name}`}</h3>
            <span className="muted small">{PHASE_BY_ID[run.phase].title} · {ck.description}{ck.current && ' · current model'}</span>
          </div>
        </div>
        <div className="ck-actions">
          <button type="button" className="primary" onClick={() => onOpenRun(run.id, 'training')}>Open run</button>
          <NextRunButtons phase={run.phase} from={`v${ck.number}`} onStart={onStart} />
          <OptionsMenu label="Checkpoint options" items={[
            { label: INFO_TITLE, icon: <I.Dashboard size={14} />, onClick: () => { window.location.hash = fileHref(run.id, infoPath(ck.id)).slice(1) } },
            { label: `Delete v${ck.number}…`, icon: <I.Trash size={14} />, danger: true, onClick: () => onDelete([ck]) },
            ...(snapshots.length > 1 ? [{
              label: `Delete all ${snapshots.length} epoch snapshots of this run…`, icon: <I.Trash size={14} />, danger: true,
              onClick: () => onDelete(snapshots),
            }] : []),
          ]} />
        </div>
      </header>
      <dl className="ck-stats">
        {stats.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
      </dl>
      <dl className="ck-links">
        <Row label="Started from">
          {from && fromCk ? (
            <button type="button" className="link" onClick={() => onSelect(from.id, fromCk.id)}>{from.name} · v{fromCk.number}</button>
          ) : run.base_name ?? 'nothing: built from scratch'}
        </Row>
        <Row label="Runs started from it">
          {followers.length ? followers.map((r, i) => (
            <span key={r.id}>{i > 0 && ', '}
              <button type="button" className="link" onClick={() => onSelect(r.id, headOf(r)?.id ?? null)}>{r.name}</button>
              <span className="muted"> ({PHASE_BY_ID[r.phase].title})</span></span>
          )) : <span className="muted">none yet</span>}
        </Row>
      </dl>
      <button type="button" className="link small ck-more" aria-expanded={all} onClick={() => setAll(!all)}>
        <I.ChevronRight size={13} className={`chevron${all ? ' open' : ''}`} /> {all ? 'Hide details' : 'Show all details'}
      </button>

      {all && <div className="ck-grid">
        <dl>
          <h4>Data</h4>
          <Row label="Files"><Files files={ck.data.files} /></Row>
          {av ? (
            <>
              <Row label="Lines">
                {lines.map(([s, n]) => `${s} ${compact(n)}`).join(' · ')}
              </Row>
              <Row label="Words · characters">{compact(av.words)} · {compact(av.characters)}</Row>
            </>
          ) : (
            <Row label="Lines"><span className="muted">The prepared data changed since; not known.</span></Row>
          )}
          <Row label="Training tokens">{compact(ck.data.train_tokens)}</Row>
          <Row label="Tokens seen">
            {compact(ck.tokens_seen)}{passes != null && <span className="muted"> · {passes.toFixed(passes < 10 ? 2 : 0)}× the training tokens</span>}
          </Row>
        </dl>

        <dl>
          <h4>Model</h4>
          <Row label="Parameters">{compact(m?.params)}{m?.trainable != null && m.params != null && m.trainable < m.params &&
            <span className="muted"> · {compact(m.trainable)} trained</span>}</Row>
          <Row label="Layers · width · heads">{m ? `${m.n_layers ?? '–'} · ${m.d_model ?? '–'} · ${m.n_heads ?? '–'}` : '–'}</Row>
          <Row label="Context">{m?.context != null ? `${m.context.toLocaleString('en-US')} tokens` : '–'}</Row>
          <Row label="Vocabulary">{m?.vocab_size != null ? `${m.vocab_size.toLocaleString('en-US')} tokens` : '–'}
            {m?.tokenizer && <span className="muted"> · {humanize(m.tokenizer)}</span>}</Row>
        </dl>

        <dl>
          <h4>Training</h4>
          <Row label="Steps">{ck.step != null ? ck.step.toLocaleString('en-US') : '–'}{ck.steps ? <span className="muted"> of {ck.steps.toLocaleString('en-US')}</span> : null}</Row>
          <Row label="Tokens per step">{perStep != null
            ? <>{compact(perStep)} <span className="muted">= {t!.batch_size} × {t!.accumulation ?? 1} × {t!.seq_len}</span></> : '–'}</Row>
          <Row label="Learning rate">{t?.learning_rate != null ? <>
            {t.learning_rate.toExponential(1)}
            <span className="muted"> · {t.schedule}{t.min_lr_ratio != null && t.schedule !== 'constant' ? `, to ${t.min_lr_ratio === 0 ? '0' : `${t.min_lr_ratio}×`}` : ''}
              {t.warmup_steps ? ` · ${t.warmup_steps} warm-up` : ''}</span></> : '–'}</Row>
          {m?.method && <Row label="Method">{m.method === 'lora' ? 'LoRA' : m.method}{t?.replay_fraction ? <span className="muted"> · {Math.round(t.replay_fraction * 100)}% earlier text mixed in</span> : null}</Row>}
          <Row label="Trained">{(ck.trained_at ?? ck.created_at).slice(0, 16).replace('T', ' ')}
            {ck.duration_s != null && <span className="muted"> · took {duration(ck.duration_s)}</span>}</Row>
        </dl>

        <dl>
          <h4>Results</h4>
          <Row label="Validation loss">{ck.valid_loss != null ? ck.valid_loss.toFixed(3) : '–'}</Row>
          <Row label="Bits per character">{results.bits_per_char != null ? <>{results.bits_per_char.toFixed(3)}
            {results.split && <span className="muted"> · {results.split}</span>}</> : <span className="muted">not measured</span>}</Row>
        </dl>
      </div>}
    </section>
  )
}

function PlannedRun({ run, runById, onOpenRun, onSelect, onStart }: {
  run: Run
  runById: Map<string, Run>
  onOpenRun: (run: string, step?: string) => void
  onSelect: (run: string, version: string | null) => void
  onStart: (phase: Phase) => void
}) {
  const from = run.start && runById.get(run.start.run)
  const fromCk = from?.checkpoints.find((c) => c.id === run.start!.version)
  return (
    <section className="card ck-details">
      <header className="ck-details-head">
        <div className="ck-title">
          <span className={`lane-icon lane-icon-${run.phase}`}><I.PhaseIcon phase={run.phase} size={18} /></span>
          <div>
          <h3>{run.name}</h3>
          <span className="muted small">{PHASE_BY_ID[run.phase].title} · not trained yet · </span>
          <span className="muted small">
            {from ? <>Starts from <button type="button" className="link" onClick={() => onSelect(from.id, fromCk?.id ?? null)}>
              {from.name}{fromCk ? ` · v${fromCk.number}` : ''}</button>{!fromCk && ' (its model once it is trained)'}</>
              : run.phase === 'pretraining' ? 'Builds its model from scratch.' : run.base_name ?? ''}
          </span>
          </div>
        </div>
        <div className="ck-actions">
          <button type="button" className="primary" onClick={() => onOpenRun(run.id)}>Open run</button>
          <NextRunButtons phase={run.phase} from="it once trained" onStart={onStart} />
        </div>
      </header>
    </section>
  )
}

/** Start the next phase from the shown checkpoint: one small button per phase that may follow. */
function NextRunButtons({ phase, from, onStart }: { phase: Phase; from: string; onStart: (phase: Phase) => void }) {
  return (
    <>
      {nextPhases(phase).map((ph) => (
        <button key={ph.id} type="button" title={`A new ${ph.title} run that starts from ${from}`} onClick={() => onStart(ph.id)}>
          <I.PhaseIcon phase={ph.id} size={14} /> {ph.id === 'annealing' ? 'Anneal' : ph.title}
        </button>
      ))}
    </>
  )
}

const FILES_SHOWN = 4

function Files({ files }: { files: Checkpoint['data']['files'] }) {
  const [all, setAll] = useState(false)
  if (!files.length) return <>–</>
  const total = files.reduce((a, f) => a + (f.size ?? 0), 0)
  const shown = all || files.length <= FILES_SHOWN + 1 ? files : files.slice(0, FILES_SHOWN)
  return (
    <>
      {shown.map((f) => (
        <span key={f.name} className="ck-file"><code>{f.name}</code>{f.size != null && <span className="muted"> {bytes(f.size)}</span>}</span>
      ))}
      {shown.length < files.length && (
        <button type="button" className="link small" onClick={() => setAll(true)}>
          {files.length - shown.length} more{total ? ` · ${bytes(total)} in all` : ''}
        </button>
      )}
    </>
  )
}

function duration(s: number): string {
  if (s < 90) return `${Math.round(s)} s`
  if (s < 5400) return `${Math.round(s / 60)} min`
  return `${(s / 3600).toFixed(1)} h`
}

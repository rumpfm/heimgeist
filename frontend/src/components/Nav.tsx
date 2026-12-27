// Navigation: the file explorer on the left (the files each run produced, by project), a tab per opened page
// above the main window, and the step bar of a run.

import { useCallback, useEffect, useMemo, useState } from 'react'
import { ConfirmDialog } from './ConfirmDialog'
import { OptionsMenu } from './Menu'
import { ExportDialog } from './ExportDialog'
import * as I from './icons'
import { api, type PluginInfo, type Project, type RunFile, type RunFit, type StepInfo, type StepStatus, type UmbrellaSummary } from '../api'
import { PHASES, PHASE_BY_ID } from '../phases'
import { PLUGINS_CHANGED } from './RunPodWindow'
import { fileHref, INFO_TITLE, infoVersion, summaryStep, summaryTitle, load, same, splitFileId, tabHref, type Tab } from '../tabs'

/** A file's icon by its type: weights, JSON / JSON Lines, anything else. */
function fileIcon(path: string, size = 16) {
  if (summaryStep(path) || infoVersion(path)) return <I.Dashboard size={size} />
  if (/\.(pt|pth)$/.test(path)) return <I.FileWeights size={size} />
  if (/\.jsonl$/.test(path)) return <I.Rows size={size} />
  if (/\.json$/.test(path)) return <I.FileData size={size} />
  if (/\.zip$/.test(path)) return <I.Archive size={size} />
  return <I.File size={size} />
}

// ==== tabs ==========================================================================================

export function TabBar({ tabs, active, umbrellas, runs, onClose }: {
  tabs: Tab[]
  active: Tab | null
  umbrellas: UmbrellaSummary[]
  runs: Project[]
  onClose: (t: Tab) => void
}) {
  const name = (uid: string | null | undefined) => umbrellas.find((u) => u.umbrella.id === uid)?.umbrella.name
  return (
    <div className="tabbar" role="tablist" aria-label="Open pages">
      {tabs.map((t) => {
        let label: string | undefined, sub: string, icon: React.ReactNode
        if (t.kind === 'c') {
          label = 'Chat Window'; sub = 'Interactions'; icon = <I.Chat size={15} />
        } else if (t.kind === 'x') {
          label = t.id === 'runpod' ? 'Configure RunPod' : t.id; sub = 'Plug-ins'; icon = <I.Cloud size={15} />
        } else if (t.kind === 'm') {
          label = 'Training Monitor'; sub = t.step ? runs.find((r) => r.id === t.step)?.name ?? 'Interactions' : 'Interactions'
          icon = <I.Activity size={15} />
        } else if (t.kind === 'u') {
          label = name(t.id); sub = 'Project overview'; icon = <I.Dashboard size={15} />
        } else if (t.kind === 'f') {
          const { run: rid, path } = splitFileId(t.id)
          const run = runs.find((r) => r.id === rid)
          const parts = path.split('/')
          label = run && (summaryStep(path) ? summaryTitle(summaryStep(path)!) : infoVersion(path) ? `${INFO_TITLE} · v${Number(infoVersion(path))}` : parts[parts.length - 1]); sub = `${run?.name} · ${parts.slice(0, -1).join('/')}`; icon = fileIcon(path, 15)
        } else {
          const run = runs.find((r) => r.id === t.id)
          label = run?.name; sub = `${run?.phase ? PHASE_BY_ID[run.phase].title : 'Run'} · ${name(run?.umbrella) ?? ''}`; icon = <I.PhaseIcon phase={run?.phase} size={15} />
        }
        if (!label) return null
        const on = !!active && same(active, t)
        return (
          <div key={`${t.kind}:${t.id}`} className={`tab tab-${t.kind}${on ? ' on' : ''}`} role="presentation">
            <a role="tab" aria-selected={on} href={tabHref(t)} title={`${label} · ${sub}`}>
              <span className="tab-icon" aria-hidden>{icon}</span>
              <span className="tab-text"><span className="tab-label">{label}</span><span className="tab-sub">{sub}</span></span>
            </a>
            <button type="button" className="tab-close" aria-label={`Close ${label}`} onClick={() => onClose(t)}><I.Close size={13} /></button>
          </div>
        )
      })}
    </div>
  )
}

// ==== the steps of a run ============================================================================

function StatusDot({ status }: { status?: StepStatus }) {
  if (!status?.implemented) return <span className="dot dot-planned" title="Planned" />
  if (status.errors) return <span className="dot dot-error" title={`${status.errors} problem(s)`} />
  if (status.saved && status.warnings) return <span className="dot dot-warning" title={`${status.warnings} warning(s)`} />
  if (status.saved) return <span className="dot dot-done" title="Saved" />
  return <span className="dot dot-open" title="Not saved yet" />
}

export function RunHeader({ run, umbrellaName, steps, step, statuses }: {
  run: Project
  umbrellaName: string | null
  steps: StepInfo[]
  step: StepInfo
  statuses: StepStatus[]
}) {
  return (
    <header className="run-header">
      <div className="run-ident">
        <span className="eyebrow">{run.phase ? `${PHASE_BY_ID[run.phase].title} run` : 'Run'}{umbrellaName && ` · ${umbrellaName}`}</span>
        <strong>{run.name}</strong>
        {run.based_on && <span className="muted small">from {run.based_on}</span>}
      </div>
      <ol className="stepbar">
        {steps.map((s, i) => (
          <li key={s.id}>
            <a href={`#/p/${run.id}/${s.id}`} className={`stepbar-link${s.id === step.id ? ' active' : ''}`}
              aria-current={s.id === step.id ? 'step' : undefined}>
              <span className="step-num">{i + 1}</span>
              <span>{s.title}</span>
              <StatusDot status={statuses.find((st) => st.id === s.id)} />
            </a>
          </li>
        ))}
      </ol>
    </header>
  )
}

// ==== the file explorer =============================================================================

const OPEN_KEY = 'heimgeist.explorer'

interface Dir { dirs: Map<string, Dir>; files: RunFile[] }

function tree(files: RunFile[]): Dir {
  const root: Dir = { dirs: new Map(), files: [] }
  for (const f of files) {
    const parts = f.path.split('/')
    let d = root
    for (const p of parts.slice(0, -1)) {
      if (!d.dirs.has(p)) d.dirs.set(p, { dirs: new Map(), files: [] })
      d = d.dirs.get(p)!
    }
    d.files.push(f)
  }
  return root
}

function size(n: number) {
  if (n >= 1 << 30) return `${(n / (1 << 30)).toFixed(1)} GB`
  if (n >= 1 << 20) return `${(n / (1 << 20)).toFixed(1)} MB`
  if (n >= 1 << 10) return `${(n / (1 << 10)).toFixed(0)} KB`
  return `${n} B`
}

// Folders in the order the steps make them; the rest after, by name.
const FOLDER_ORDER = ['artifacts', 'versions', 'base', 'data', 'tokenizer', 'architecture', 'training', 'evaluation', 'export']
const folderRank = (name: string) => { const i = FOLDER_ORDER.indexOf(name); return i < 0 ? FOLDER_ORDER.length : i }
const FOLDER_HINT: Record<string, string> = {
  artifacts: 'What each step produced, in its folder', versions: 'The saved checkpoints of this run; the one marked current is the model the run uses now',
  base: 'The model this run starts from', data: 'The prepared dataset', tokenizer: 'The learned tokenizer',
  architecture: 'The network design and its starting weights', training: 'The trained weights and the training log',
  evaluation: 'The measurements of the trained model', export: 'The model packed to run without Heimgeist',
  'artifacts/base/original': 'Text the starting model was trained on',
}

const byAge = (a: Project, b: Project) => a.created_at.localeCompare(b.created_at)

export interface NewProject { name: string; goal: string; description: string }

export function Explorer({ umbrellas, runs, active, refresh, onCreate, onRename, onDelete, onChanged }: {
  umbrellas: UmbrellaSummary[]
  runs: Project[]
  active: Tab | null
  refresh: number // changes when files may have changed
  onCreate: (p: NewProject) => Promise<unknown>
  onRename: (uid: string, name: string) => Promise<unknown>
  onDelete: (uid: string) => Promise<unknown>
  onChanged: () => void // a checkpoint was deleted or loaded
}) {
  const [creating, setCreating] = useState(false)
  const [menu, setMenu] = useState<string | null>(null) // the row whose options are open
  const [dropping, setDropping] = useState<{ run: string; version: string; busy: boolean; error: string | null } | null>(null)
  const [loading, setLoading] = useState<{ run: string; version: string; busy: boolean; error: string | null } | null>(null)
  const [renaming, setRenaming] = useState<string | null>(null)
  const [exporting, setExporting] = useState<string | null>(null) // the project whose export dialog is open
  const [training, setTraining] = useState(0) // runs training now, shown at the Training Monitor
  useEffect(() => {
    let alive = true
    const look = () => api.monitorRuns().then((rs) => { if (alive) setTraining(rs.filter((r) => r.status === 'running').length) }, () => {})
    look()
    const t = window.setInterval(look, 4000)
    return () => { alive = false; window.clearInterval(t) }
  }, [])
  const [plugins, setPlugins] = useState<PluginInfo[]>([]) // the Plug-ins section, with whether each is set up
  useEffect(() => {
    let alive = true
    const look = () => api.plugins().then((ps) => { if (alive) setPlugins(ps) }, () => {})
    look()
    window.addEventListener(PLUGINS_CHANGED, look)
    const t = window.setInterval(look, 15000)
    return () => { alive = false; window.clearInterval(t); window.removeEventListener(PLUGINS_CHANGED, look) }
  }, [])
  const [deleting, setDeleting] = useState<{ id: string; busy: boolean; error: string | null } | null>(null)
  const activeRun = active?.kind === 'f' ? splitFileId(active.id).run : active?.kind === 'p' ? active.id : null
  const activeFile = active?.kind === 'f' ? active.id : null
  const activeUmbrella = active?.kind === 'u' ? active.id : runs.find((r) => r.id === activeRun)?.umbrella ?? null

  const [open, setOpen] = useState<Record<string, boolean>>(() => load(OPEN_KEY, {}))
  useEffect(() => { localStorage.setItem(OPEN_KEY, JSON.stringify(open)) }, [open])
  const [files, setFiles] = useState<Record<string, RunFile[] | 'error'>>({})
  const [fits, setFits] = useState<Record<string, RunFit>>({}) // out-of-date steps, each checkpoint's model
  const [reload, setReload] = useState(0)

  // Folders open by default: the project and run shown, and the artifacts folder of every run.
  const isOpen = useCallback((key: string) => {
    if (key in open) return open[key]
    if (key.startsWith('u:')) return key.slice(2) === activeUmbrella
    if (key.startsWith('r:')) return key.slice(2) === activeRun
    if (key.endsWith('/artifacts')) return true
    return activeFile !== null && activeFile.startsWith(key.slice(2) + '/')
  }, [open, activeUmbrella, activeRun, activeFile])
  const toggle = (key: string) => setOpen((o) => ({ ...o, [key]: !isOpen(key) }))

  const shownRuns = useMemo(() => runs.filter((r) => isOpen(`u:${r.umbrella}`) && isOpen(`r:${r.id}`)).map((r) => r.id).join(','),
    [runs, isOpen])
  useEffect(() => {
    let cancelled = false
    for (const id of shownRuns.split(',').filter(Boolean)) {
      api.files(id).then((fs) => { if (!cancelled) setFiles((m) => ({ ...m, [id]: fs })) },
        () => { if (!cancelled) setFiles((m) => ({ ...m, [id]: 'error' })) })
      api.fit(id).then((f) => { if (!cancelled) setFits((m) => ({ ...m, [id]: f })) }, () => {})
    }
    return () => { cancelled = true }
  }, [shownRuns, refresh, reload])

  /** A row that opens and closes: with `href`, its name opens a page and only the arrow opens the row. */
  const folder = ({ id, label, icon, body, href, on, extra, title, className, item }: {
    id: string; label: React.ReactNode; icon: (open: boolean) => React.ReactNode; body: () => React.ReactNode
    href?: string; on?: boolean; extra?: React.ReactNode; title?: string; className?: string
    item?: string // a class for the whole entry (row and contents), with ' open' or ' closed' added
  }) => {
    const expanded = isOpen(id)
    const chevron = <I.ChevronRight size={14} className={`chevron${expanded ? ' open' : ''}`} />
    return (
      <li key={id} className={item ? `${item} ${expanded ? 'open' : 'closed'}` : undefined}>
        <div className={`ex-row ex-folder${on ? ' on' : ''}${className ? ` ${className}` : ''}${menu === id ? ' menu-open' : ''}`}>
          {href ? (
            <>
              <button type="button" className="ex-chevron" aria-expanded={expanded} aria-label={expanded ? 'Close' : 'Open'}
                onClick={() => toggle(id)}>{chevron}</button>
              <a href={href} className="ex-link" title={title}>{icon(expanded)}{label}</a>
            </>
          ) : (
            <button type="button" className="ex-toggle" aria-expanded={expanded} onClick={() => toggle(id)} title={title}>
              {chevron}{icon(expanded)}{label}
            </button>
          )}
          {extra}
        </div>
        {expanded && <ul className="ex-list">{body()}</ul>}
      </li>
    )
  }

  const dir = (run: string, d: Dir, prefix: string): React.ReactNode[] => [
    // artifacts/training is only the current model, which is also one of the checkpoints: shown there, once.
    ...[...d.dirs.entries()].filter(([name]) => !(prefix === 'artifacts/' && name === 'training')).sort(([a], [b]) => folderRank(a) - folderRank(b) || a.localeCompare(b)).map(([name, sub]) => {
      const isCk = prefix === 'versions/' && /^\d+$/.test(name)
      const out = prefix === 'artifacts/' ? fits[run]?.outputs[name] : undefined
      const ck = isCk ? fits[run]?.checkpoints[name] : undefined
      const hint = FOLDER_HINT[prefix + name] ?? FOLDER_HINT[name] ?? (isCk ? `Checkpoint v${Number(name)}` : undefined)
      const title = [hint, ck?.config,
        out?.status === 'stale' ? `Out of date: ${out.reason ?? 'the settings changed since.'}` : null,
      ].filter(Boolean).join('\n')
      return folder({
        id: `d:${run}/${prefix}${name}`,
        label: <>
          <span className="ex-name">{prefix === '' && name === 'versions' ? 'Training checkpoints' : name}</span>
          {prefix === 'versions/' && /^\d+$/.test(name) && <span className="ex-tag">v{Number(name)}</span>}
          {prefix === 'versions/' && sub.files.some((f) => f.current) && <span className="ex-tag">current</span>}
          {out?.status === 'stale' && <span className="ex-tag ex-tag-stale">out of date</span>}
        </>,
        icon: (open) => <span className="ex-icon"><I.FolderIcon name={name} parent={prefix} open={open} /></span>,
        body: () => dir(run, sub, `${prefix}${name}/`),
        title: title || undefined,
        extra: isCk ? (
          <OptionsMenu label="Checkpoint options" className="ex-options" open={menu === `d:${run}/${prefix}${name}`}
            onToggle={(o) => setMenu(o ? `d:${run}/${prefix}${name}` : null)} items={[
              ...(sub.files.some((f) => f.current) ? [] : [{
                label: 'Load checkpoint…', icon: <I.History size={14} />,
                onClick: () => setLoading({ run, version: name, busy: false, error: null }),
              }]),
              { label: `Delete v${Number(name)}…`, icon: <I.Trash size={14} />, danger: true,
                onClick: () => setDropping({ run, version: name, busy: false, error: null }) },
            ]} />
        ) : undefined,
      })
    }),
    ...d.files.sort((a, b) => a.path.localeCompare(b.path)).map((f) => {
      const id = `${run}/${f.path}`
      return (
        <li key={id}>
          <a href={fileHref(run, f.path)} className={`ex-row ex-file${activeFile === id ? ' on' : ''}`}
            title={`${f.what}\n${f.path} · ${size(f.size)}`}>
            <span className="ex-icon">{fileIcon(f.path)}</span>
            <span className={`ex-name${f.view ? ' ex-view' : ''}`}>{f.view === 'checkpoint' ? INFO_TITLE : f.view && f.step ? summaryTitle(f.step) : f.path.slice(prefix.length)}</span>
          </a>
        </li>
      )
    }),
  ]

  const runRow = (r: Project) => folder({
    id: `r:${r.id}`, href: `#/p/${r.id}/data`, on: active?.kind === 'p' && active.id === r.id,
    label: <span className="ex-name">{r.name}</span>,
    icon: () => <span className={`ex-icon ex-phase-icon ex-phase-${r.phase}`}><I.PhaseIcon phase={r.phase} /></span>,
    title: `Open the run “${r.name}” (${r.phase ? PHASE_BY_ID[r.phase].title : 'run'}); the arrow shows its files`,
    body: () => {
      const fs = files[r.id]
      if (fs === undefined) return <li className="ex-none">reading…</li>
      if (fs === 'error') return <li className="ex-none">could not be read</li>
      if (!fs.length) return <li className="ex-none">nothing produced yet</li>
      return dir(r.id, tree(fs), '')
    },
  })

  return (
    <nav className="sidebar explorer" aria-label="Projects and files">
      <a href="#/" className="brand">Heimgeist</a>
      <div className="ex-head">
        <span className="nav-phase">Projects</span>
        <button type="button" className="icon-button" title="New project" aria-label="New project" aria-expanded={creating}
          onClick={() => setCreating(!creating)}><I.Plus /></button>
        <button type="button" className="icon-button" title="Read the files again" aria-label="Read the files again"
          onClick={() => setReload((n) => n + 1)}><I.Refresh /></button>
      </div>
      {creating && <NewProjectForm onCancel={() => setCreating(false)}
        onCreate={(p) => onCreate(p).then(() => setCreating(false))} />}
      {!umbrellas.length && !creating && <p className="ex-none">No projects yet: + makes one.</p>}
      <ul className="ex-list ex-root">
        {umbrellas.map(({ umbrella: u }) => renaming === u.id ? (
          <li key={`u:${u.id}`}><RenameRow name={u.name} onCancel={() => setRenaming(null)}
            onSave={(n) => onRename(u.id, n).then(() => setRenaming(null))} /></li>
        ) : folder({
          id: `u:${u.id}`, href: `#/u/${u.id}`, on: active?.kind === 'u' && active.id === u.id, className: 'ex-project-row', item: 'ex-project-item',
          label: <>
            <span className="ex-name ex-project">{u.name}</span>
            <span className="ex-size">{size(umbrellas.find((x) => x.umbrella.id === u.id)?.storage ?? 0)}</span>
          </>,
          icon: (open) => <span className="ex-icon ex-icon-project"><I.Dashboard filled={open} /></span>,
          title: u.goal ? `Open the overview · ${u.goal}` : 'Open the project overview',
          body: () => {
            const mine = runs.filter((r) => r.umbrella === u.id)
            if (!mine.length) return <li className="ex-none">no runs yet: start one in the overview</li>
            return PHASES.map((ph) => {
              const of = mine.filter((r) => r.phase === ph.id).sort(byAge)
              if (!of.length) return null
              return (
                <li key={ph.id} className="ex-phase-group">
                  <span className={`ex-phase-label ex-phase-${ph.id}`}>{ph.title}</span>
                  <ul className="ex-list">{of.map(runRow)}</ul>
                </li>
              )
            })
          },
          extra: <OptionsMenu label="Project options" className="ex-options" open={menu === `u:${u.id}`}
            onToggle={(o) => setMenu(o ? `u:${u.id}` : null)} items={[
              { label: 'Rename', icon: <I.Pencil size={14} />, onClick: () => setRenaming(u.id) },
              { label: 'Export…', icon: <I.Package size={14} />, onClick: () => setExporting(u.id) },
              { label: 'Delete…', icon: <I.Trash size={14} />, danger: true,
                onClick: () => setDeleting({ id: u.id, busy: false, error: null }) },
            ]} />,
        }))}
      </ul>
      <div className="ex-bottom">
        <span className="nav-phase">Plug-ins</span>
        {plugins.map((pl) => (
          <a key={pl.id} href={`#/plugins/${pl.id}`} className={`ex-action${active?.kind === 'x' && active.id === pl.id ? ' on' : ''}`}>
            <I.Cloud /> {pl.title}
            <span className={`ex-plugin-dot${pl.ready && pl.tested ? ' ok' : pl.ready ? ' set' : ''}`}
              title={pl.ready && pl.tested ? 'Set up and tested' : pl.ready ? 'Set up, not tested yet' : 'Not set up yet'} />
          </a>
        ))}
        <span className="nav-phase">Interactions</span>
        <a href="#/chat" className={`ex-action${active?.kind === 'c' ? ' on' : ''}`}><I.Chat /> Chat Window</a>
        <a href="#/monitor" className={`ex-action${active?.kind === 'm' ? ' on' : ''}`}><I.Activity /> Training Monitor
          {training > 0 && <span className="ex-live" title={`${training} training now`}><span className="ex-live-dot" />{training}</span>}</a>
      </div>
      {exporting && (
        <ExportDialog project={exporting} projectName={umbrellas.find((x) => x.umbrella.id === exporting)?.umbrella.name ?? ''}
          onClose={() => setExporting(null)} />
      )}
      {dropping && (() => {
        const r = runs.find((x) => x.id === dropping.run)
        const vsize = files[dropping.run]
        const freed = Array.isArray(vsize)
          ? vsize.filter((f) => f.path.startsWith(`versions/${dropping.version}/`)).reduce((n, f) => n + f.size, 0) : null
        return (
          <ConfirmDialog title={`Delete ${r?.name ?? 'run'} · v${Number(dropping.version)}?`}
            confirmLabel={dropping.busy ? 'Deleting…' : 'Delete checkpoint'} busy={dropping.busy} error={dropping.error}
            onCancel={() => setDropping(null)}
            onConfirm={() => {
              setDropping({ ...dropping, busy: true })
              api.deleteVersion(dropping.run, dropping.version).then(
                () => { setDropping(null); setReload((n) => n + 1); onChanged() },
                (e: Error) => setDropping({ ...dropping, busy: false, error: e.message }))
            }}>
            <p>The saved checkpoint and its files are removed{freed ? <>, which frees at least {size(freed)}</> : null}.
              {' '}<strong>This cannot be undone.</strong></p>
            <p className="muted small">Runs that started from it keep their own copy; the run's current model stays.</p>
          </ConfirmDialog>
        )
      })()}
      {loading && (() => {
        const r = runs.find((x) => x.id === loading.run)
        const fs = files[loading.run]
        const cur = Array.isArray(fs) ? fs.find((f) => f.current)?.path.split('/')[1] : undefined
        return (
          <ConfirmDialog title={`Load ${r?.name ?? 'run'} · v${Number(loading.version)}?`}
            confirmLabel={loading.busy ? 'Loading…' : 'Load checkpoint'} busy={loading.busy} error={loading.error}
            onCancel={() => setLoading(null)}
            onConfirm={() => {
              setLoading({ ...loading, busy: true })
              api.restoreVersion(loading.run, loading.version).then(
                () => { setLoading(null); setReload((n) => n + 1); onChanged() },
                (e: Error) => setLoading({ ...loading, busy: false, error: e.message }))
            }}>
            <p>v{Number(loading.version)} becomes the run's current model, with the training settings it was trained
              with: Chat, the tests and export then use it.</p>
            <p className="muted small">{cur ? `The current model stays saved as v${Number(cur)}.` : 'Every checkpoint stays saved.'}</p>
          </ConfirmDialog>
        )
      })()}
      {deleting && (() => {
        const u = umbrellas.find((x) => x.umbrella.id === deleting.id)?.umbrella
        if (!u) return null
        const n = runs.filter((r) => r.umbrella === u.id).length
        return (
          <ConfirmDialog title={`Delete “${u.name}”?`} confirmLabel={deleting.busy ? 'Deleting…' : 'Delete project'}
            busy={deleting.busy} error={deleting.error} typeToConfirm="delete" onCancel={() => setDeleting(null)}
            onConfirm={() => {
              setDeleting({ ...deleting, busy: true })
              onDelete(u.id).then(() => setDeleting(null),
                (e: Error) => setDeleting({ ...deleting, busy: false, error: e.message }))
            }}>
            <p>{n ? <>This removes all {n} run{n === 1 ? '' : 's'} of the project with their settings, the copies of your
              uploaded files, the prepared data and every checkpoint.</> : 'This removes the project.'}{' '}
              <strong>This cannot be undone.</strong></p>
            <p className="muted small">Your original files and packages you saved elsewhere are not touched.</p>
          </ConfirmDialog>
        )
      })()}
    </nav>
  )
}

/** A project's name as a field: Enter saves, Escape or leaving the field without a change cancels. */
function RenameRow({ name, onSave, onCancel }: { name: string; onSave: (name: string) => Promise<unknown>; onCancel: () => void }) {
  const [value, setValue] = useState(name)
  const [error, setError] = useState<string | null>(null)
  const save = () => {
    const v = value.trim()
    if (!v || v === name) return onCancel()
    onSave(v).catch((e: Error) => setError(e.message))
  }
  return (
    <div className="ex-rename">
      <I.Project className="ex-icon ex-icon-project" />
      <input autoFocus value={value} maxLength={100} aria-label="Project name" onFocus={(e) => e.target.select()}
        onChange={(e) => setValue(e.target.value)} onBlur={save}
        onKeyDown={(e) => { if (e.key === 'Enter') save(); if (e.key === 'Escape') onCancel() }} />
      {error && <p className="error small">{error}</p>}
    </div>
  )
}

/** The new-project dialogue, in the explorer: name, goal, an optional description. Escape cancels. */
function NewProjectForm({ onCreate, onCancel }: { onCreate: (p: NewProject) => Promise<unknown>; onCancel: () => void }) {
  const [form, setForm] = useState<NewProject>({ name: '', goal: '', description: '' })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  return (
    <form className="ex-dialog" aria-label="New project"
      onKeyDown={(e) => { if (e.key === 'Escape') onCancel() }}
      onSubmit={(e) => {
        e.preventDefault()
        if (!form.name.trim() || busy) return
        setBusy(true)
        onCreate(form).catch((err: Error) => { setError(err.message); setBusy(false) })
      }}>
      <label className="field-label" htmlFor="np-name">Name</label>
      <input id="np-name" autoFocus value={form.name} maxLength={100} placeholder="e.g. Pygeist"
        onChange={(e) => setForm({ ...form, name: e.target.value })} />
      <label className="field-label" htmlFor="np-goal">Goal</label>
      <textarea id="np-goal" rows={2} value={form.goal} maxLength={300} placeholder="e.g. A small model that answers Python questions"
        onChange={(e) => setForm({ ...form, goal: e.target.value })} />
      <label className="field-label" htmlFor="np-desc">Description <span className="muted">optional</span></label>
      <textarea id="np-desc" rows={2} value={form.description} maxLength={4000}
        onChange={(e) => setForm({ ...form, description: e.target.value })} />
      {error && <p className="error small">{error}</p>}
      <div className="ex-dialog-actions">
        <button type="button" className="small" onClick={onCancel}>Cancel</button>
        <button type="submit" className="primary small" disabled={!form.name.trim() || busy}>Create</button>
      </div>
    </form>
  )
}

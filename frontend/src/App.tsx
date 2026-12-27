import { useCallback, useEffect, useState } from 'react'
import { api, type Project, type ProjectDetail, type StepInfo, type UmbrellaSummary } from './api'
import { Explorer, RunHeader, TabBar } from './components/Nav'
import { Inspector } from './components/Inspector'
import { CheckpointInfoPage } from './components/CheckpointInfo'
import { GuideButton } from './components/Guide'
import { StepSummary } from './components/StepSummary'
import { ChatWindow } from './components/Chat'
import { TrainingMonitor } from './components/TrainingMonitor'
import { RunPodWindow } from './components/RunPodWindow'
import { infoVersion, readRoute, summaryStep, splitFileId, useTabs, type Tab } from './tabs'
import { Overview } from './components/Overview'
import { StepView } from './components/StepView'

// Routes: #/                   -> nothing open (projects are made and opened in the explorer)
//         #/u/<projectId>      -> a project's overview: its runs and checkpoints
//         #/p/<runId>/<stepId> -> a step of a run (in the code a run is a Project, a project an Umbrella)
//         #/chat, #/monitor[/<runId>] -> the interactions: chat window and training monitor
//         #/plugins/runpod     -> a plug-in's window (Configure RunPod)
function useHashRoute(): [string[], (path: string, replace?: boolean) => void] {
  const [parts, setParts] = useState(read)
  useEffect(() => {
    const on = () => setParts(read())
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  const navigate = useCallback((path: string, replace = false) => {
    if (replace) window.location.replace(`#${path}`)
    else window.location.hash = path
  }, [])
  return [parts, navigate]
}

const read = readRoute

type Kind = Project['kind']
const forProject = (steps: StepInfo[], task: string, kind: Kind) =>
  steps.filter((s) => (!s.tasks || s.tasks.includes(task)) && (!s.kinds || s.kinds.includes(kind)))

/** The main window with no tab open. */
function Empty({ hasProjects }: { hasProjects: boolean }) {
  return (
    <div className="empty-main">
      <h1 className="brand-title">Heimgeist</h1>
      <p className="muted">{hasProjects
        ? 'Open a project overview or a file from the left.'
        : 'Start with + (New project) on the left.'}</p>
    </div>
  )
}

export default function App() {
  const [route, navigate] = useHashRoute()
  const [steps, setSteps] = useState<StepInfo[] | null>(null)
  const [projects, setProjects] = useState<Project[]>([]) // every run
  const [umbrellas, setUmbrellas] = useState<UmbrellaSummary[]>([])
  const [detail, setDetail] = useState<ProjectDetail | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [filesTick, setFilesTick] = useState(0) // the explorer reads the files again when this changes
  const [renamed, setRenamed] = useState(0) // an open overview reads its project again when this changes

  const [kind, id, stepId] = route
  const { tabs, close, keep } = useTabs()

  const refreshLists = useCallback(() => Promise.all([api.umbrellas(), api.projects()]).then(
    ([u, p]) => {
      setUmbrellas(u)
      setProjects(p)
      setFilesTick((n) => n + 1)
      keep(new Set(u.map((x) => x.umbrella.id)), new Set(p.map((x) => x.id)))
    },
    () => setError('Heimgeist could not reach its backend. Please restart the app.'),
  ), [keep])

  useEffect(() => {
    api.steps().then(setSteps, () => setError('Heimgeist could not reach its backend. Please restart the app.'))
    refreshLists()
  }, [refreshLists])

  const refreshDetail = useCallback(() => {
    if (kind !== 'p' || !id) return
    api.project(id).then(setDetail, () => { setDetail(null); navigate('/') })
  }, [kind, id, navigate])

  useEffect(() => { refreshDetail() }, [refreshDetail])

  if (error) return <div className="fatal"><div className="banner banner-error">{error}</div></div>
  if (!steps) return <div className="fatal muted">Loading…</div>

  const openRun = (runId: string, step?: string) => navigate(`/p/${runId}/${step ?? 'data'}`)
  const umbrellaOf = (uid: string | null | undefined) => umbrellas.find((u) => u.umbrella.id === uid)?.umbrella ?? null
  const fileId = kind === 'f' ? route.slice(1).map(decodeURIComponent).join('/') : null
  const active: Tab | null = kind === 'plugins' && id ? { kind: 'x', id } : kind === 'chat' ? { kind: 'c', id: 'chat' } : kind === 'monitor' ? { kind: 'm', id: 'monitor', step: id } : kind === 'u' && id ? { kind: 'u', id } : kind === 'p' && id ? { kind: 'p', id }
    : fileId ? { kind: 'f', id: fileId } : null

  const frame = (body: React.ReactNode) => (
    <div className="shell">
      <Explorer umbrellas={umbrellas} runs={projects} active={active} refresh={filesTick}
        onCreate={(form) => api.createUmbrella(form).then((u) => { refreshLists(); navigate(`/u/${u.id}`) })}
        onChanged={() => { setRenamed((n) => n + 1); refreshLists() }}
        onRename={(uid, name) => api.changeUmbrella(uid, { name }).then(() => { setRenamed((n) => n + 1); return refreshLists() })}
        onDelete={(uid) => api.deleteUmbrella(uid).then(() => {
          const gone = active && (active.kind === 'u' ? active.id === uid
            : projects.find((r) => r.id === (active.kind === 'f' ? splitFileId(active.id).run : active.id))?.umbrella === uid)
          if (gone) navigate('/')
          return refreshLists()
        })} />
      <div className="main-col">
        <TabBar tabs={tabs} active={active} umbrellas={umbrellas} runs={projects} onClose={close} />
        <GuideButton />
        <main className="content">{body}</main>
      </div>
    </div>
  )

  if (kind === 'chat') return frame(<ChatWindow />)
  if (kind === 'plugins' && id === 'runpod') return frame(<RunPodWindow />)
  if (kind === 'monitor') {
    return frame(<TrainingMonitor run={id ?? null} onPick={(r) => navigate(`/monitor/${r}`)}
      onOpenRun={(r) => { refreshLists(); openRun(r) }} />)
  }


  if (kind === 'u' && id) {
    return frame(<Overview key={`${id}:${renamed}`} umbrellaId={id} onOpenRun={openRun} onChanged={refreshLists}
      onDeleted={() => { refreshLists(); navigate('/') }} />)
  }

  if (fileId) {
    const { run, path } = splitFileId(fileId)
    const summaryOf = summaryStep(path)
    const infoOf = infoVersion(path)
    const runName = projects.find((p) => p.id === run)?.name ?? run
    if (infoOf) return frame(<CheckpointInfoPage key={fileId} run={run} version={infoOf} runName={runName} />)
    return frame(summaryOf
      ? <StepSummary key={fileId} run={run} step={summaryOf} runName={projects.find((p) => p.id === run)?.name ?? run} />
      : <Inspector key={fileId} run={run} path={path} runName={projects.find((p) => p.id === run)?.name ?? run} />)
  }

  if (kind !== 'p' || !id) {
    return frame(<Empty hasProjects={umbrellas.length > 0} />)
  }

  // The run list is already loaded; use it until the details arrive so the page never flickers.
  const currentProject = detail?.project.id === id ? detail.project : (projects.find((p) => p.id === id) ?? null)
  if (!currentProject) return <div className="fatal muted">Loading…</div>
  const umbrella = (detail?.project.id === id ? detail.umbrella : null) ?? umbrellaOf(currentProject.umbrella)
  const task = currentProject.task.type
  const visible = forProject(steps, task, currentProject.kind)
  const stepIndex = Math.max(0, visible.findIndex((s) => s.id === stepId))
  const step = visible[stepIndex]

  return frame(
    <>
      <RunHeader run={currentProject} umbrellaName={umbrella?.name ?? null} steps={visible} step={step}
        statuses={detail?.project.id === id ? detail.steps : []} />
      <StepView key={`${id}/${step.id}/${renamed}`} projectId={id} task={task} kind={currentProject.kind} step={step}
        index={stepIndex} onSaved={() => { refreshDetail(); refreshLists() }} onSubsteps={() => {}} />
      <div className="pager">
        {stepIndex > 0 && (
          <button type="button" onClick={() => navigate(`/p/${id}/${visible[stepIndex - 1].id}`)}>
            ← {visible[stepIndex - 1].title}
          </button>
        )}
        {stepIndex < visible.length - 1 && (
          <button type="button" className="next" onClick={() => navigate(`/p/${id}/${visible[stepIndex + 1].id}`)}>
            {visible[stepIndex + 1].title} →
          </button>
        )}
        {stepIndex === visible.length - 1 && umbrella && (
          <button type="button" className="next" onClick={() => navigate(`/u/${umbrella.id}`)}>Project overview →</button>
        )}
      </div>
    </>,
  )
}

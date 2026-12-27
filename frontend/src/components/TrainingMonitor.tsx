// The Training Monitor: one run's training as it happens (or as it went): progress, how fast it reads and how
// hard the computer works, the loss to explore, checkpoints and what the model writes.

import { useEffect, useMemo, useState } from 'react'
import { api, type MonitorRun, type MonitorState, type PerfReading, type TrainHistory } from '../api'
import { InteractiveChart, type Rule, type Series, type XY } from '../charts/InteractiveChart'
import { fmtCompact, fmtInt } from '../charts/util'
import { PHASE_BY_ID } from '../phases'
import { ReportPanels } from './panels/ReportPanels'
import { VersionsPanel } from './VersionsPanel'
import { ConfirmDialog } from './ConfirmDialog'
import * as I from './icons'

const LIVE_MS = 1500 // how often a running training is read
const IDLE_MS = 8000 // how often a finished one is looked at (it may start again)

type XUnit = 'step' | 'tokens' | 'time'

function clock(s: number): string {
  if (!Number.isFinite(s) || s < 0) return '–'
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  const sec = Math.floor(s % 60)
  if (h) return `${h} h ${String(m).padStart(2, '0')} min`
  if (m) return `${m} min ${String(sec).padStart(2, '0')} s`
  return `${sec} s`
}
const shortClock = (s: number) => {
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  const sec = Math.floor(s % 60)
  return h ? `${h}:${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}` : `${m}:${String(sec).padStart(2, '0')}`
}
function bytes(n: number | null | undefined): string {
  if (n == null) return '–'
  if (n >= 2 ** 30) return `${(n / 2 ** 30).toFixed(2)} GB`
  if (n >= 2 ** 20) return `${(n / 2 ** 20).toFixed(0)} MB`
  return `${Math.max(1, Math.round(n / 1024))} KB`
}
const at = (iso: string | number) => new Date(typeof iso === 'number' ? iso * 1000 : iso)
  .toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
const lastOf = <T,>(xs: T[], pick: (x: T) => number | null | undefined) => {
  for (let i = xs.length - 1; i >= 0; i--) {
    const v = pick(xs[i])
    if (v != null) return v
  }
  return null
}

/** Seconds since the start at a step, read from the performance readings (which carry both). */
function timeAtStep(h: TrainHistory): (step: number) => number {
  const perf = (h.perf ?? []).filter((p) => p.step > 0)
  if (perf.length < 2) {
    const per = h.steps_done ? h.seconds / h.steps_done : h.seconds_per_step || 0
    return (s) => s * per
  }
  return (s) => {
    let i = perf.findIndex((p) => p.step >= s)
    if (i < 0) i = perf.length - 1
    if (i === 0) i = 1
    const a = perf[i - 1]
    const b = perf[i]
    return a.t + ((s - a.step) / Math.max(1, b.step - a.step)) * (b.t - a.t)
  }
}

export function TrainingMonitor({ run, onPick, onOpenRun }: {
  run: string | null; onPick: (run: string) => void; onOpenRun: (run: string) => void // e.g. annealing started from a version
}) {
  const [runs, setRuns] = useState<MonitorRun[] | null>(null)
  const [state, setState] = useState<MonitorState | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [now, setNow] = useState(() => Date.now())
  const chosen = run ?? runs?.[0]?.run ?? null

  useEffect(() => {
    let alive = true
    const look = () => api.monitorRuns().then((r) => { if (alive) setRuns(r) }, (e: Error) => { if (alive) setError(e.message) })
    look()
    const t = window.setInterval(look, 4000)
    return () => { alive = false; window.clearInterval(t) }
  }, [])

  useEffect(() => {
    if (!chosen) return
    let alive = true
    let timer = 0
    const read = () => api.monitor(chosen).then((s) => {
      if (!alive) return
      setState(s)
      setError(null)
      timer = window.setTimeout(read, s.status === 'running' ? LIVE_MS : IDLE_MS)
    }, (e: Error) => {
      if (!alive) return
      setError(e.message)
      timer = window.setTimeout(read, IDLE_MS)
    })
    read()
    return () => { alive = false; window.clearTimeout(timer) }
  }, [chosen])

  const running = state?.status === 'running'
  useEffect(() => {
    if (!running) return
    const t = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(t)
  }, [running])

  const groups = useMemo(() => {
    const out: { project: string; name: string; items: MonitorRun[] }[] = []
    for (const r of runs ?? []) {
      const g = out.find((x) => x.project === r.project)
      if (g) g.items.push(r)
      else out.push({ project: r.project, name: r.project_name, items: [r] })
    }
    return out
  }, [runs])

  return (
    <div className="monitor">
      <header className="monitor-head">
        <div>
          <p className="eyebrow">Interactions</p>
          <h1>Training Monitor</h1>
        </div>
        {runs && runs.length > 0 && (
          <label className="monitor-pick">
            <span className="muted small">Run</span>
            <select value={chosen ?? ''} onChange={(e) => onPick(e.target.value)}>
              {groups.map((g) => (
                <optgroup key={g.project} label={g.name}>
                  {g.items.map((r) => (
                    <option key={r.run} value={r.run}>
                      {r.status === 'running' ? '● ' : ''}{r.run_name}{r.phase ? ` · ${PHASE_BY_ID[r.phase].title}` : ''}
                      {r.status === 'running' ? ' · training' : r.status === 'stopped' ? ' · stopped' : ''}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </label>
        )}
      </header>
      {error && <div className="banner banner-error">{error}</div>}
      {runs && runs.length === 0 && (
        <div className="card monitor-empty">
          <I.Activity size={22} />
          <p>Nothing has trained yet. Start training in the Training step of a run; it shows up here while it learns.</p>
        </div>
      )}
      {chosen && state?.run !== chosen && !error && <p className="muted">Reading…</p>}
      {state && state.run === chosen && <RunMonitor key={state.run} state={state} now={now} onOpenRun={onOpenRun} />}
    </div>
  )
}

function RunMonitor({ state, now, onOpenRun }: { state: MonitorState; now: number; onOpenRun: (run: string) => void }) {
  const [unit, setUnit] = useState<XUnit>('step')
  const [xd, setXd] = useState<[number, number] | null>(null)
  const d = state.data
  const job = state.job
  const running = state.status === 'running'

  if (!d) {
    return (
      <>
        <StatusLine state={state} />
        <p className="muted">{running ? 'Getting ready: reading the data and building the model…' : 'No training to show.'}</p>
      </>
    )
  }
  const h = d.history
  const perf: PerfReading[] = h.perf ?? []
  const tAt = timeAtStep(h)
  const toX = (step: number) => (unit === 'step' ? step : unit === 'tokens' ? step * d.tokens_per_step : tAt(step))
  const fmtX = unit === 'step' ? (v: number) => fmtInt(v) : unit === 'tokens' ? fmtCompact : shortClock
  const xFull: [number, number] = [0, unit === 'time' ? Math.max(h.seconds, tAt(h.steps_done)) : toX(d.steps)]

  // ---- the figures at a glance
  const started = job ? at(job.started_at) : null
  const sinceStart = running && job ? (now - new Date(job.started_at).getTime()) / 1000 : h.seconds
  const left = running && h.seconds_per_step ? h.seconds_per_step * (d.steps - h.steps_done) : null
  const tpsNow = lastOf(perf, (p) => p.tokens_per_s)
  const tpsMean = h.seconds ? h.tokens_seen / h.seconds : null
  const best = h.evals.length ? h.evals.reduce((a, b) => (b.valid < a.valid ? b : a)) : null
  const last = h.evals[h.evals.length - 1]
  const rss = lastOf(perf, (p) => p.rss) ?? state.system.rss
  const devMem = lastOf(perf, (p) => p.device_mem)
  const gpuNow = running ? lastOf(perf, (p) => p.gpu) : state.system.gpu
  const cpuNow = lastOf(perf, (p) => p.cpu)
  const progress = d.steps ? h.steps_done / d.steps : 0

  // ---- loss
  const lossSeries: Series[] = [
    { id: 'train', label: 'Training loss', color: 'var(--series-1)',
      points: h.points.map((p) => ({ x: toX(p.step), y: p.train })) },
    { id: 'valid', label: 'Validation loss', color: 'var(--series-2)', dots: true,
      points: h.evals.map((e) => ({ x: toX(e.step), y: e.valid })) },
    { id: 'train-eval', label: 'Training loss, measured', color: 'var(--info)', dots: true, hidden: true,
      points: h.evals.map((e) => ({ x: toX(e.step), y: e.train })) },
  ]
  const rules: Rule[] = []
  if (d.uniform) rules.push({ at: d.uniform, label: `Uniform guessing ${d.uniform.toFixed(2)}`, color: 'var(--muted)' })
  if (d.reference != null) rules.push({ at: d.reference, label: `Base model ${d.reference.toFixed(2)}`, color: 'var(--warning)' })
  const vrules: Rule[] = [
    ...h.snapshots.map((s) => ({ at: toX(s), label: `Epoch snapshot at step ${fmtInt(s)}`, color: 'var(--tip)', dashed: true })),
    ...(h.checkpoint_step ? [{ at: toX(h.checkpoint_step), label: `Checkpoint to continue from: step ${fmtInt(h.checkpoint_step)}`, color: 'var(--info)', dashed: true }] : []),
    ...(h.best_step != null ? [{ at: toX(h.best_step), label: `Lowest validation loss: step ${fmtInt(h.best_step)}`, color: 'var(--series-2)' }] : []),
  ]
  const lrSeries: Series[] = [{ id: 'lr', label: 'Learning rate', color: 'var(--series-1)',
    points: h.points.map((p) => ({ x: toX(p.step), y: p.lr })) }]
  const normSeries: Series[] = [{ id: 'norm', label: 'Gradient norm', color: 'var(--warning)',
    points: h.points.map((p) => ({ x: toX(p.step), y: p.grad_norm })) }]

  // ---- the computer
  const byTime = (pick: (p: PerfReading) => number | null | undefined, scale = 1): XY[] =>
    perf.flatMap((p) => { const v = pick(p); return v == null ? [] : [{ x: p.t, y: v / scale }] })
  const tps: Series[] = [{ id: 'tps', label: 'Tokens per second', color: 'var(--series-1)', points: byTime((p) => p.tokens_per_s) }]
  const memory: Series[] = [
    { id: 'rss', label: 'Heimgeist process', color: 'var(--series-1)', points: byTime((p) => p.rss, 2 ** 30) },
    { id: 'dev', label: `PyTorch on ${d.device_label}`, color: 'var(--series-2)', points: byTime((p) => p.device_mem, 2 ** 30) },
    { id: 'gpumem', label: 'GPU memory in use (all apps)', color: 'var(--info)', hidden: true, points: byTime((p) => p.gpu_mem, 2 ** 30) },
  ].filter((s) => s.points.length > 0)
  const use: Series[] = [
    { id: 'gpu', label: 'GPU', color: 'var(--tip)', points: byTime((p) => p.gpu) },
    { id: 'cpu', label: 'CPU (100 % = one core)', color: 'var(--warning)', points: byTime((p) => p.cpu) },
  ].filter((s) => s.points.length > 0)
  const perfFull: [number, number] = [0, Math.max(1, h.seconds)]

  const samples = { type: 'samples', title: 'What the model writes', substep: null, help: null,
    data: { samples: [...h.samples].reverse().map((s) => ({ ...s.text, label: `Step ${fmtInt(s.step)}` })) } }

  return (
    <>
      <StatusLine state={state} progress={progress} />

      <div className="monitor-kpis">
        <Kpi label="Step" value={`${fmtInt(h.steps_done)}`} sub={`of ${fmtInt(d.steps)} · ${(progress * 100).toFixed(1)} %`} />
        <Kpi label={running ? 'Time since start' : 'Training time'} value={clock(sinceStart)} sub={started ? `started ${started}` : undefined} />
        <Kpi label="Time left" value={left != null ? clock(left) : running ? '…' : '–'}
          sub={left != null ? `finishes around ${at((now / 1000) + left)}` : undefined} />
        <Kpi label="Tokens per second" value={tpsNow != null ? fmtInt(tpsNow) : '–'}
          sub={tpsMean ? `mean ${fmtInt(tpsMean)} · ${fmtCompact(h.tokens_seen)} read` : undefined} />
        <Kpi label="Validation loss" value={last ? last.valid.toFixed(3) : '–'}
          sub={best ? `lowest ${best.valid.toFixed(3)} at step ${fmtInt(best.step)} · perplexity ${Math.exp(Math.min(best.valid, 50)).toFixed(1)}` : undefined} />
        <Kpi label="Memory" value={bytes(rss)} sub={devMem != null ? `${bytes(devMem)} by PyTorch on ${d.device_label}${d.device_memory ? ` of ${bytes(d.device_memory)}` : ''}` : 'this process'} />
        <Kpi label={running ? 'GPU use' : 'GPU use now'} value={gpuNow != null ? `${Math.round(gpuNow)} %` : '–'}
          sub={cpuNow != null ? `CPU ${Math.round(cpuNow)} % (100 % = one core)` : d.device_label} />
        <Kpi label="Checkpoints" value={`${state.checkpoints.length}`}
          sub={h.checkpoint_step && h.checkpoint_time ? `to continue from: step ${fmtInt(h.checkpoint_step)} at ${at(h.checkpoint_time)}`
            : h.snapshots.length ? `${h.snapshots.length} epoch snapshots in this run` : 'saved versions of this run'} />
      </div>

      <section className="card panel monitor-chart">
        <header className="panel-header">
          <h3>Loss</h3>
          <div className="segmented" role="group" aria-label="x axis">
            {(['step', 'tokens', 'time'] as const).map((u) => (
              <button key={u} type="button" className={unit === u ? 'on' : ''} onClick={() => { setUnit(u); setXd(null) }}>
                {u === 'step' ? 'Steps' : u === 'tokens' ? 'Tokens' : 'Time'}</button>
            ))}
          </div>
        </header>
        <InteractiveChart key={`loss-${unit}`} series={lossSeries} rules={rules} vrules={vrules} height={320}
          fmtX={fmtX} fmtY={(v) => v.toFixed(v < 1 ? 3 : 2)} xLabel={unit === 'step' ? 'Step' : unit === 'tokens' ? 'Tokens' : 'Time'}
          yLabel="Loss" xFull={xFull} xDomain={xd} onXDomain={setXd} />
        <div className="monitor-sub-charts">
          <div>
            <h4>Learning rate</h4>
            <InteractiveChart compact key={`lr-${unit}`} series={lrSeries} height={150} fmtX={fmtX} logAllowed={false}
              fmtY={(v) => (v === 0 ? '0' : v.toExponential(1))} xLabel="" yLabel="Learning rate" xFull={xFull} xDomain={xd} onXDomain={setXd} />
          </div>
          <div>
            <h4>Gradient norm</h4>
            <InteractiveChart compact key={`gn-${unit}`} series={normSeries} height={150} fmtX={fmtX}
              fmtY={(v) => v.toFixed(2)} xLabel="" yLabel="Gradient norm" xFull={xFull} xDomain={xd} onXDomain={setXd} />
          </div>
        </div>
        <p className="muted small">Zoom and move one chart, and the others follow. Lines: <span className="monitor-key dashed tip" /> epoch
          snapshot · <span className="monitor-key dashed info" /> checkpoint to continue from · <span className="monitor-key s2" /> lowest validation loss.</p>
      </section>

      <section className="monitor-perf">
        <div className="card panel">
          <header className="panel-header"><h3>Tokens per second</h3></header>
          {tps[0].points.length > 1
            ? <InteractiveChart compact series={tps} height={190} fmtX={shortClock} fmtY={(v) => fmtCompact(v)} xLabel="Time" yLabel="Tokens per second" xFull={perfFull} logAllowed={false} />
            : <p className="muted small">Readings appear every few seconds while training runs.</p>}
        </div>
        <div className="card panel">
          <header className="panel-header"><h3>Memory</h3></header>
          {memory.length && memory[0].points.length > 1
            ? <InteractiveChart compact series={memory} height={190} fmtX={shortClock} fmtY={(v) => `${v.toFixed(v < 1 ? 2 : 1)} GB`} xLabel="Time" yLabel="Memory" xFull={perfFull} logAllowed={false} />
            : <p className="muted small">Readings appear every few seconds while training runs.</p>}
        </div>
        <div className="card panel">
          <header className="panel-header"><h3>Use</h3></header>
          {use.length && use[0].points.length > 1
            ? <InteractiveChart compact series={use} height={190} fmtX={shortClock} fmtY={(v) => `${Math.round(v)} %`} xLabel="Time" yLabel="Use" xFull={perfFull} logAllowed={false} />
            : <p className="muted small">{use.length ? 'Readings appear every few seconds while training runs.' : 'This computer does not report GPU use.'}</p>}
        </div>
      </section>

      <div className="monitor-two">
        <div className="monitor-versions">
          {state.resume && (
            <p className="small monitor-resume"><I.History size={14} /> Stopped at step {fmtInt(state.resume.step)} of {fmtInt(state.resume.steps)}
              {state.resume.saved_at ? ` (saved ${at(state.resume.saved_at)})` : ''}: starting training again with the same settings continues from there.</p>
          )}
          <VersionsPanel projectId={state.run} phase={state.phase} umbrella={state.project} busy={running}
            refresh={`${state.status}/${state.checkpoints.length}/${state.checkpoints[0]?.id ?? ''}`}
            onOpenProject={(p) => onOpenRun(p.id)}
            onRestored={() => { /* the next reading shows it */ }} />
        </div>
        <section className="card panel">
          <header className="panel-header"><h3>Setup</h3></header>
          <dl className="monitor-setup">
            <dt>Hardware</dt><dd>{d.device_label}</dd>
            <dt>{d.remote ? 'Machine' : 'Computer'}</dt><dd>{d.machine}{d.remote?.cost != null ? ` · cost about $${d.remote.cost.toFixed(2)}` : ''}</dd>
            <dt>Number format</dt><dd>{d.precision ?? '–'}</dd>
            <dt>Per step</dt><dd>{fmtInt(d.tokens_per_step)} tokens ({d.batch_size} × {d.seq_len}{d.tokens_per_step !== d.batch_size * d.seq_len ? `, ${d.tokens_per_step / (d.batch_size * d.seq_len)} batches` : ''})</dd>
            <dt>Peak learning rate</dt><dd>{d.learning_rate != null ? d.learning_rate.toExponential(1) : '–'}</dd>
            {running && !d.remote && <><dt>Awake</dt><dd>{d.awake ? 'The computer is kept awake' : 'The computer may sleep'}</dd></>}
            {running && d.remote && <><dt>Awake</dt><dd>Not needed: the machine trains on if this computer sleeps or Heimgeist closes</dd></>}
          </dl>
          <a className="link small" href={`#/p/${state.run}/training`}>Training settings of this run →</a>
        </section>
      </div>

      {h.samples.length > 0 && <ReportPanels panels={[samples]} projectId={state.run} stepId="training" />}
    </>
  )
}

function StatusLine({ state, progress }: { state: MonitorState; progress?: number }) {
  const job = state.job
  const running = state.status === 'running'
  const h = state.data?.history
  const [stopping, setStopping] = useState(false)
  const [ending, setEnding] = useState<{ busy: boolean; error: string | null } | null>(null)
  const remote = state.remote
  const terminate = async () => {
    setEnding({ busy: true, error: null })
    try {
      await api.terminateRun(state.run)
      setEnding(null)
    } catch (e) {
      setEnding({ busy: false, error: (e as Error).message })
    }
  }
  const label = running ? 'Training' : state.status === 'stopped' ? 'Stopped' : h?.diverged ? 'Diverged'
    : job?.status === 'failed' ? 'Failed' : 'Finished'
  return (
    <div className={`card monitor-status status-${running ? 'running' : state.status}`}>
      <span className="monitor-pill">{running && <span className="ex-live-dot" />}{label}</span>
      <div className="monitor-status-text">
        <span><strong>{state.run_name}</strong>{state.phase ? <span className="muted"> · {PHASE_BY_ID[state.phase].title}</span> : null}</span>
        <span className="muted small">{running ? job?.message : job?.status === 'failed' ? job.error
          : h?.stopped_early ? `Stopped at step ${fmtInt(h.steps_done)}` : h ? `${fmtInt(h.steps_done)} steps` : ''}</span>
        {progress !== undefined && (
          <div className="progress" role="progressbar" aria-valuenow={Math.round(progress * 100)} aria-valuemin={0} aria-valuemax={100}>
            <div className="progress-fill" style={{ width: `${Math.min(100, progress * 100)}%` }} />
          </div>
        )}
      </div>
      {running && job && (
        <button type="button" disabled={stopping} onClick={() => { setStopping(true); api.cancel(job.id).finally(() => setStopping(false)) }}>
          {stopping ? 'Stopping…' : 'Stop and keep the model'}</button>
      )}
      {remote && !remote.terminated && (
        <button type="button" className="danger" onClick={() => setEnding({ busy: false, error: null })}>Terminate now</button>
      )}
      {remote && (
        <div className="monitor-remote small muted" style={{ flexBasis: '100%' }}>
          <I.Cloud size={14} /> {remote.gpu_name} on RunPod{remote.datacenter ? ` (${remote.datacenter})` : ''}
          {remote.price_per_hour != null && <span>${remote.price_per_hour.toFixed(2)} per hour</span>}
          {remote.cost_so_far != null && <span>about ${remote.cost_so_far.toFixed(2)} so far</span>}
          {remote.stop_at && <span>ended at the latest {new Date(remote.stop_at).toLocaleString([], { dateStyle: 'short', timeStyle: 'short' })}</span>}
          <a className="link" href="#/plugins/runpod">RunPod window →</a>
        </div>
      )}
      {ending && (
        <ConfirmDialog title="Terminate the cloud machine now?" confirmLabel={ending.busy ? 'Terminating…' : 'Terminate now'}
          busy={ending.busy} error={ending.error} onCancel={() => setEnding(null)} onConfirm={terminate}>
          <p>The machine ends at once and its billing stops. The run brings back its last checkpoint
            {h?.checkpoint_step ? ` (step ${fmtInt(h.checkpoint_step)})` : ''}; training since then is lost.</p>
          <p className="muted small">To keep the model as it is now, use “Stop and keep the model” instead: the machine
            saves first, then ends.</p>
        </ConfirmDialog>
      )}
    </div>
  )
}

function Kpi({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="card monitor-kpi">
      <span className="muted small">{label}</span>
      <strong>{value}</strong>
      {sub && <span className="muted small">{sub}</span>}
    </div>
  )
}

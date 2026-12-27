import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, ApiError, type Job, type Panel, type Reading, type StepEvaluation, type StepInfo, type SubstepState, type Values } from '../api'
import { AssistantPanel } from './AssistantPanel'
import { ConfirmDialog } from './ConfirmDialog'
import { ForkDialog } from './ForkDialog'
import { GuidePanels } from './panels/GuidePanels'
import { ReportPanels } from './panels/ReportPanels'
import { Help } from '../help'
import { HelpContext, type HelpTopic } from '../helpContext'
import { RunBar } from './RunBar'
import { SchemaForm } from './SchemaForm'
import { fileHref, summaryPath } from '../tabs'
import * as I from './icons'
import { currentSubstep, substepAnchor, type SubstepInfo } from '../substeps'

const EVAL_DEBOUNCE_MS = 200
const POLL_MS = 300
const READING_POLL_MS = 500

// Steps whose expert settings are always shown, not behind a switch.
// What the callout under a step with a summary page says once it has run.
const DONE: Record<string, { fresh: string; stale: string; holds: string }> = {
  data: { fresh: 'Your dataset is prepared', stale: 'The summary shows the dataset prepared before',
          holds: 'Its summary, every record and the split files are' },
  tokenizer: { fresh: 'Your tokenizer is trained', stale: 'The summary shows the tokenizer trained before',
               holds: 'Its summary, the vocabulary and the tokenizer files are' },
  architecture: { fresh: 'Your model is built', stale: 'The summary shows the model built before',
                  holds: 'Its summary and the weights before training are' },
}

export function StepView({ projectId, task, kind, step, index, onSaved, onSubsteps }: {
  projectId: string
  task: string
  kind: string
  step: StepInfo
  index: number
  onSaved: () => void
  onSubsteps: (info: SubstepInfo | null) => void // tell the sidebar about this step's parts
}) {
  const [values, setValues] = useState<Values | null>(null)
  const [evaluation, setEvaluation] = useState<StepEvaluation | null>(null)
  const [busy, setBusy] = useState(false)
  const busyRef = useRef(false) // read by the reading poll, which must not overwrite a change being checked
  useEffect(() => { busyRef.current = busy }, [busy])
  const [error, setError] = useState<string | null>(null)
  const [job, setJob] = useState<Job | null>(null)
  const [edited, setEdited] = useState(false)
  const [topic, setTopic] = useState<HelpTopic | null>(null)
  const [discarding, setDiscarding] = useState<'ask' | 'busy' | null>(null)
  const [forking, setForking] = useState<Values | null>(null) // a change to the locked model settings, offered as a new project
  const [discardError, setDiscardError] = useState<string | null>(null)
  const help = useMemo(() => ({ topic, show: setTopic }), [topic])
  const pending = useRef<AbortController | null>(null)
  const timer = useRef<number | undefined>(undefined)

  useEffect(() => {
    // The parent remounts this component per project/step (via key), so state starts fresh.
    let cancelled = false
    api.stepState(projectId, step.id).then(
      (ev) => {
        if (cancelled) return
        setEvaluation(ev)
        setValues(ev.values)
        if (ev.run?.job) setJob(ev.run.job) // resume watching a job started earlier
      },
      (e: Error) => !cancelled && setError(e.message),
    )
    return () => {
      cancelled = true
      pending.current?.abort()
      window.clearTimeout(timer.current)
    }
  }, [projectId, step.id])

  // Every change is checked live and saved as soon as it is valid.
  const evaluate = useCallback((next: Values) => {
    window.clearTimeout(timer.current)
    setBusy(true)
    timer.current = window.setTimeout(() => {
      pending.current?.abort()
      const ctrl = new AbortController()
      pending.current = ctrl
      api.evaluate(projectId, step.id, next, true, ctrl.signal).then(
        (ev) => {
          setEvaluation(ev)
          setBusy(false)
          setError(null)
          if (ev.saved) onSaved()
        },
        (e: Error) => { if (e.name !== 'AbortError') { setError(e.message); setBusy(false) } },
      )
    }, EVAL_DEBOUNCE_MS)
  }, [projectId, step.id, onSaved])

  // While files are read in the background, ask again until they are ready. The saved settings are asked for:
  // a change the user is making meanwhile is evaluated by its own request and wins.
  const reading = evaluation?.reading ?? null
  useEffect(() => {
    if (!reading) return
    let stopped = false
    const t = window.setTimeout(() => {
      api.stepState(projectId, step.id).then(
        (ev) => { if (!stopped && !busyRef.current) setEvaluation(ev) },
        () => {},
      )
    }, READING_POLL_MS)
    return () => { stopped = true; window.clearTimeout(t) }
  }, [reading, projectId, step.id])

  // Follow a running job until it ends, then load the new results.
  const jobId = job?.status === 'running' ? job.id : null
  useEffect(() => {
    if (!jobId) return
    let stopped = false
    const tick = async () => {
      try {
        const j = await api.job(jobId)
        if (stopped) return
        if (j.status === 'running') { setJob(j); window.setTimeout(tick, POLL_MS); return }
        // Load the results before marking the job finished: that update ends this effect.
        const ev = await api.stepState(projectId, step.id)
        if (stopped) return
        setEvaluation(ev)
        setJob(j)
        onSaved()
      } catch (e) {
        if (!stopped) setError(String(e))
      }
    }
    const t = window.setTimeout(tick, POLL_MS)
    return () => { stopped = true; window.clearTimeout(t) }
  }, [jobId, projectId, step.id, onSaved])

  async function startRun() {
    if (!values) return
    try {
      setJob(await api.run(projectId, step.id, values))
      setError(null)
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e))
    }
  }

  const update = (patch: Values) => {
    if (!values) return
    // A change to a setting fixed with the project's model is not made here: it is offered as a new project.
    const locked = evaluation?.locked ?? {}
    const fork = Object.entries(patch).filter(([k, v]) => k in locked && JSON.stringify(v) !== JSON.stringify(values[k]))
    if (fork.length) {
      setForking(Object.fromEntries(fork))
      patch = Object.fromEntries(Object.entries(patch).filter(([k]) => !(k in locked)))
      if (!Object.keys(patch).length) return
    }
    const next = { ...values, ...patch }
    setValues(next)
    setEdited(true)
    evaluate(next)
  }

  const resetFields = (fields: string[] | null) => {
    if (!evaluation?.defaults) return
    const d = evaluation.defaults
    const hidden = evaluation.hidden ?? [] // nothing to choose there: kept as it is (e.g. where a run starts from)
    const locked = evaluation.locked ?? {} // fixed with the model: a reset leaves them
    const names = (fields ?? Object.keys(d)).filter((f) => f in d && !hidden.includes(f) && !(f in locked))
    update(Object.fromEntries(names.map((f) => [f, d[f]])))
  }

  // ---- substeps: parts of the step on one page; the ones after the current part are greyed out ----
  const subs = useMemo(() => evaluation?.substeps ?? [], [evaluation])
  const current = currentSubstep(subs)

  useEffect(() => {
    onSubsteps(subs.length ? { substeps: subs, current } : null)
  }, [subs, current, onSubsteps])

  useEffect(() => () => onSubsteps(null), [onSubsteps])

  const header = (
    <header className="step-header">
      <span className="eyebrow">Step {index + 1}</span>
      <h1>{step.title}</h1>
      <p className="lead">{step.summary}</p>
    </header>
  )

  if (!step.implemented || !step.config_schema) {
    return (
      <div className="step-view">
        <div className="step-main">
          {header}
          <div className="card planned-card">
            <h3>Coming in milestone {step.milestone}</h3>
            <p className="muted">This step is part of the roadmap and will be built after the steps before it.</p>
          </div>
        </div>
      </div>
    )
  }

  const schema = step.config_schema
  // Some steps manage only their inputs here: what they produced is a summary page among their files.
  const resultsAsArtifact = step.summary_page
  const done = DONE[step.id] ?? { fresh: 'Done', stale: 'The summary shows the previous results', holds: 'Its summary and files are' }
  const produced = evaluation?.run && evaluation.run.status !== 'none' && job?.status !== 'running'
  const callout = resultsAsArtifact && produced && (
    <div className={`card results-callout${evaluation!.run!.status === 'stale' ? ' stale' : ''}`} role="status">
      <span className="results-callout-icon"><I.Dashboard size={20} /></span>
      <div>
        <strong>{evaluation!.run!.status === 'stale' ? done.stale : done.fresh}</strong>
        <p className="muted small">{done.holds} under <span className="mono">artifacts › {step.id}</span> in the explorer on
          the left.</p>
      </div>
      <a className="button primary small" href={fileHref(projectId, summaryPath(step.id))}>Open the summary</a>
    </div>
  )
  // Training is watched in the Training Monitor: the step page keeps only its inputs and the run button.
  const monitored = step.monitored
  const trainingNow = job?.status === 'running'
  const monitorCallout = monitored && (trainingNow || produced) && (
    <div className={`card results-callout${!trainingNow && evaluation!.run!.status === 'stale' ? ' stale' : ''}`} role="status">
      <span className="results-callout-icon"><I.Activity size={20} /></span>
      <div>
        <strong>{trainingNow ? 'Training is running' : evaluation!.run!.status === 'stale' ? 'The Training Monitor shows the previous training' : 'Trained'}</strong>
        <p className="muted small">{trainingNow
          ? 'Follow the loss, the speed and the memory in the Training Monitor.'
          : 'The loss, the speed, the checkpoints and what the model writes are in the Training Monitor.'}</p>
      </div>
      <a className="button primary small" href={`#/monitor/${projectId}`}>Open the Training Monitor</a>
    </div>
  )
  const errors = evaluation?.findings.filter((f) => f.level === 'error').length ?? 0
  // The assistant only talks about what the user can already edit.
  const lockedFields = new Set(subs.slice(current + 1).flatMap((s) => s.fields))
  const unlocked = (params: string[]) => !params.length || params.some((p) => !lockedFields.has(p))
  const findings = evaluation?.findings.filter((f) => unlocked(f.params)) ?? []
  const recommendations = evaluation?.recommendations.filter((r) => unlocked([r.param])) ?? []
  const guide = evaluation?.guide ?? []
  const saveState = busy ? 'Checking…'
    : evaluation?.saved ? 'All changes saved'
      : edited ? 'Not saved: fix the problems marked in red' : null

  const runBar = step.runnable && evaluation?.run && (
    <RunBar label={step.run_label} rerunLabel={step.rerun_label} staleHint={step.stale_hint} staleWarns={step.stale_warns} cancelLabel={step.cancel_label} run={evaluation.run} job={job}
      blocked={errors ? 'Resolve the problems marked in red first.' : evaluation.run_locked ?? null}
      onRun={startRun} onCancel={() => job && api.cancel(job.id).then(setJob)} />
  )

  const form = (fields?: string[]) => values && evaluation && (
    <SchemaForm schema={schema} values={values} findings={evaluation.findings}
      onChange={(name, v) => update({ [name]: v })} task={task} kind={kind} projectId={projectId}
      options={evaluation.options} disabled={evaluation.disabled ?? {}} locked={evaluation.locked ?? {}}
      only={fields?.filter((f) => !evaluation.hidden?.includes(f))} />
  )

  // A secondary choice (e.g. "use an example instead"), offered as a quiet link below the part it belongs to.
  const alternatives = (fields: string[]) => values && evaluation && fields
    .filter((name) => schema.properties[name]?.['x-widget'] === 'alternative')
    .flatMap((name) => (evaluation.options[name] ?? [])
      .filter((o) => o.value !== values[name])
      .map((o) => (
        <button key={String(o.value)} type="button" className="link small alternative"
          onClick={() => update({ [name]: o.value })}>{o.label}</button>
      )))

  const section = (s: SubstepState, i: number, panels: Panel[]) => {
    const locked = i > current
    return (
      <section key={s.id} id={substepAnchor(s.id)} className={`substep${locked ? ' locked' : ''}`}
        inert={locked} aria-disabled={locked || undefined}>
        <header className="substep-header">
          <span className={`substep-badge${i < current ? ' done' : ''}`}>{i < current ? '✓' : i + 1}</span>
          <div>
            <h2>{s.title}<Help title={s.title} text={s.help} /></h2>
            <p className="help">{s.summary}</p>
          </div>
          {s.fields.some((f) => !evaluation?.hidden?.includes(f)) && !locked && (
            <button type="button" className="link small" onClick={() => resetFields(s.fields)}>Reset</button>
          )}
        </header>
        {s.fields.length > 0 && form(s.fields)}
        {panels.length > 0 && <GuidePanels panels={panels} projectId={projectId} stepId={step.id} />}
        {alternatives(s.fields)}
        {s.final && runBar}
        {s.final && callout}
        {s.final && monitorCallout}
        {i === current && reading && <ReadingBar reading={reading} />}
        {i === current && s.blocked && !s.final && !busy && !reading && (
          <p className="substep-next">To continue: {s.blocked}</p>
        )}
      </section>
    )
  }

  // Training only: throw the trained model away (a fine-tuned one goes back to its base), after asking.
  const finetune = kind === 'finetune'
  const canDiscard = step.id === 'training' && evaluation?.run && evaluation.run.status !== 'none' && job?.status !== 'running'
  const discard = () => {
    setDiscarding('busy')
    api.discardOutput(projectId, step.id).then(
      () => api.stepState(projectId, step.id).then((ev) => { setEvaluation(ev); setDiscarding(null); onSaved() }),
      (e: Error) => { setDiscardError(e.message); setDiscarding('ask') },
    )
  }
  const discardControl = canDiscard && (
    <div className="actions">
      <button type="button" className="link small" onClick={() => { setDiscardError(null); setDiscarding('ask') }}>
        {finetune ? 'Reset to the base model…' : 'Discard the trained model…'}
      </button>
      {discarding && (
        <ConfirmDialog title={finetune ? 'Reset to the base model?' : 'Discard the trained model?'}
          confirmLabel={discarding === 'busy' ? 'Removing…' : (finetune ? 'Reset to the base model' : 'Discard the model')}
          busy={discarding === 'busy'} error={discardError} onCancel={() => setDiscarding(null)} onConfirm={discard}>
          <p>{finetune
            ? 'The project goes back to its base model: the evaluation and the packages exported here are removed. The base model stays as it was taken over.'
            : 'The project goes back to the untrained model from the Architecture step: the evaluation and the packages exported here are removed.'}
          {' '}The trained model stays under Saved versions and can be restored from there.</p>
          <p className="muted small">All settings stay. Packages you saved elsewhere are not touched.
            {finetune && ' Training always starts from the base model, so training again with other data also starts fresh.'}</p>
        </ConfirmDialog>
      )}
    </div>
  )

  const results = monitored ? null : job?.status === 'running' && job.live && job.live.length > 0 ? (
    <div className="results live">
      <h2>Live</h2>
      <ReportPanels panels={job.live} projectId={projectId} stepId={step.id} />
    </div>
  ) : step.runnable && !resultsAsArtifact && evaluation && evaluation.report.length > 0 && (
    <div className={`results${evaluation.run?.status === 'stale' ? ' stale' : ''}`}>
      <h2>Results</h2>
      <ReportPanels panels={evaluation.report} projectId={projectId} stepId={step.id} />
    </div>
  )

  return (
    <HelpContext.Provider value={help}>
      <div className="step-view">
        <div className="step-main">
          {header}
          {error && <div className="banner banner-error">{error}</div>}
          {!values || !evaluation ? (
            !error && <p className="muted">Loading…</p>
          ) : subs.length ? (
            subs.map((s, i) =>
              section(s, i, guide.filter((p) => p.substep === s.id || (s.final && !subs.some((x) => x.id === p.substep)))))
          ) : (
            <>
              {form()}
              {guide.length > 0 && <GuidePanels panels={guide} projectId={projectId} stepId={step.id} />}
              {runBar}
              {callout}
            </>
          )}
          {values && (
            <div className="actions">
              <button type="button" onClick={() => resetFields(null)}>Reset to defaults</button>
              {saveState && <span className="muted small" aria-live="polite">{saveState}</span>}
            </div>
          )}
          {results}
          {discardControl}
          {forking && values && (
            <ForkDialog projectId={projectId} stepId={step.id} schema={schema} values={values} change={forking}
              onCancel={() => setForking(null)}
              onCreated={(run) => { setForking(null); onSaved(); window.location.hash = `#/p/${run}/${step.id}` }} />
          )}
        </div>
        {evaluation && (
          <AssistantPanel step={step} findings={findings} recommendations={recommendations}
            metrics={evaluation.metrics} options={evaluation.options} onApply={update} busy={busy} />
        )}
      </div>
    </HelpContext.Provider>
  )
}

function ReadingBar({ reading }: { reading: Reading }) {
  const pct = reading.progress === null ? null : Math.round(reading.progress * 100)
  return (
    <div className="reading" aria-live="polite">
      <p className="muted small">{reading.message}{pct !== null ? ` ${pct}%` : ''}</p>
      <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct ?? undefined}>
        <div className={`progress-fill${pct === null ? ' indeterminate' : ''}`} style={{ width: pct === null ? '30%' : `${pct}%` }} />
      </div>
    </div>
  )
}

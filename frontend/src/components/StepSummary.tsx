// A step's results as a page among the files it produced: for the Data step what the prepared dataset holds,
// for the Tokenizer step its vocabulary and how it splits text, for the Architecture step the built model. The step page itself manages only the inputs.

import { useEffect, useMemo, useState } from 'react'
import { api, type StepEvaluation } from '../api'
import { HelpContext, type HelpTopic } from '../helpContext'
import { summaryTitle } from '../tabs'
import { ReportPanels } from './panels/ReportPanels'
import * as I from './icons'
import { RichText } from './RichText'

const INTRO: Record<string, string> = {
  data: 'What the prepared dataset holds. The split files next to this page are what the tokenizer and training read.',
  tokenizer: 'What the trained tokenizer learned and how it splits text. The tokenizer files next to this page are '
    + 'what the model reads and writes text with.',
  architecture: 'The model as it was built, before training: its size, its parts and how one batch of text flows '
    + 'through it. Training starts from the weights next to this page.',
}
const NOT_YET: Record<string, string> = { data: 'The dataset has not been prepared yet.', tokenizer: 'The tokenizer has not been trained yet.',
  architecture: 'The model has not been built yet.' }

export function StepSummary({ run, step, runName }: { run: string; step: string; runName: string }) {
  const [ev, setEv] = useState<StepEvaluation | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [topic, setTopic] = useState<HelpTopic | null>(null)
  const [revealError, setRevealError] = useState<string | null>(null)
  const help = useMemo(() => ({ topic, show: setTopic }), [topic])

  useEffect(() => {
    let cancelled = false
    api.stepState(run, step).then((e) => { if (!cancelled) { setEv(e); setError(null) } },
      (e: Error) => { if (!cancelled) setError(e.message) })
    return () => { cancelled = true }
  }, [run, step])

  if (error) return <div className="banner banner-error">{error}</div>
  if (!ev) return <p className="muted">Reading the results…</p>
  const state = ev.run
  return (
    <HelpContext.Provider value={help}>
      <div className="inspector step-summary">
        <header className="insp-head">
          <span className="eyebrow">Output of the {step} step · {runName}</span>
          <h1>{summaryTitle(step)}</h1>
          {INTRO[step] && <p className="insp-about">{INTRO[step]}</p>}
          <dl className="insp-meta">
            {state?.finished_at && <div><dt>Produced</dt><dd>{state.finished_at.slice(0, 19).replace('T', ' ')} UTC
              {state.duration_s != null && <span className="muted"> · in {state.duration_s.toFixed(1)} s</span>}</dd></div>}
            <div><dt>Folder</dt><dd className="insp-ondisk"><span className="mono selectable">{run}/artifacts/{step}</span>
              <button type="button" className="icon-button" title="Show in Finder" aria-label="Show in Finder"
                onClick={() => { setRevealError(null); api.revealFile(run, `artifacts/${step}`).catch((e: Error) => setRevealError(e.message)) }}>
                <I.RevealInFolder size={14} /></button>
              {revealError && <span className="error-text small">{revealError}</span>}</dd></div>
            <div><dt>Inputs</dt><dd><a className="link" href={`#/p/${encodeURIComponent(run)}/${step}`}>Open the {step} step</a></dd></div>
          </dl>
        </header>
        {state?.status === 'stale' && (
          <div className="banner banner-warning">The inputs changed since: {state.reason} This summary shows the
            previous results. <a href={`#/p/${encodeURIComponent(run)}/${step}`}>Run the {step} step again</a> to match.</div>
        )}
        {topic && (
          <section className="explanation inline-help">
            <header>
              <h3>{topic.title}</h3>
              <button type="button" className="link small" onClick={() => setTopic(null)}>Close</button>
            </header>
            <RichText text={topic.text} />
          </section>
        )}
        {ev.report.length ? <ReportPanels panels={ev.report} projectId={run} stepId={step} />
          : <p className="muted">{NOT_YET[step] ?? 'The step has not run yet.'}</p>}
      </div>
    </HelpContext.Provider>
  )
}

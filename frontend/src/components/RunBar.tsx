import type { Job, RunState } from '../api'

function ago(iso: string): string {
  const s = (Date.now() - new Date(iso).getTime()) / 1000
  if (s < 60) return 'just now'
  if (s < 3600) return `${Math.round(s / 60)} min ago`
  if (s < 86400) return `${Math.round(s / 3600)} h ago`
  return new Date(iso).toLocaleDateString()
}

/** Start/progress/cancel for a step's work, and whether its results match the current settings. */
export function RunBar({ label, rerunLabel, staleHint, staleWarns = true, cancelLabel = 'Cancel', run, job, blocked, onRun, onCancel }: {
  label: string
  rerunLabel?: string | null // once results exist; else the label + " again"
  staleHint: string
  staleWarns?: boolean
  cancelLabel?: string
  run: RunState
  job: Job | null
  blocked: string | null
  onRun: () => void
  onCancel: () => void
}) {
  const running = job?.status === 'running'
  const pct = job?.progress != null ? Math.round(job.progress * 100) : null

  let status: React.ReactNode
  if (running) {
    status = <span>{job.message}</span>
  } else if (job?.status === 'failed') {
    status = <span className="run-error">Failed: {job.error}</span>
  } else if (job?.status === 'cancelled') {
    status = <span className="muted">Cancelled.</span>
  } else if (run.status === 'fresh' && run.finished_at) {
    status = <span>✓ Up to date: produced {ago(run.finished_at)}{run.duration_s != null && ` in ${run.duration_s.toFixed(1)} s`}.</span>
  } else if (run.status === 'stale') {
    status = <span className={staleWarns ? 'run-stale' : undefined}>{run.reason} {staleHint}</span>
  } else {
    status = <span className="muted">Not run yet.</span>
  }

  return (
    <div className={`card run-bar${run.status === 'stale' && staleWarns && !running ? ' stale' : ''}`}>
      <div className="run-row">
        <div className="run-status" aria-live="polite">{status}</div>
        {running ? (
          <button type="button" onClick={onCancel}>{cancelLabel}</button>
        ) : (
          <button type="button" className={run.status === 'fresh' ? '' : 'primary'} onClick={onRun}
            disabled={!!blocked} title={blocked ?? undefined}>
            {rerunLabel && run.status !== 'none' ? rerunLabel : run.status === 'fresh' ? `${label} again` : label}
          </button>
        )}
      </div>
      {running && (
        <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct ?? undefined}>
          <div className={`progress-fill${pct === null ? ' indeterminate' : ''}`} style={{ width: pct === null ? '30%' : `${pct}%` }} />
        </div>
      )}
      {blocked && !running && <p className="muted small">{blocked}</p>}
    </div>
  )
}

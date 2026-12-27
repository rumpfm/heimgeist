import { useEffect, useMemo, useRef, useState } from 'react'
import { api, type ChatCheckpoint, type ExportResult, type ExportSettings } from '../api'

const STRATEGIES: [ExportSettings['strategy'], string][] = [
  ['greedy', 'Greedy'], ['temperature', 'Temperature'], ['top_k', 'Top-k'], ['top_p', 'Top-p'],
]
const NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,59}$/

function packageName(text: string): string {
  const name = text.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^[-._]+|[-._]+$/g, '').slice(0, 60)
  return NAME.test(name) ? name : 'my-model'
}

function size(n: number) {
  if (n >= 1 << 30) return `${(n / (1 << 30)).toFixed(1)} GB`
  if (n >= 1 << 20) return `${(n / (1 << 20)).toFixed(1)} MB`
  return `${Math.max(1, Math.round(n / 1024))} KB`
}

/** Export: one checkpoint of a project as a zip with the code to run it, tested on its own and saved to Downloads. */
export function ExportDialog({ project, projectName, onClose }: { project: string; projectName: string; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null)
  const [checkpoints, setCheckpoints] = useState<ChatCheckpoint[] | null>(null)
  const [picked, setPicked] = useState('')
  const [s, setS] = useState<ExportSettings>({ name: '', strategy: 'top_p', temperature: 0.8, top_k: 40, top_p: 0.9, precision: 'auto' })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [done, setDone] = useState<ExportResult | null>(null)

  useEffect(() => {
    const d = ref.current
    if (d && !d.open) d.showModal()
  }, [])
  useEffect(() => {
    api.chatCheckpoints().then((all) => {
      const mine = all.filter((c) => c.project === project)
      setCheckpoints(mine)
      const newest = [...mine].sort((a, b) => (b.trained_at ?? '').localeCompare(a.trained_at ?? ''))[0]
      if (newest) {
        setPicked(`${newest.run}/${newest.version}`)
        setS((x) => ({ ...x, name: packageName(`${newest.run_name}-v${newest.number}`) }))
      }
    }, (e: Error) => setError(e.message))
  }, [project])

  const runs = useMemo(() => {
    const out: { run: string; name: string; phase: string; items: ChatCheckpoint[] }[] = []
    for (const c of checkpoints ?? []) {
      const r = out.find((x) => x.run === c.run)
      if (r) r.items.push(c)
      else out.push({ run: c.run, name: c.run_name, phase: c.phase_name, items: [c] })
    }
    return out
  }, [checkpoints])

  const ck = checkpoints?.find((c) => `${c.run}/${c.version}` === picked)
  const nameOk = NAME.test(s.name)
  const set = <K extends keyof ExportSettings>(k: K, v: ExportSettings[K]) => setS((x) => ({ ...x, [k]: v }))
  const go = () => {
    if (!ck) return
    setBusy(true)
    setError(null)
    api.exportVersion(ck.run, ck.version, s).then((r) => { setDone(r); setBusy(false) },
      (e: Error) => { setError(e.message); setBusy(false) })
  }

  return (
    <dialog ref={ref} className="confirm-dialog export-dialog" aria-labelledby="export-title"
      onCancel={(e) => { e.preventDefault(); if (!busy) onClose() }}>
      <h3 id="export-title">Export from “{projectName}”</h3>
      {done ? (
        <>
          <p>Saved <span className="mono">{done.path}</span> ({size(done.bytes)}).</p>
          <p className="muted small">Tested on its own, without Heimgeist. It wrote:</p>
          <pre className="code export-sample">{done.sample || '(nothing)'}</pre>
          <p className="muted small">Unzip it anywhere with Python and PyTorch, then: <code>python generate.py {done.conversation ? '"Your question"' : '"Your text"'}</code></p>
          <div className="dialog-actions">
            <button type="button" onClick={() => api.reveal(done.path).catch((e: Error) => setError(e.message))}>Show in folder</button>
            <button type="button" className="primary" autoFocus onClick={onClose}>Done</button>
          </div>
          {error && <p className="run-error small">{error}</p>}
        </>
      ) : (
        <>
          {checkpoints === null && !error && <p className="muted">Reading the checkpoints…</p>}
          {checkpoints?.length === 0 && <p className="muted">This project has no trained checkpoint yet.</p>}
          {!!checkpoints?.length && (
            <div className="export-form">
              <label htmlFor="export-ck">Checkpoint</label>
              <select id="export-ck" value={picked} disabled={busy} onChange={(e) => {
                setPicked(e.target.value)
                const c = checkpoints.find((x) => `${x.run}/${x.version}` === e.target.value)
                if (c) set('name', packageName(`${c.run_name}-v${c.number}`))
              }}>
                {runs.map((r) => (
                  <optgroup key={r.run} label={`${r.name}${r.phase ? ` · ${r.phase}` : ''}`}>
                    {r.items.map((c) => (
                      <option key={c.version} value={`${c.run}/${c.version}`}>
                        {c.label}{c.valid_loss != null ? ` · loss ${c.valid_loss.toFixed(3)}` : ''}
                      </option>
                    ))}
                  </optgroup>
                ))}
              </select>

              <label htmlFor="export-name">Package name</label>
              <input id="export-name" value={s.name} disabled={busy} spellCheck={false} aria-invalid={!nameOk}
                onChange={(e) => set('name', e.target.value)} />

              <label htmlFor="export-strategy">Writes with</label>
              <div className="export-row">
                <select id="export-strategy" value={s.strategy} disabled={busy}
                  onChange={(e) => set('strategy', e.target.value as ExportSettings['strategy'])}>
                  {STRATEGIES.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
                </select>
                {s.strategy !== 'greedy' && <NumberField label="temperature" value={s.temperature} step={0.05} min={0.05} max={2}
                  disabled={busy} onChange={(v) => set('temperature', v)} />}
                {s.strategy === 'top_k' && <NumberField label="k" value={s.top_k} step={1} min={1} max={1000}
                  disabled={busy} onChange={(v) => set('top_k', v)} />}
                {s.strategy === 'top_p' && <NumberField label="p" value={s.top_p} step={0.05} min={0.05} max={1}
                  disabled={busy} onChange={(v) => set('top_p', v)} />}
              </div>

              <label htmlFor="export-precision">Weights stored as</label>
              <select id="export-precision" value={s.precision} disabled={busy}
                onChange={(e) => set('precision', e.target.value as ExportSettings['precision'])}>
                <option value="auto">As trained</option>
                <option value="float32">32-bit (float32)</option>
                <option value="float16">16-bit (float16): half the size</option>
              </select>
            </div>
          )}
          {!nameOk && !!checkpoints?.length && <p className="run-error small">A name of letters, digits, dots, dashes and underscores.</p>}
          {error && <p className="run-error small">{error}</p>}
          <p className="muted small">The zip is saved in Downloads.{busy ? ' The package is tested on its own before it is saved.' : ''}</p>
          <div className="dialog-actions">
            <button type="button" onClick={onClose} disabled={busy}>Cancel</button>
            <button type="button" className="primary" disabled={busy || !ck || !nameOk} onClick={go}>
              {busy ? 'Packing and testing…' : 'Export'}</button>
          </div>
        </>
      )}
    </dialog>
  )
}

function NumberField({ label, value, step, min, max, disabled, onChange }: {
  label: string; value: number; step: number; min: number; max: number; disabled: boolean; onChange: (v: number) => void
}) {
  return (
    <label className="export-num">
      <span className="muted small">{label}</span>
      <input type="number" value={value} step={step} min={min} max={max} disabled={disabled}
        style={{ width: `calc(${Math.max(String(max).length, String(value).length) + 1}ch + 2rem)` }}
        onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  )
}

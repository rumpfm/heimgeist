// Plug-ins → Configure RunPod: the account (credit left, what runs cost now), the machines with a way to end each
// at once, the files on the network volume with a way to push data there, and the keys.

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  api, type Job, type Project, type RunPodAccount, type RunPodPod, type RunPodSettings, type RunPodTest, type WorkerImages,
  type RunPodVolume, type VolumeFile,
} from '../api'
import { Help } from '../help'
import { HelpContext, type HelpTopic } from '../helpContext'
import { ConfirmDialog } from './ConfirmDialog'
import { RichText } from './RichText'
import * as I from './icons'

/** Sent when the settings change, so the sidebar's Plug-ins section reads them again. */
export const PLUGINS_CHANGED = 'heimgeist:plugins-changed'
const REFRESH_MS = 15000

const HELP_RUNPOD = `RunPod rents GPUs by the hour. A machine (a "pod") with the chosen GPU runs Heimgeist's own
trainer; the results come back as versions of the run.

## Where the data goes
- **Network volume:** a disk at RunPod that keeps the prepared data between runs, filled through its S3 API before
the machine starts. Needs the API key, the S3 keys and a volume.
- **Machine disk only:** each run copies its data to its machine once the machine has started. Needs only the API
key, but the GPU is billed while copying, every run copies again, and results are lost if the machine ends before
Heimgeist fetches them.

## Where keys are kept
Keys are kept in the system's keychain, never in project files or exported packages.`


const HELP_IMAGE = `The container a machine runs: Heimgeist's trainer with everything it needs (Python, PyTorch with
CUDA). RunPod downloads it when the machine starts, which takes a minute or two.

## Which to choose
- **This app's version** (the default): the same trainer code as on this computer, so a run trains the same way
here and there.
- **Other versions** are listed too. An older or newer trainer may not read what this app sends; use one only to
compare.

## Where the list comes from
The published versions at ghcr.io/rumpfm/heimgeist-worker, GitHub's container registry. Each Heimgeist release
publishes the image of its version. Machines can download it only while the package there is public.

## Always the same image
A version's name can be given to new contents later, by anyone who can publish to the repository. So Heimgeist
notes the exact image (its sha256 digest) the first time a version is tested or used, and machines start from that
one. If the version later names something else, **Test connection** says so, and nothing changes until the new
image is accepted.`

const HELP_BALANCE = `RunPod's current API does not report the credit left. Heimgeist reads it from RunPod's older
interface while that still works; otherwise the billing page shows it.

When the credit reaches zero, RunPod stops every machine. A run then continues from its last checkpoint.`

const HELP_TERMINATE = `Ends the machine at once and stops its billing.

The run notices, brings back the last checkpoint and ends. Training since that checkpoint is lost; starting training
again continues from it. To keep the model as it is now, use "Stop and keep the model" in the Training Monitor
instead.`

const HELP_PUSH = `Copies a run's prepared text (as tokens), its starting weights and its tokenizer to the network
volume ahead of time. Training on a cloud GPU then starts without the wait.

Files of the same content are never copied twice. "Upload files" copies any file from this computer to the volume,
under uploads/.`

const HELP_SETUP = `1. Choose where the data goes: a **network volume** (best for large data) or the **machine's own disk**
(fewer keys).
2. Enter the keys that choice needs; the "?" next to each field says where to get it.
3. Save, then **Test connection**.
4. In a run's Training step, set Hardware to **RunPod GPU (cloud)**.`

const HELP_API_KEY = `Lets Heimgeist start, follow and end machines, and read the GPU prices. The key stays on this
computer: machines never get it.

## Where to get it
1. Sign in at console.runpod.io (or create an account).
2. Open **Settings**, find **API Keys** and **Create API Key**. Name it e.g. "Heimgeist".
3. Make it a **restricted** key that allows only what Heimgeist uses: write access to pods, read access to network
volumes and the GPU catalog. Avoid a key with full access.
4. Copy the key right away (RunPod shows it only once) and paste it here.

## Limit what a lost key can cost
Whoever has the key can start GPUs on the account's credit.
- Keep only the credit the next runs need, and leave automatic top-up off under **Billing**.
- If the key may have got out, delete it under **Settings → API Keys** and create a new one: the account, its
machines and volumes stay.
- Programs running under this computer's user account can read the keychain's Heimgeist keys without asking.
Run only software you trust on it.

With a restricted key, the credit left may show only as a link to RunPod's billing page.`

const HELP_S3 = `The S3 keys let Heimgeist copy files to and from the network volume.

## Where to get them
1. In console.runpod.io, open **Settings** and find **S3 API Keys**, then create one.
2. RunPod shows two values: the **access key** (the RunPod user ID) and the **secret**. Copy the secret right away;
it is shown only once.
3. Paste the access key into "S3 access key ID" and the secret into "S3 secret".`

const helpVolume = (datacenters: string[]) => `A disk at RunPod that keeps the prepared data between runs. Machines start in
the volume's datacenter.

## How to make one
1. In console.runpod.io, open **Storage** and create a **network volume**.
2. Pick a datacenter that offers the S3 API: ${datacenters.join(', ')}.
3. Size: about three times the prepared text of the largest run, plus a few GB per GB of model weights.
4. Choose the same datacenter here, save the API key, and the volume appears in the list.`

function money(n: number | null | undefined, digits = 2): string {
  return n == null ? '–' : `$${n.toFixed(digits)}`
}
function bytes(n: number): string {
  if (n >= 2 ** 30) return `${(n / 2 ** 30).toFixed(2)} GB`
  if (n >= 2 ** 20) return `${(n / 2 ** 20).toFixed(0)} MB`
  return `${Math.max(1, Math.round(n / 1024))} KB`
}
function since(iso: string | null): string {
  if (!iso) return '–'
  const s = (Date.now() - new Date(iso).getTime()) / 1000
  if (!Number.isFinite(s) || s < 0) return '–'
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  return h ? `${h} h ${m} min` : `${m} min`
}

/** Follow a background job until it ends. */
function useJob(onEnd: () => void) {
  const [job, setJob] = useState<Job | null>(null)
  useEffect(() => {
    if (!job || job.status !== 'running') return
    const t = window.setTimeout(() => api.job(job.id).then((j) => {
      setJob(j)
      if (j.status !== 'running') onEnd()
    }, () => {}), 700)
    return () => window.clearTimeout(t)
  }, [job, onEnd])
  return [job, setJob] as const
}

export function RunPodWindow() {
  const [settings, setSettings] = useState<RunPodSettings | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [topic, setTopic] = useState<HelpTopic | null>(null)
  const help = useMemo(() => ({ topic, show: setTopic }), [topic])

  const load = useCallback(() => api.runpod().then(setSettings, (e: Error) => setError(e.message)), [])
  useEffect(() => { load() }, [load])
  const changed = (s: RunPodSettings) => { setSettings(s); window.dispatchEvent(new Event(PLUGINS_CHANGED)) }

  const ready = settings ? settings.missing.length === 0 : false
  return (
    <HelpContext.Provider value={help}>
      <div className="plugin-window">
        <header className="plugin-head">
          <div>
            <p className="eyebrow">Plug-ins</p>
            <h1>RunPod <Help title="RunPod" text={HELP_RUNPOD} /></h1>
          </div>
          {settings && (
            <span className="muted small">{ready
              ? settings.test_ok ? 'Set up and tested' : 'Set up · not tested yet'
              : `Still needed: ${settings.missing.join(', ')}`}</span>
          )}
        </header>
        {topic && (
          <section className="card explanation inline-help">
            <header>
              <h3>{topic.title}</h3>
              <button type="button" className="link small" onClick={() => setTopic(null)}>Close</button>
            </header>
            <RichText text={topic.text} />
          </section>
        )}
        {error && <div className="banner banner-error">{error}</div>}
        {settings && ready && <Account direct={settings.storage_mode === 'direct'} />}
        {settings && ready && <Machines />}
        {settings && ready && settings.storage_mode === 'volume' && <Storage />}
        {settings && <Credentials settings={settings} onChanged={changed} />}
      </div>
    </HelpContext.Provider>
  )
}

// ==== account ============================================================================================

function Account({ direct }: { direct: boolean }) {
  const [acc, setAcc] = useState<RunPodAccount | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    let alive = true
    const look = () => api.runpodAccount().then((a) => { if (alive) { setAcc(a); setError(null) } },
      (e: Error) => { if (alive) setError(e.message) })
    look()
    const t = window.setInterval(look, REFRESH_MS)
    return () => { alive = false; window.clearInterval(t) }
  }, [])
  const v = acc?.volume
  return (
    <section className="card panel">
      <header className="panel-header"><h3>Account</h3></header>
      {error && <p className="small banner banner-error">{error}</p>}
      <div className="monitor-kpis">
        <div className="card monitor-kpi">
          <span className="muted small">Credit left <Help title="Credit left" text={HELP_BALANCE} /></span>
          <strong>{acc ? money(acc.balance) : '…'}</strong>
          {acc && <button type="button" className="link small" onClick={() => api.openRunpod('billing')}>Open the billing page</button>}
        </div>
        <div className="card monitor-kpi">
          <span className="muted small">Cost per hour now</span>
          <strong>{acc ? money(acc.spend_per_hour) : '…'}</strong>
          <span className="muted small">everything running in the account</span>
        </div>
        {!direct && <div className="card monitor-kpi">
          <span className="muted small">Network volume</span>
          <strong>{v ? `${v.size_gb} GB` : acc ? '–' : '…'}</strong>
          {v && <span className="muted small">{v.name ?? v.id} · {v.datacenter}{v.per_month != null ? ` · ${money(v.per_month)} per month` : ''}</span>}
        </div>}
      </div>
    </section>
  )
}

// ==== machines ===========================================================================================

function Machines() {
  const [pods, setPods] = useState<RunPodPod[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [ending, setEnding] = useState<{ pod: RunPodPod; busy: boolean; error: string | null } | null>(null)
  const look = useCallback(() => api.runpodPods().then((p) => { setPods(p); setError(null) }, (e: Error) => setError(e.message)), [])
  useEffect(() => {
    look()
    const t = window.setInterval(look, REFRESH_MS)
    return () => window.clearInterval(t)
  }, [look])
  const end = async () => {
    if (!ending) return
    setEnding({ ...ending, busy: true, error: null })
    try {
      await api.terminatePod(ending.pod.id)
      setEnding(null)
      look()
    } catch (e) {
      setEnding({ ...ending, busy: false, error: (e as Error).message })
    }
  }
  const live = (pods ?? []).filter((p) => !p.gone || p.status === 'EXITED')
  return (
    <section className="card panel">
      <header className="panel-header">
        <h3>Machines</h3>
        <div className="plugin-actions">
          <Help title="End a machine" text={HELP_TERMINATE} />
          <button type="button" className="link small" onClick={() => api.openRunpod('console')}>Open the RunPod console</button>
        </div>
      </header>
      {error && <p className="small banner banner-error">{error}</p>}
      {pods && live.length === 0 && <p className="muted small">No machine exists right now: nothing is billed for GPUs.</p>}
      {live.length > 0 && (
        <table className="plugin-table">
          <thead><tr><th>Machine</th><th>GPU</th><th>Status</th><th className="num">Per hour</th><th>Running for</th><th className="num">So far</th><th /></tr></thead>
          <tbody>
            {live.map((p) => (
              <tr key={p.id}>
                <td>{p.run_name ? <a href={`#/monitor/${p.run}`}>{p.run_name}</a> : p.name}
                  <div className="muted small">{p.id}{p.ours ? '' : ' · not started by Heimgeist'}</div></td>
                <td>{p.gpu ?? '–'}{p.gpu_count > 1 ? ` × ${p.gpu_count}` : ''}</td>
                <td>{p.status.toLowerCase()}</td>
                <td className="num">{money(p.cost_per_hour)}</td>
                <td>{p.status === 'RUNNING' ? since(p.started_at ?? p.created_at) : '–'}</td>
                <td className="num">{p.cost_so_far != null ? money(p.cost_so_far) : '–'}</td>
                <td><button type="button" className="small danger" onClick={() => setEnding({ pod: p, busy: false, error: null })}>Terminate</button></td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {ending && (
        <ConfirmDialog title={`Terminate ${ending.pod.run_name ?? ending.pod.name}?`} confirmLabel={ending.busy ? 'Terminating…' : 'Terminate now'}
          busy={ending.busy} error={ending.error} onCancel={() => setEnding(null)} onConfirm={end}>
          <p>The machine ends at once and its billing stops.{ending.pod.run_name
            ? ' The run brings back its last checkpoint; training since then is lost.'
            : ' Whatever it was doing is lost.'}</p>
          <p className="muted small">Files on the network volume stay.</p>
        </ConfirmDialog>
      )}
    </section>
  )
}

// ==== storage ============================================================================================

const KIND_LABEL: Record<VolumeFile['kind'], string> = { input: 'Prepared for training', job: 'Of a running job', upload: 'Uploaded', other: 'Other' }

function Storage() {
  const [files, setFiles] = useState<{ files: VolumeFile[]; bytes: number } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [runs, setRuns] = useState<Project[]>([])
  const [run, setRun] = useState('')
  const [removing, setRemoving] = useState<{ file: VolumeFile; busy: boolean; error: string | null } | null>(null)
  const picker = useRef<HTMLInputElement>(null)
  const look = useCallback(() => api.volumeFiles().then((f) => { setFiles(f); setError(null) }, (e: Error) => setError(e.message)), [])
  const [job, setJob] = useJob(look)
  useEffect(() => { look() }, [look])
  useEffect(() => { api.projects().then((p) => { setRuns(p); if (p.length) setRun((r) => r || p[0].id) }, () => {}) }, [])
  const busy = job?.status === 'running'
  const start = (p: Promise<Job>) => p.then(setJob, (e: Error) => setError(e.message))
  const remove = async () => {
    if (!removing) return
    setRemoving({ ...removing, busy: true, error: null })
    try {
      await api.deleteVolumeFile(removing.file.key)
      setRemoving(null)
      look()
    } catch (e) {
      setRemoving({ ...removing, busy: false, error: (e as Error).message })
    }
  }
  return (
    <section className="card panel">
      <header className="panel-header">
        <h3>Network volume</h3>
        <span className="muted small">{files ? `${files.files.length} files · ${bytes(files.bytes)}` : '…'}</span>
      </header>
      {error && <p className="small banner banner-error">{error}</p>}
      <div className="plugin-actions">
        <select aria-label="Run" value={run} onChange={(e) => setRun(e.target.value)} disabled={busy || runs.length === 0}>
          {runs.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
        </select>
        <button type="button" disabled={busy || !run} onClick={() => start(api.pushRun(run))}>Push its prepared data</button>
        <input ref={picker} type="file" multiple hidden
          onChange={(e) => { const fs = [...(e.target.files ?? [])]; e.target.value = ''; if (fs.length) start(api.pushFiles(fs)) }} />
        <button type="button" disabled={busy} onClick={() => picker.current?.click()}>Upload files…</button>
        <Help title="Push data" text={HELP_PUSH} />
      </div>
      {job && (
        <div className="small" style={{ marginTop: '0.6rem' }}>
          {job.status === 'running' && (
            <div className="progress" role="progressbar" aria-valuenow={Math.round((job.progress ?? 0) * 100)} aria-valuemin={0} aria-valuemax={100}>
              <div className="progress-fill" style={{ width: `${Math.min(100, (job.progress ?? 0) * 100)}%` }} />
            </div>
          )}
          <span className={job.status === 'failed' ? 'plugin-bad' : 'muted'}>
            {job.status === 'failed' ? job.error : job.status === 'done' ? 'Copied to the network volume.' : job.message}
          </span>
          {busy && <button type="button" className="link small" style={{ marginLeft: '0.6rem' }} onClick={() => api.cancel(job.id)}>Cancel</button>}
        </div>
      )}
      {files && files.files.length > 0 && (
        <table className="plugin-table" style={{ marginTop: '0.8rem' }}>
          <thead><tr><th>File</th><th>What</th><th className="num">Size</th><th /></tr></thead>
          <tbody>
            {files.files.map((f) => (
              <tr key={f.key}>
                <td className="key">{f.key}</td>
                <td>{KIND_LABEL[f.kind]}{f.run_name ? ` · ${f.run_name}` : ''}</td>
                <td className="num">{bytes(f.size)}</td>
                <td><button type="button" className="small" disabled={f.kind === 'job'}
                  title={f.kind === 'job' ? 'In use by a running job' : 'Delete from the volume'}
                  onClick={() => setRemoving({ file: f, busy: false, error: null })}><I.Trash size={13} /></button></td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {removing && (
        <ConfirmDialog title="Delete from the network volume?" confirmLabel={removing.busy ? 'Deleting…' : 'Delete'}
          busy={removing.busy} error={removing.error} onCancel={() => setRemoving(null)} onConfirm={remove}>
          <p className="key small">{removing.file.key}</p>
          {removing.file.kind === 'input' && <p className="muted small">The next cloud run of {removing.file.run_name ?? 'this run'} copies it again.</p>}
        </ConfirmDialog>
      )}
    </section>
  )
}

// ==== keys and settings ==================================================================================

function KeyField({ id, label, set, value, onChange, optional, help }: {
  id: string; label: string; set: boolean; value: string; onChange: (v: string) => void; optional?: boolean
  help?: string
}) {
  return (
    <>
      <label className="field-label" htmlFor={id}>{label}{optional && <span className="expert-tag">optional</span>}
        {help && <Help title={label} text={help} />}</label>
      <div className="field-row">
        <input id={id} type="password" autoComplete="off" spellCheck={false} value={value}
          placeholder={set ? 'Set · enter a new one to replace it' : 'Not set'} onChange={(e) => onChange(e.target.value)} />
        {set && <span className="plugin-key set small"><I.Bookmark size={12} /> set</span>}
      </div>
    </>
  )
}

function Credentials({ settings, onChanged }: { settings: RunPodSettings; onChanged: (s: RunPodSettings) => void }) {
  const [form, setForm] = useState({ api_key: '', s3_secret: '', s3_user_id: settings.s3_user_id,
    datacenter: settings.datacenter, volume_id: settings.volume_id, image: settings.image,
    storage_mode: settings.storage_mode })
  const direct = form.storage_mode === 'direct'
  const [saving, setSaving] = useState(false)
  const [testing, setTesting] = useState(false)
  const [result, setResult] = useState<RunPodTest | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [volumes, setVolumes] = useState<RunPodVolume[] | null>(null)
  const [removing, setRemoving] = useState(false)

  const [images, setImages] = useState<WorkerImages | null>(null)
  useEffect(() => { api.runpodImages().then(setImages, () => setImages(null)) }, [])
  useEffect(() => {
    if (!settings.keys.api_key) return
    api.runpodVolumes().then(setVolumes, () => setVolumes(null))
  }, [settings.keys.api_key])
  const set = (k: keyof typeof form) => (v: string) => setForm((f) => ({ ...f, [k]: v }))
  const dirty = Boolean(form.api_key || form.s3_secret) || form.s3_user_id !== settings.s3_user_id
    || form.storage_mode !== settings.storage_mode
    || form.datacenter !== settings.datacenter || form.volume_id !== settings.volume_id || form.image !== settings.image

  const save = async () => {
    setSaving(true)
    setError(null)
    try {
      const body = { s3_user_id: form.s3_user_id, datacenter: form.datacenter, volume_id: form.volume_id, image: form.image,
        storage_mode: form.storage_mode,
        ...(form.api_key ? { api_key: form.api_key } : {}), 
        ...(form.s3_secret ? { s3_secret: form.s3_secret } : {}) }
      const s = await api.changeRunpod(body)
      setForm((f) => ({ ...f, api_key: '', s3_secret: '' }))
      setResult(null)
      onChanged(s)
    } catch (e) {
      setError((e as Error).message)
    }
    setSaving(false)
  }
  const test = async () => {
    setTesting(true)
    setError(null)
    try {
      const r = await api.testRunpod()
      setResult(r.result)
      onChanged(r.settings)
    } catch (e) {
      setError((e as Error).message)
    }
    setTesting(false)
  }
  const acceptImage = async () => {
    try {
      onChanged(await api.changeRunpod({ accept_image: true }))
      setResult(null)
    } catch (e) {
      setError((e as Error).message)
    }
  }
  const removeAll = async () => {
    try {
      onChanged(await api.changeRunpod({ api_key: '', s3_secret: '' }))
      setRemoving(false)
    } catch (e) {
      setError((e as Error).message)
    }
  }
  const here = (volumes ?? []).filter((v) => !form.datacenter || v.dataCenter === form.datacenter)

  return (
    <section className="card panel">
      <header className="panel-header"><h3>Keys and storage <Help title="Setting up RunPod" text={HELP_SETUP} /></h3>
        <span className="muted small">Keys are kept in {settings.kept_in}.</span></header>
      <form className="plugin-form" onSubmit={(e) => { e.preventDefault(); save() }}>
        <h4>Where the data goes</h4>
        <div className="plugin-modes" role="radiogroup" aria-label="Where the data goes">
          {([
            ['volume', 'Network volume', 'Recommended for large data', [
              'The data is copied once, before a machine starts, and kept for later runs.',
              'Results are safe on the volume even if the machine ends.',
              'Needs the API key, the S3 keys and a network volume.']],
            ['direct', 'Machine disk only', 'Fewer keys, for small data', [
              'Each run copies its data to its machine after it starts, while the GPU is billed.',
              'Results stay on the machine until Heimgeist fetches them.',
              'Needs only the API key.']],
          ] as const).map(([value, title, sub, points]) => (
            <label key={value} className={`card plugin-mode${form.storage_mode === value ? ' on' : ''}`}>
              <input type="radio" name="rp-mode" value={value} checked={form.storage_mode === value}
                onChange={() => set('storage_mode')(value)} />
              <span><strong>{title}</strong> <span className="muted small">{sub}</span></span>
              <ul className="small">{points.map((t) => <li key={t}>{t}</li>)}</ul>
            </label>
          ))}
        </div>

        <h4>Remote GPU</h4>
        <KeyField id="rp-api" label="API key" set={settings.keys.api_key} value={form.api_key} onChange={set('api_key')}
          help={HELP_API_KEY} />
        <label className="field-label" htmlFor="rp-image">Worker image <Help title="Worker image" text={HELP_IMAGE} /></label>
        <div className="field-row">
          <select id="rp-image" value={form.image} onChange={(e) => set('image')(e.target.value)}>
            {(images?.images ?? [{ image: form.image, tag: '', note: '', published: false }]).map((o) => (
              <option key={o.image} value={o.image}>{o.tag ? `${o.tag} · ${o.note}` : o.image}</option>
            ))}
          </select>
        </div>
        {images?.error && <p className="muted small plugin-note">{images.error} Machines can start only once it is published.</p>}
        {!images?.error && settings.image_digest && form.image === settings.image && (
          <p className="muted small plugin-note">Machines start from exactly <code>{settings.image_digest.slice(0, 19)}…</code></p>
        )}

        {!direct && <>
        <h4>S3-compatible storage <Help title="S3 keys" text={HELP_S3} /></h4>
        <label className="field-label" htmlFor="rp-user">S3 access key ID</label>
        <div className="field-row">
          <input id="rp-user" value={form.s3_user_id} autoComplete="off" spellCheck={false} placeholder="The RunPod user ID"
            onChange={(e) => set('s3_user_id')(e.target.value)} />
        </div>
        <KeyField id="rp-s3" label="S3 secret" set={settings.keys.s3_secret} value={form.s3_secret} onChange={set('s3_secret')} />
        <label className="field-label" htmlFor="rp-dc">Datacenter</label>
        <div className="field-row">
          <select id="rp-dc" value={form.datacenter} onChange={(e) => setForm((f) => ({ ...f, datacenter: e.target.value, volume_id: '' }))}>
            <option value="">Choose…</option>
            {settings.datacenters.map((d) => <option key={d} value={d}>{d}</option>)}
          </select>
        </div>
        <label className="field-label" htmlFor="rp-vol">Network volume
          <Help title="Network volume" text={helpVolume(settings.datacenters)} /></label>
        <div className="field-row">
          {volumes ? (
            <select id="rp-vol" value={form.volume_id} onChange={(e) => set('volume_id')(e.target.value)}>
              <option value="">{here.length ? 'Choose…' : `No volume in ${form.datacenter || 'any datacenter'}`}</option>
              {here.map((v) => <option key={v.id} value={v.id}>{v.name} · {v.size} GB · {v.dataCenter}</option>)}
              {form.volume_id && !here.some((v) => v.id === form.volume_id) && <option value={form.volume_id}>{form.volume_id}</option>}
            </select>
          ) : (
            <input id="rp-vol" value={form.volume_id} spellCheck={false} placeholder="Volume ID (the list appears once the API key is saved)"
              onChange={(e) => set('volume_id')(e.target.value)} />
          )}
          <button type="button" className="link small" onClick={() => api.openRunpod('console')}>Create one in the console</button>
        </div>
        </>}

        <div className="plugin-actions" style={{ gridColumn: '1 / -1', marginTop: '0.8rem' }}>
          <button type="submit" className="primary" disabled={!dirty || saving}>{saving ? 'Saving…' : 'Save'}</button>
          <button type="button" disabled={dirty || testing || !settings.keys.api_key} onClick={test}>
            {testing ? 'Testing…' : 'Test connection'}</button>
          {(settings.keys.api_key || settings.keys.s3_secret) && (
            <button type="button" className="link small" onClick={() => setRemoving(true)}>Remove the keys</button>
          )}
        </div>
      </form>
      {error && <p className="small banner banner-error">{error}</p>}
      {result && (
        <div className="plugin-test small">
          <span className={result.gpu.ok ? 'ok' : 'bad'}>{result.gpu.ok ? '✓' : '✗'} Remote GPU: {result.gpu.message}</span>
          <span className={result.storage.ok ? 'ok' : 'bad'}>{result.storage.ok ? '✓' : '✗'} Storage: {result.storage.message}</span>
          <span className={result.image.ok ? 'ok' : 'bad'}>{result.image.ok ? '✓' : '✗'} Worker image: {result.image.message}
            {result.image.changed && <> <button type="button" className="link small" onClick={acceptImage}>Use the new image</button></>}</span>
        </div>
      )}
      {removing && (
        <ConfirmDialog title="Remove the RunPod keys?" confirmLabel="Remove" busy={false} error={null}
          onCancel={() => setRemoving(false)} onConfirm={removeAll}>
          <p>Heimgeist can no longer start machines or reach the network volume until new keys are entered.</p>
          <p className="muted small">Machines that run now keep running; end them first in the list above if needed.</p>
        </ConfirmDialog>
      )}
    </section>
  )
}

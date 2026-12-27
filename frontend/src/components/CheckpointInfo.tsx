// A checkpoint's info page (versions/<id>/info in the explorer): what this checkpoint is, so the files next to
// it can be read for what they are. Backend: GET /projects/{pid}/versions/{vid}/info.

import { useEffect, useState } from 'react'
import { api, type CheckpointInfo } from '../api'
import { fmtInt } from '../charts/util'
import { humanize } from '../format'
import { bytes, compact, PHASE_BY_ID } from '../phases'
import { fileHref, INFO_TITLE, infoPath } from '../tabs'
import * as I from './icons'
import { LossCurve } from './panels/LossCurve'

const KIND: Record<string, string> = {
  final: 'End of the training run', epoch: 'Snapshot at the end of an epoch', stopped: 'Training stopped early',
}

const when = (iso: string | null | undefined) => (iso ? `${iso.slice(0, 16).replace('T', ' ')} UTC` : '–')
const clock = (s: number | null | undefined) => {
  if (s == null) return null
  const h = Math.floor(s / 3600), m = Math.round((s % 3600) / 60)
  return h ? `${h} h ${m} min` : m ? `${m} min` : `${Math.round(s)} s`
}

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return <div><dt>{label}</dt><dd>{children}</dd></div>
}

export function CheckpointInfoPage({ run, version, runName }: { run: string; version: string; runName: string }) {
  const [info, setInfo] = useState<CheckpointInfo | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [revealError, setRevealError] = useState<string | null>(null)
  useEffect(() => {
    let alive = true
    api.versionInfo(run, version).then((i) => { if (alive) setInfo(i) }, (e: Error) => { if (alive) setError(e.message) })
    return () => { alive = false }
  }, [run, version])

  if (error) return <div className="inspector"><div className="banner banner-error">{error}</div></div>
  if (!info) return <div className="inspector"><p className="muted">Loading…</p></div>

  const ck = info.checkpoint
  const m = ck.model
  const t = m?.training
  const s = info.settings as Record<string, unknown>
  const step = ck.step ?? 0, steps = ck.steps ?? 0
  const weightsAt = ck.kept_step ?? step
  const where = `Step ${fmtInt(step)} of ${fmtInt(steps)}` + (ck.kind === 'epoch' && ck.epoch ? ` · epoch ${ck.epoch} of ${ck.epochs}` : '')
  const folder = `versions/${ck.id}`

  return (
    <div className="inspector checkpoint-info">
      <header className="insp-head">
        <span className="eyebrow">Checkpoint v{ck.number} · {runName}</span>
        <h1>{INFO_TITLE}</h1>
        <p className="insp-about">
          v{ck.number}{ck.name && ` · ${ck.name}`} of the run “{info.run.name}”
          {info.run.phase && <> ({PHASE_BY_ID[info.run.phase].title})</>}: saved at step {fmtInt(step)} of {fmtInt(steps)} of
          its training run{ck.kept_step != null && <>, with the weights of step {fmtInt(ck.kept_step)} (Keep the best)</>}.
          {ck.current && <span className="version-tag"> current model</span>}
        </p>
        <dl className="insp-meta">
          <Row label="Saved as">{(ck.kind && KIND[ck.kind]) ?? ck.description}</Row>
          <Row label="Position">{where}{steps > 0 && <span className="muted"> · {Math.round((step / steps) * 100)} % of the run</span>}</Row>
          {ck.kept_step != null && <Row label="Weights from">step {fmtInt(ck.kept_step)}<span className="muted"> · the lowest validation loss of the run</span></Row>}
          <Row label="Validation loss">{ck.valid_loss != null ? ck.valid_loss.toFixed(3) : '–'}</Row>
          <Row label="Tokens seen">{compact(ck.tokens_seen)}</Row>
          <Row label="Trained">{when(ck.trained_at ?? ck.created_at)}{clock(ck.duration_s) && <span className="muted"> · in {clock(ck.duration_s)}</span>}</Row>
          <Row label="Saved">{when(ck.created_at)}</Row>
          <Row label="Started from">{ck.from?.version
            ? <a className="link" href={fileHref(ck.from.run, infoPath(ck.from.version))}>a checkpoint · its {INFO_TITLE.toLowerCase()}</a>
            : 'nothing: built from scratch'}</Row>
          {info.siblings.length > 1 && (
            <Row label="Its training run">
              <span className="ck-siblings">
                {info.siblings.map((x) => x.id === ck.id
                  ? <strong key={x.id}>v{x.number} · step {fmtInt(x.step ?? 0)}</strong>
                  : <a key={x.id} className="link" href={fileHref(run, infoPath(x.id))}>v{x.number} · step {fmtInt(x.step ?? 0)}</a>)}
              </span>
            </Row>
          )}
          <Row label="Folder">
            <span className="insp-ondisk"><span className="mono selectable">{run}/{folder}</span>
              <button type="button" className="icon-button" title="Show in Finder" aria-label="Show in Finder"
                onClick={() => { setRevealError(null); api.revealFile(run, folder).catch((e: Error) => setRevealError(e.message)) }}>
                <I.RevealInFolder size={14} /></button>
              {revealError && <span className="error-text small">{revealError}</span>}
              <span className="muted"> · {bytes(ck.size)}</span></span>
          </Row>
        </dl>
      </header>

      {info.curve && info.curve.points.length > 0 && (
        <LossCurve title="Its training run" help="The loss of the whole training run this checkpoint belongs to; the line marks the step its weights come from."
          data={{ ...info.curve, uniform: info.curve.uniform ?? 0, reference: null,
            mark: { step: weightsAt, label: `v${ck.number}` } }} />
      )}

      <section className="card ck-grid">
        <dl>
          <h4>Model</h4>
          <Row label="Parameters">{compact(m?.params)}{m?.trainable != null && m.params != null && m.trainable < m.params &&
            <span className="muted"> · {compact(m.trainable)} trained</span>}</Row>
          <Row label="Layers · width · heads">{m ? `${m.n_layers ?? '–'} · ${m.d_model ?? '–'} · ${m.n_heads ?? '–'}` : '–'}</Row>
          <Row label="Context">{m?.context != null ? `${fmtInt(m.context)} tokens` : '–'}</Row>
          <Row label="Vocabulary">{m?.vocab_size != null ? `${fmtInt(m.vocab_size)} tokens` : '–'}
            {m?.tokenizer && <span className="muted"> · {humanize(m.tokenizer)}</span>}</Row>
          {m?.method && <Row label="Fine-tuning">{humanize(m.method)}</Row>}
        </dl>
        <dl>
          <h4>Training settings</h4>
          <Row label="Learning rate">{t?.learning_rate != null ? t.learning_rate.toExponential(1) : '–'}
            {t?.schedule && <span className="muted"> · {humanize(t.schedule)}</span>}</Row>
          <Row label="Warm-up">{t?.warmup_steps != null ? `${fmtInt(t.warmup_steps)} steps` : '–'}</Row>
          <Row label="Batch">{t?.batch_size != null ? `${t.batch_size} × ${t.seq_len ?? '–'} tokens` : '–'}
            {t?.accumulation && t.accumulation > 1 && <span className="muted"> · {t.accumulation} steps accumulated</span>}</Row>
          <Row label="Optimiser · precision">{t?.optimizer ?? '–'} · {t?.precision ?? '–'}</Row>
          <Row label="Computer">{info.remote?.gpu ? `${info.remote.gpu} (${info.remote.provider ?? 'cloud'})` : String(s.device ?? '–')}</Row>
        </dl>
        <dl>
          <h4>Data</h4>
          <Row label="Files">{ck.data.files.length ? ck.data.files.map((f) => f.name).join(', ') : '–'}</Row>
          <Row label="Training tokens">{compact(ck.data.train_tokens)}</Row>
          {ck.data.available && Object.entries(ck.data.available.lines).map(([split, n]) => (
            <Row key={split} label={`${humanize(split)} lines`}>{fmtInt(n)}</Row>
          ))}
        </dl>
      </section>
    </div>
  )
}

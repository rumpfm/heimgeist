// The chat window: talk to any saved checkpoint of any project (backend core/chat.py).

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { api, type ChatCheckpoint, type ChatMessage, type ChatSettings } from '../api'
import { load } from '../tabs'
import * as I from './icons'
import { ChatText } from './ChatText'

const STATE_KEY = 'heimgeist.chat'

interface Turn extends ChatMessage { meta?: string; error?: string }
interface Saved { model: string | null; settings: ChatSettings; turns: Turn[] }

const DEFAULTS: ChatSettings = { mode: 'chat', sampling: 'top_p', temperature: 0.8, top_k: 40, top_p: 0.9, max_tokens: 300, seed: null }
const SAMPLING: Record<ChatSettings['sampling'], { label: string; help: string }> = {
  greedy: { label: 'Greedy', help: 'Always the most likely next token: the same answer every time.' },
  temperature: { label: 'Temperature', help: 'Draws from all tokens; the temperature sharpens (< 1) or flattens (> 1) the odds.' },
  top_k: { label: 'Top-k', help: 'Draws only among the k most likely tokens.' },
  top_p: { label: 'Top-p (nucleus)', help: 'Draws among the fewest tokens whose probabilities add up to p.' },
}
const keyOf = (c: ChatCheckpoint) => `${c.run}:${c.version}`

export function ChatWindow() {
  const saved = useMemo(() => load<Saved>(STATE_KEY, { model: null, settings: DEFAULTS, turns: [] }), [])
  const [checkpoints, setCheckpoints] = useState<ChatCheckpoint[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [model, setModel] = useState<string | null>(saved.model)
  const [settings, setSettings] = useState<ChatSettings>({ ...DEFAULTS, ...saved.settings })
  const [turns, setTurns] = useState<Turn[]>(saved.turns)
  const [draft, setDraft] = useState('')
  const [busy, setBusy] = useState<AbortController | null>(null)
  const [panel, setPanel] = useState(false)
  // The log follows the text as it is written only while it is scrolled to the bottom; scrolled up, it stays put.
  const log = useRef<HTMLDivElement>(null)
  const following = useRef(true)
  const [away, setAway] = useState(false)
  const toBottom = useCallback(() => {
    const el = log.current
    if (el) el.scrollTop = el.scrollHeight
    following.current = true
    setAway(false)
  }, [])
  const onScroll = () => {
    const el = log.current
    if (!el) return
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 40
    following.current = atBottom
    setAway(!atBottom)
  }

  useEffect(() => {
    api.chatCheckpoints().then((cs) => {
      setCheckpoints(cs)
      if (!cs.length) return
      setModel((m) => {
        if (m && cs.some((c) => keyOf(c) === m)) return m
        // Start with the newest conversation model, else the newest checkpoint.
        const newest = (xs: ChatCheckpoint[]) => xs.reduce((a, b) => ((b.trained_at ?? '') > (a.trained_at ?? '') ? b : a))
        const talking = cs.filter((c) => c.conversation)
        const pick = newest(talking.length ? talking : cs)
        setSettings((s) => ({ ...s, mode: pick.conversation ? 'chat' : 'complete' }))
        return keyOf(pick)
      })
    }, (e: Error) => setError(e.message))
  }, [])
  useEffect(() => { localStorage.setItem(STATE_KEY, JSON.stringify({ model, settings, turns: turns.slice(-100) })) },
    [model, settings, turns])
  // Before the browser paints, so new text never shows for a frame below the fold.
  useLayoutEffect(() => {
    const el = log.current
    if (el && following.current) el.scrollTop = el.scrollHeight
  }, [turns])
  useEffect(() => () => busy?.abort(), [busy])

  const current = checkpoints?.find((c) => keyOf(c) === model) ?? null
  const groups = useMemo(() => {
    const g = new Map<string, ChatCheckpoint[]>()
    for (const c of checkpoints ?? []) g.set(c.project_name, [...(g.get(c.project_name) ?? []), c])
    return [...g.entries()]
  }, [checkpoints])
  const set = (p: Partial<ChatSettings>) => setSettings((s) => ({ ...s, ...p }))

  const send = () => {
    const text = draft.trim()
    if (!text || !current || busy) return
    const asked: Turn[] = settings.mode === 'chat' ? [...turns.filter((t) => !t.error), { role: 'user', content: text }]
      : [{ role: 'user', content: text }]
    const controller = new AbortController()
    setTurns((t) => [...t, { role: 'user', content: text }, { role: 'assistant', content: '' }])
    setDraft('')
    setBusy(controller)
    following.current = true // sending goes back to the newest message
    const update = (f: (t: Turn) => Turn) => setTurns((ts) => [...ts.slice(0, -1), f(ts[ts.length - 1])])
    let started = 0, dropped = 0
    api.chat({ run: current.run, version: current.version, messages: asked.map(({ role, content }) => ({ role, content })), ...settings },
      (item) => {
        if (item.start) { started = Number(item.prompt_tokens); dropped = Number(item.dropped_turns) }
        if (typeof item.text === 'string') update((t) => ({ ...t, content: t.content + item.text }))
        if (item.done) {
          const n = Number(item.tokens), s = Number(item.seconds)
          const parts = [`${n} tokens`, `${s ? Math.round(n / s) : 0} tokens/s`, `prompt ${started} tokens`]
          if (item.reason === 'length') parts.push('stopped at the length limit')
          if (dropped) parts.push(`${dropped} earliest turn${dropped === 1 ? '' : 's'} left out to fit the context`)
          update((t) => ({ ...t, meta: parts.join(' · ') }))
        }
      }, controller.signal)
      .catch((e: Error) => { if (e.name !== 'AbortError') update((t) => ({ ...t, error: e.message })) })
      .finally(() => setBusy(null))
  }

  const stop = () => { busy?.abort(); setBusy(null) }

  return (
    <div className="chat">
      <header className="chat-bar">
        <label className="chat-model">
          <span className="sr-only">Model</span>
          <select value={model ?? ''} disabled={!checkpoints?.length} onChange={(e) => {
            const c = checkpoints?.find((x) => keyOf(x) === e.target.value)
            setModel(e.target.value)
            if (c) set({ mode: c.conversation ? 'chat' : 'complete' })
          }}>
            {!checkpoints?.length && <option value="">{checkpoints ? 'No saved checkpoints yet' : 'Reading the checkpoints…'}</option>}
            {groups.map(([project, cs]) => (
              <optgroup key={project} label={project}>
                {cs.map((c) => (
                  <option key={keyOf(c)} value={keyOf(c)}>{c.run_name} · {c.phase_name} · {c.label}</option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
        <div className="segmented chat-mode" role="group" aria-label="Mode">
          {(['chat', 'complete'] as const).map((m) => (
            <button key={m} type="button" className={settings.mode === m ? 'on' : ''} aria-pressed={settings.mode === m}
              title={m === 'chat' ? 'Questions and answers, as in SFT training' : 'The model continues your text, as in pre-training'}
              onClick={() => set({ mode: m })}>{m === 'chat' ? 'Chat' : 'Complete'}</button>
          ))}
        </div>
        <button type="button" className={`icon-button${panel ? ' on' : ''}`} aria-expanded={panel} title="Sampling settings"
          aria-label="Sampling settings" onClick={() => setPanel(!panel)}><I.Sliders /></button>
        <button type="button" className="small" disabled={!turns.length || !!busy} onClick={() => setTurns([])}>
          <I.Plus size={14} /> New chat</button>
      </header>
      {panel && <SettingsPanel s={settings} set={set} onReset={() => setSettings({ ...DEFAULTS, mode: settings.mode })} />}
      {current && (
        <p className="chat-model-info muted small">
          {current.project_name} · {current.run_name} · {current.label}
          {current.params ? ` · ${(current.params / 1e6).toFixed(1)}M parameters` : ''}
          {current.context ? ` · context ${current.context} tokens` : ''}
          {settings.mode === 'chat' && !current.conversation ? ' · not trained on conversations: Complete may suit it better' : ''}
        </p>
      )}
      {error && <div className="banner banner-error">{error}</div>}

      <div className="chat-log-wrap">
      <div className="chat-log" ref={log} onScroll={onScroll} aria-live="polite">
        {!turns.length && (
          <div className="chat-empty muted">
            {settings.mode === 'chat' ? 'Ask the model something.' : 'Write the start of a text; the model continues it.'}
          </div>
        )}
        {turns.map((t, i) => (
          <div key={i} className={`chat-msg chat-${t.role}`}>
            <div className="chat-bubble">
              {t.role === 'assistant' && settings.mode === 'complete' && turns[i - 1] &&
                <span className="chat-prompt">{turns[i - 1].content}</span>}
              {t.role === 'assistant' ? <ChatText text={t.content} /> : t.content}
              {busy && i === turns.length - 1 && <span className="chat-caret" aria-hidden />}
            </div>
            {t.error && <p className="run-error small">{t.error}</p>}
            {t.meta && <p className="chat-meta muted small">{t.meta}</p>}
          </div>
        ))}
      </div>
      {away && turns.length > 0 && (
        <button type="button" className="chat-jump small" onClick={toBottom}>
          <I.ChevronRight size={14} className="chat-jump-icon" /> {busy ? 'Follow the answer' : 'Jump to latest'}</button>
      )}
      </div>

      <form className="chat-compose" onSubmit={(e) => { e.preventDefault(); send() }}>
        <textarea rows={2} value={draft} placeholder={settings.mode === 'chat' ? 'Message the model' : 'Text to continue'}
          aria-label="Message" disabled={!current}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send() } }} />
        {busy
          ? <button type="button" className="chat-send" title="Stop" aria-label="Stop" onClick={stop}><I.Stop /></button>
          : <button type="submit" className="chat-send primary" title="Send (Enter)" aria-label="Send" disabled={!draft.trim() || !current}><I.Send /></button>}
      </form>
      <p className="chat-hint muted small">Enter sends, Shift+Enter starts a new line.</p>
    </div>
  )
}

function SettingsPanel({ s, set, onReset }: { s: ChatSettings; set: (p: Partial<ChatSettings>) => void; onReset: () => void }) {
  const greedy = s.sampling === 'greedy'
  return (
    <section className="chat-settings" aria-label="Sampling settings">
      <label>Sampling
        <select value={s.sampling} onChange={(e) => set({ sampling: e.target.value as ChatSettings['sampling'] })}>
          {Object.entries(SAMPLING).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
        </select>
        <span className="muted small">{SAMPLING[s.sampling].help}</span>
      </label>
      <Slider label="Temperature" value={s.temperature} min={0} max={2} step={0.05} disabled={greedy}
        onChange={(v) => set({ temperature: v })} hint="0 always takes the most likely token." />
      {s.sampling === 'top_k' && <Slider label="Top-k" value={s.top_k} min={1} max={200} step={1} onChange={(v) => set({ top_k: v })} />}
      {s.sampling === 'top_p' && <Slider label="Top-p" value={s.top_p} min={0.05} max={1} step={0.01} onChange={(v) => set({ top_p: v })} />}
      <Slider label="Maximum length (tokens)" value={s.max_tokens} min={16} max={1000} step={8} onChange={(v) => set({ max_tokens: v })} />
      <label>Seed
        <input type="number" value={s.seed ?? ''} placeholder="random" min={0}
          onChange={(e) => set({ seed: e.target.value === '' ? null : Math.max(0, Math.floor(Number(e.target.value))) })} />
        <span className="muted small">The same seed and settings give the same answer.</span>
      </label>
      <button type="button" className="link small" onClick={onReset}>Reset to defaults</button>
    </section>
  )
}

function Slider({ label, value, min, max, step, onChange, disabled, hint }: {
  label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; disabled?: boolean; hint?: string
}) {
  return (
    <label className={disabled ? 'off' : ''}>{label} <span className="mono">{value}</span>
      <input type="range" min={min} max={max} step={step} value={value} disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))} />
      {hint && <span className="muted small">{hint}</span>}
    </label>
  )
}

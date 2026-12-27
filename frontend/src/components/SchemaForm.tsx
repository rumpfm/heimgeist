// Renders a step's parameter form from its JSON schema.
// Supported: enums (select), booleans, integers/numbers (optionally nullable), strings,
// plus Heimgeist extensions x-group, x-advanced, x-visible-if and x-unit.

import { useState } from 'react'
import type { ConfigSchema, FieldSchema, Finding, Level, Option, Values } from '../api'
import { humanize } from '../format'
import { FilesField } from './FilesField'
import { Help } from '../help'
import * as I from './icons'

const LOCK_HELP = `## Fixed with the model
This setting shapes the model's weights or its tokens. After the first training of a project it stays as it is, so every checkpoint of the project is the same kind of model and they can be compared and continued from each other.

Changing it starts a new project: every other setting comes along, the uploaded files are shared and the test sets are copied.`

const LEVEL_RANK: Record<Level, number> = { error: 3, warning: 2, info: 1, tip: 0 }

interface ResolvedField {
  name: string
  schema: FieldSchema
  type: FieldSchema['type']
  nullable: boolean
}

function resolve(name: string, schema: FieldSchema): ResolvedField {
  if (schema.anyOf) {
    const inner = schema.anyOf.find((s) => s.type !== 'null') ?? {}
    return { name, schema: { ...inner, ...schema, anyOf: undefined }, type: inner.type, nullable: true }
  }
  return { name, schema, type: schema.type, nullable: false }
}


function isVisible(f: ResolvedField, values: Values, task: string, kind: string): boolean {
  const tasks = f.schema['x-tasks']
  if (tasks && !tasks.includes(task)) return false
  const kinds = f.schema['x-kinds']
  if (kinds && !kinds.includes(kind)) return false
  const cond = f.schema['x-visible-if']
  if (!cond) return true
  return Object.entries(cond).every(([other, allowed]) => allowed.includes(values[other]))
}

/** Wide enough for every value in the field's range, and for what it shows now. */
function numberWidth(field: ResolvedField, ...shown: string[]): string {
  const { minimum, maximum } = field.schema
  const longest = Math.max(...[minimum, maximum].filter((x) => x !== undefined).map((x) => String(x).length),
    ...shown.map((s) => s.length), field.type === 'integer' ? 6 : 8)
  return `calc(${Math.min(longest, 24) + 1}ch + 1.4rem)`
}

function NumberInput({ field, value, onChange, id, auto, emptyLabel, off, late }: {
  field: ResolvedField; value: unknown; onChange: (v: unknown) => void; id: string
  auto?: number // the value an empty (automatic) field stands for: shown in the field
  emptyLabel?: string // what an empty value means when there is no number for it, e.g. "no limit"
  off?: boolean // greyed out: shown, but not used with the current choices
  late?: boolean // typing changes only the text; the value counts when the field is left or Enter is pressed
}) {
  const parse = (t: string): unknown => {
    if (t.trim() === '') return field.nullable ? null : ''
    const n = Number(t)
    return Number.isFinite(n) ? n : t
  }
  const [text, setText] = useState(value == null ? '' : String(value))
  const [lastValue, setLastValue] = useState(value)
  // Follow external changes (applied fixes, reset) without fighting the user's typing.
  if (value !== lastValue) {
    setLastValue(value)
    if (parse(text) !== value) setText(value == null ? '' : String(value))
  }

  // On automatic, the field shows the value Heimgeist picks; typing makes it your own value.
  const [editing, setEditing] = useState(false)
  const automatic = value == null && auto !== undefined
  const shown = automatic && !editing ? String(auto) : text

  const { minimum, maximum } = field.schema
  const slider = field.type === 'number' && minimum !== undefined && maximum !== undefined && maximum <= 10
  return (
    <div className="number-row">
      {slider && (
        <input type="range" min={minimum} max={maximum} step={0.05}
          value={typeof value === 'number' ? value : typeof auto === 'number' ? auto : 0}
          onChange={(e) => onChange(Number(e.target.value))} aria-hidden tabIndex={-1} disabled={off} />
      )}
      <input id={id} type="text" inputMode={field.type === 'integer' ? 'numeric' : 'decimal'} value={shown} disabled={off}
        style={{ width: numberWidth(field, shown, auto === undefined ? '' : String(auto)) }}
        placeholder={field.nullable && auto === undefined ? (emptyLabel ?? 'no limit') : undefined}
        onFocus={() => { if (automatic) setText(String(auto)); setEditing(true) }}
        onBlur={() => {
          setEditing(false)
          if (late) { // the value stays as it is until the change is accepted elsewhere
            if (parse(text) !== value) onChange(parse(text))
            setText(value == null ? '' : String(value))
          }
        }}
        onKeyDown={(e) => { if (late && e.key === 'Enter') e.currentTarget.blur() }}
        onChange={(e) => { setText(e.target.value); if (!late) onChange(parse(e.target.value)) }} />
      {auto !== undefined && (automatic
        ? <span className="auto-tag" title="Heimgeist picks this value; type to choose your own">automatic</span>
        : <button type="button" className="link small" disabled={off}
          onClick={() => { setText(''); onChange(null) }}>Back to automatic ({String(auto)})</button>)}
    </div>
  )
}

interface FieldEnv {
  projectId: string; options?: Option[]; off?: boolean
  late?: boolean // a typed value counts once the field is left or Enter is pressed (a locked field: a change opens a dialog)
}

/** A choice shown as cards with a description and an optional example, for decisions worth explaining. */
function ChoiceCards({ id, value, options, onChange }: {
  id: string; value: unknown; options: Option[]; onChange: (v: unknown) => void
}) {
  return (
    <div id={id} className="choice-cards" role="radiogroup">
      {options.map((o) => {
        const on = o.value === value
        return (
          <label key={String(o.value)} className={`choice-card${on ? ' selected' : ''}`}>
            <input type="radio" name={id} checked={on} onChange={() => onChange(o.value)} />
            <span className="choice-head">
              <strong>{o.label}</strong>
              {o.hint && <span className="muted small">{o.hint}</span>}
            </span>
            {o.description && <span className="small">{o.description}</span>}
            {o.example && <pre className="code">{o.example}</pre>}
          </label>
        )
      })}
    </div>
  )
}

/** Tick several of the offered values. An empty value means "not chosen yet": the defaults are ticked. */
function Checklist({ id, value, options, onChange }: {
  id: string; value: string[]; options: Option[]; onChange: (v: string[]) => void
}) {
  const ticked = options.filter((o) => (value.length ? value.includes(String(o.value)) : o.default)).map((o) => String(o.value))
  const toggle = (name: string) => onChange(options.map((o) => String(o.value))
    .filter((v) => (v === name ? !ticked.includes(v) : ticked.includes(v))))
  return (
    <ul id={id} className="checklist">
      {options.map((o) => {
        const name = String(o.value)
        const on = ticked.includes(name)
        const last = on && ticked.length === 1 // at least one stays ticked
        return (
          <li key={name}>
            <label className={on ? 'on' : ''}>
              <input type="checkbox" checked={on} disabled={last} onChange={() => toggle(name)} />
              <span className="file-name">{o.label}</span>
              <span className="muted small">{o.hint}</span>
              {o.example && <span className="checklist-example muted small">{o.example}</span>}
            </label>
          </li>
        )
      })}
    </ul>
  )
}

function FieldControl({ field, value, onChange, env }: {
  field: ResolvedField; value: unknown; onChange: (v: unknown) => void; env: FieldEnv
}) {
  const id = `f-${field.name}`
  const options = env.options
  if (field.schema['x-widget'] === 'cards' && options?.length) {
    return <ChoiceCards id={id} value={value} options={options} onChange={onChange} />
  }
  if (field.schema['x-widget'] === 'checklist') {
    return options?.length
      ? <Checklist id={id} value={(value as string[]) ?? []} options={options} onChange={onChange} />
      : <p className="muted small">Appears once your data is loaded.</p>
  }
  if (field.schema['x-widget'] === 'files') {
    return <FilesField id={id} projectId={env.projectId} value={(value as string[]) ?? []} options={options ?? []}
      onChange={onChange} accept={field.schema['x-accept']} />
  }
  if (options && field.type === 'string') {
    const known = options.some((o) => o.value === value)
    return (
      <select id={id} value={String(value ?? '')} onChange={(e) => onChange(e.target.value)}>
        {!known && <option value={String(value ?? '')}>{value ? String(value) : 'Choose…'}</option>}
        {options.map((o) => (
          <option key={String(o.value)} value={String(o.value)}>{o.label}{o.hint ? ` · ${o.hint}` : ''}</option>
        ))}
      </select>
    )
  }
  if (field.schema.enum) {
    return (
      <select id={id} value={String(value)} onChange={(e) => onChange(e.target.value)}>
        {field.schema.enum.map((o) => <option key={o} value={o}>{humanize(o)}</option>)}
      </select>
    )
  }
  if (field.type === 'boolean') {
    return (
      <label className="switch">
        <input id={id} type="checkbox" checked={Boolean(value)} onChange={(e) => onChange(e.target.checked)} />
        <span>{value ? 'On' : 'Off'}</span>
      </label>
    )
  }
  if (field.type === 'integer' || field.type === 'number') {
    const empty = options?.find((o) => o.value === null)
    const auto = typeof empty?.resolved === 'number' ? empty.resolved : undefined
    return <NumberInput field={field} value={value} onChange={onChange} id={id} auto={auto} emptyLabel={empty?.label}
      off={env.off} late={env.late} />
  }
  return <input id={id} type="text" value={String(value ?? '')} onChange={(e) => onChange(e.target.value)} />
}

/** The field's explanation, with why Heimgeist picks its automatic choice as a section after the opening. */
function helpText(f: ResolvedField, options: Option[] | undefined): string | undefined {
  const auto = options?.find((o) => o.why && (o.value === null || o.value === 'auto'))
  const own = f.schema.description ?? ''
  if (!auto?.why) return own || undefined
  const why = `## ${auto.label}\n${auto.why}`
  const at = own.indexOf('\n## ')
  return at < 0 ? [own, why].filter(Boolean).join('\n\n') : `${own.slice(0, at)}\n\n${why}\n${own.slice(at)}`
}

export function SchemaForm({ schema, values, findings, onChange, task, kind = 'scratch', projectId, options, disabled = {}, locked = {}, only }: {
  schema: ConfigSchema
  values: Values
  findings: Finding[]
  onChange: (name: string, value: unknown) => void
  task: string
  kind?: string
  projectId: string
  options: Record<string, Option[]>
  disabled?: Record<string, string> // greyed-out fields, with the reason
  locked?: Record<string, string> // fields that define the model, fixed since the first training: why
  only?: string[] // show just these fields (the active substep)
}) {
  const fields = Object.entries(schema.properties)
    .filter(([n, s]) => (!only || only.includes(n)) && s['x-widget'] !== 'alternative') // shown by the step page
    .map(([n, s]) => resolve(n, s))

  const worst = (name: string): Level | null => {
    const levels = findings.filter((f) => f.params.includes(name)).map((f) => f.level)
    return levels.length ? levels.reduce((a, b) => (LEVEL_RANK[b] > LEVEL_RANK[a] ? b : a)) : null
  }

  const shown = fields.filter((f) => isVisible(f, values, task, kind))

  const groups: [string, ResolvedField[]][] = []
  for (const f of shown) {
    const g = f.schema['x-group'] ?? 'General'
    const entry = groups.find(([name]) => name === g)
    if (entry) entry[1].push(f)
    else groups.push([g, [f]])
  }

  return (
    <div className="schema-form">
      {groups.map(([group, gFields]) => (
        <fieldset key={group}>
          {groups.length > 1 && <legend>{group}</legend>}
          {gFields.map((f) => {
            const level = worst(f.name)
            const off = disabled[f.name]
            const lock = locked[f.name]
            const help = helpText(f, options[f.name])
            return (
              <div key={f.name} aria-disabled={off ? true : undefined}
                className={`field${level ? ` field-${level}` : ''}${f.schema['x-widget'] === 'cards' ? ' field-wide' : ''}${off ? ' field-off' : ''}${lock ? ' field-locked' : ''}`}>
                <div className="field-label">
                  {lock && <span className="lock-mark" title={lock}><I.Lock size={13} /></span>}
                  <label htmlFor={`f-${f.name}`}>{f.schema.title ?? f.name}</label>
                  {f.schema['x-unit'] && <span className="unit">{f.schema['x-unit']}</span>}
                  {f.schema['x-advanced'] && <span className="expert-tag" title="An expert setting: the default suits most cases">expert</span>}
                  <Help title={f.schema.title ?? f.name} text={lock ? [help, LOCK_HELP].filter(Boolean).join('\n\n') : help} />
                </div>
                <FieldControl field={f} value={values[f.name]} onChange={(v) => onChange(f.name, v)}
                  env={{ projectId, options: options[f.name], off: Boolean(off), late: Boolean(lock) }} />
                {off && <p className="help field-off-why">{off}</p>}
              </div>
            )
          })}
        </fieldset>
      ))}
    </div>
  )
}

import { useRef, useState } from 'react'
import { api, type Option } from '../api'

function size(bytes: number | string | null): string {
  return typeof bytes === 'string' ? bytes : bytes == null ? '' : `${(bytes / 1e6).toFixed(2)} MB`
}

/** Upload files into the project (button or drag and drop) and tick the ones to use. */
export function FilesField({ id, projectId, value, options, onChange, accept = '.jsonl' }: {
  accept?: string
  id: string
  projectId: string
  value: string[]
  options: Option[]
  onChange: (v: string[]) => void
}) {
  const input = useRef<HTMLInputElement>(null)
  const [busy, setBusy] = useState(false)
  const [drag, setDrag] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function add(files: File[]) {
    if (!files.length) return
    setBusy(true)
    setError(null)
    try {
      const saved = await api.upload(projectId, files)
      // Newly uploaded files are selected right away.
      onChange([...new Set([...value, ...saved.map((f) => f.name)])])
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e))
    } finally {
      setBusy(false)
      if (input.current) input.current.value = ''
    }
  }

  async function remove(name: string) {
    if (!window.confirm(`Remove ${name} from this project?`)) return
    try {
      await api.deleteUpload(projectId, name)
      onChange(value.filter((v) => v !== name))
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e))
    }
  }

  const toggle = (name: string) => onChange(value.includes(name) ? value.filter((v) => v !== name) : [...value, name])

  return (
    <div className="files-field">
      <div
        className={`dropzone${drag ? ' drag' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); add([...e.dataTransfer.files]) }}
      >
        <button id={id} type="button" onClick={() => input.current?.click()} disabled={busy}>
          {busy ? 'Uploading…' : 'Choose files…'}
        </button>
        <span className="muted small">or drop them here ({accept === '.zip' ? 'a .zip package exported from Heimgeist' : '.jsonl, UTF-8'})</span>
        <input ref={input} type="file" accept={accept} multiple hidden onChange={(e) => add([...(e.target.files ?? [])])} />
      </div>
      {error && <p className="run-error small">{error}</p>}
      {options.length > 0 && (
        <ul className="file-list">
          {options.map((o) => {
            const name = String(o.value)
            return (
              <li key={name}>
                <label>
                  <input type="checkbox" checked={value.includes(name)} onChange={() => toggle(name)} />
                  <span className="file-name">{name}</span>
                  <span className="muted small">{size(o.hint)}</span>
                </label>
                <button type="button" className="link small" onClick={() => remove(name)}>Remove</button>
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}

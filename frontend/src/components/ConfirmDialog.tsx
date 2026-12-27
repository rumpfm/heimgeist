import { useEffect, useRef, useState, type ReactNode } from 'react'

/** A modal question before something that cannot be undone. Escape and Cancel (focused first) keep things as they are.
 * With `typeToConfirm`, the button only works once that word is typed. */
export function ConfirmDialog({ title, confirmLabel, busy, error, onConfirm, onCancel, typeToConfirm, children }: {
  title: string
  confirmLabel: string
  busy: boolean
  error: string | null
  onConfirm: () => void
  onCancel: () => void
  typeToConfirm?: string
  children: ReactNode
}) {
  const ref = useRef<HTMLDialogElement>(null)
  const [typed, setTyped] = useState('')
  const ready = !typeToConfirm || typed.trim().toLowerCase() === typeToConfirm
  useEffect(() => {
    const d = ref.current
    if (d && !d.open) d.showModal()
  }, [])
  return (
    <dialog ref={ref} className="confirm-dialog" aria-labelledby="confirm-title" onCancel={(e) => { e.preventDefault(); onCancel() }}>
      <h3 id="confirm-title">{title}</h3>
      {children}
      {typeToConfirm && (
        <label className="type-confirm small"><span>Type <strong>{typeToConfirm}</strong> to confirm</span>
          <input value={typed} autoFocus autoComplete="off" spellCheck={false} onChange={(e) => setTyped(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter' && ready && !busy) onConfirm() }} /></label>
      )}
      {error && <p className="run-error small">{error}</p>}
      <div className="dialog-actions">
        <button type="button" autoFocus={!typeToConfirm} onClick={onCancel}>Cancel</button>
        <button type="button" className="danger" disabled={busy || !ready} onClick={onConfirm}>{confirmLabel}</button>
      </div>
    </dialog>
  )
}

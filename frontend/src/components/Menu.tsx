// The ⋯ options menu: a button that opens a short list of actions. Closes on a click elsewhere and on Escape.

import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import * as I from './icons'

export interface MenuItem { label: string; icon?: ReactNode; danger?: boolean; onClick: () => void }

export function OptionsMenu({ items, label = 'Options', open: openProp, onToggle, className }: {
  items: MenuItem[]
  label?: string
  open?: boolean // controlled from outside (the explorer keeps one menu open at a time)
  onToggle?: (open: boolean) => void
  className?: string
}) {
  const [own, setOwn] = useState(false)
  const open = openProp ?? own
  const setOpen = useCallback((o: boolean) => { if (onToggle) onToggle(o); else setOwn(o) }, [onToggle])
  const ref = useRef<HTMLDivElement>(null)
  const [at, setAt] = useState<{ top: number; left: number } | null>(null)
  useEffect(() => {
    if (!open) return
    const away = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false) }
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('mousedown', away)
    document.addEventListener('keydown', esc)
    return () => { document.removeEventListener('mousedown', away); document.removeEventListener('keydown', esc) }
  }, [open, setOpen])
  return (
    <div className="menu-anchor" ref={ref}>
      <button type="button" className={`icon-button${className ? ` ${className}` : ''}`} title={label} aria-label={label}
        aria-haspopup="menu" aria-expanded={open} onClick={(e) => {
          const r = e.currentTarget.getBoundingClientRect()
          setAt({ top: r.bottom + 2, left: Math.min(r.left, window.innerWidth - 200) }) // fixed: no parent cuts it off
          setOpen(!open)
        }}><I.More /></button>
      {open && at && (
        <div className="menu" role="menu" style={{ top: at.top, left: at.left }}>
          {items.map((it, i) => (
            <button key={it.label} type="button" role="menuitem" autoFocus={i === 0} className={it.danger ? 'danger-item' : ''}
              onClick={() => { setOpen(false); it.onClick() }}>{it.icon}{it.label}</button>
          ))}
        </div>
      )}
    </div>
  )
}

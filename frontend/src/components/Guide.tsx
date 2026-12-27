// The "?" at the top right of the window: a very short guide to using the app.

import { useEffect, useRef, useState } from 'react'

const STEPS: [string, string][] = [
  ['Make a project', 'Click + next to Projects on the left.'],
  ['Pre-train', 'Add your text on the Data step, then run Tokenizer, Model and Training in order.'],
  ['Anneal (optional)', 'In the project overview, click a checkpoint and choose Anneal to polish it on your best text.'],
  ['Teach it to answer', 'Click a checkpoint and choose SFT to train it on questions and answers.'],
  ['Try it', 'Open the Chat Window and pick any checkpoint.'],
]

export function GuideButton() {
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const close = (e: MouseEvent | KeyboardEvent) => {
      if (e instanceof KeyboardEvent ? e.key === 'Escape' : !box.current?.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', close)
    document.addEventListener('keydown', close)
    return () => { document.removeEventListener('mousedown', close); document.removeEventListener('keydown', close) }
  }, [open])
  return (
    <div ref={box} className="guide">
      <button type="button" className={`guide-button${open ? ' on' : ''}`} aria-expanded={open} aria-label="How to use Heimgeist"
        title="How to use Heimgeist" onClick={() => setOpen(!open)}>?</button>
      {open && (
        <div className="guide-pop" role="dialog" aria-label="How to use Heimgeist">
          <h3>How to use Heimgeist</h3>
          <ol>
            {STEPS.map(([title, text]) => <li key={title}><strong>{title}.</strong> {text}</li>)}
          </ol>
        </div>
      )}
    </div>
  )
}

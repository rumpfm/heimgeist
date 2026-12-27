// The "?" button that opens an explanation in the assistant column.

import { useContext } from 'react'
import { HelpContext } from './helpContext'

export function Help({ title, text }: { title: string; text?: string | null }) {
  const { topic, show } = useContext(HelpContext)
  if (!text) return null
  const open = topic?.title === title && topic.text === text
  return (
    <button type="button" className={`help-button${open ? ' on' : ''}`} aria-label={`Explain: ${title}`}
      aria-expanded={open} title="Explain this"
      onClick={(e) => { e.preventDefault(); e.stopPropagation(); show(open ? null : { title, text }) }}>
      ?
    </button>
  )
}

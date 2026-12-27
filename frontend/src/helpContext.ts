// Explanations stay out of the way until asked for; the open one is shown in the assistant column.

import { createContext } from 'react'

export interface HelpTopic { title: string; text: string }

export const HelpContext = createContext<{ topic: HelpTopic | null; show: (t: HelpTopic | null) => void }>({
  topic: null,
  show: () => {},
})

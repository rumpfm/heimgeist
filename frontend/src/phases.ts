// The three phases of a project. Mirrors BASE_PHASES in backend core/project.py.

import type { Phase } from './api'

export interface PhaseInfo {
  id: Phase
  title: string
  optional?: boolean
  help: string
  startsFrom: Phase[] // the phases whose checkpoints a run of this phase may start from
}

export const PHASES: PhaseInfo[] = [
  {
    id: 'pretraining', title: 'Pre-training', startsFrom: [],
    help: `The model learns language from scratch, from a large amount of plain text.

## In this phase
- **Data**: the text, one \`{"text": "..."}\` per line.
- **Tokenizer**: its vocabulary is fixed here, for every later phase.
- **Embeddings**, **Architecture**: the design of the model.
- **Training**: the weights. Every finished run is saved as a checkpoint.

## Typical data
As much mixed text as possible: web pages, books, code. The more tokens, the more the model knows.`,
  },
  {
    id: 'annealing', title: 'Annealing', optional: true, startsFrom: ['pretraining', 'annealing'],
    help: `Training goes on from a checkpoint, on a smaller set of high-quality text, while the learning rate falls to zero. The text read last shapes the finished model most (used by Llama 3 and OLMo 2).

## In this phase
- Starts from a pre-training or annealing checkpoint: the tokenizer and the design come with it.
- The learning rate decays to 0 automatically.
- Several annealing runs can start from the same checkpoint (e.g. to compare two mixes), or follow each other.

## Optional
SFT can start straight from a pre-training checkpoint.`,
  },
  {
    id: 'sft', title: 'SFT', startsFrom: ['pretraining', 'annealing', 'sft'],
    help: `Supervised fine-tuning: the model learns to answer, from questions with their answers or from conversations. It learns only from the answers; the questions are read, not learned.

## In this phase
- Starts from any checkpoint: pre-training, annealing or SFT.
- Data: one conversation per line, \`{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}\`, or a question and its answer.
- Usually a few epochs over the data; a long run also keeps a checkpoint from its epochs.`,
  },
]

export const PHASE_BY_ID = Object.fromEntries(PHASES.map((p) => [p.id, p])) as Record<Phase, PhaseInfo>

/** The phases a run may follow a checkpoint of this phase with. */
export const nextPhases = (from: Phase) => PHASES.filter((p) => p.startsFrom.includes(from))


export function compact(n: number | null | undefined): string {
  if (n == null) return '–'
  const a = Math.abs(n)
  if (a >= 1e9) return `${(n / 1e9).toFixed(a >= 1e10 ? 1 : 2)} B`
  if (a >= 1e6) return `${(n / 1e6).toFixed(a >= 1e7 ? 0 : 1)} M`
  if (a >= 1e4) return `${(n / 1e3).toFixed(0)} k`
  return n.toLocaleString('en-US')
}

export function bytes(n: number | null | undefined): string {
  if (n == null) return '–'
  if (n >= 1 << 30) return `${(n / (1 << 30)).toFixed(1)} GB`
  if (n >= 1 << 20) return `${(n / (1 << 20)).toFixed(n >= 10 * (1 << 20) ? 0 : 1)} MB`
  if (n >= 1 << 10) return `${(n / (1 << 10)).toFixed(0)} KB`
  return `${n} B`
}

// Line icons for the navigation, drawn on a 24 × 24 grid with the current text colour (in the style of
// Lucide / Feather, written out here so the app needs no icon package).

import type { ReactNode } from 'react'

function Icon({ children, size = 16, className }: { children: ReactNode; size?: number; className?: string }) {
  return (
    <svg className={`icon${className ? ` ${className}` : ''}`} width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" aria-hidden focusable="false">
      {children}
    </svg>
  )
}

type P = { size?: number; className?: string }

export const ChevronRight = (p: P) => <Icon {...p}><path d="m9 18 6-6-6-6" /></Icon>
export const Plus = (p: P) => <Icon {...p}><path d="M12 5v14M5 12h14" /></Icon>
export const Refresh = (p: P) => (
  <Icon {...p}><path d="M21 12a9 9 0 1 1-2.64-6.36L21 8" /><path d="M21 3v5h-5" /></Icon>
)
export const More = (p: P) => (
  <Icon {...p}><circle cx="5" cy="12" r="1" /><circle cx="12" cy="12" r="1" /><circle cx="19" cy="12" r="1" /></Icon>
)
export const Pencil = (p: P) => (
  <Icon {...p}><path d="M17 3a2.85 2.85 0 0 1 4 4L7.5 20.5 2 22l1.5-5.5Z" /></Icon>
)
export const Lock = (p: P) => (
  <Icon {...p}><rect x="4" y="11" width="16" height="10" rx="2" /><path d="M8 11V7a4 4 0 0 1 8 0v4" /></Icon>
)
export const Trash = (p: P) => (
  <Icon {...p}><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6M10 11v6M14 11v6" /></Icon>
)
export const Close = (p: P) => <Icon {...p}><path d="M18 6 6 18M6 6l12 12" /></Icon>
/** A project: a small graph of checkpoints. */
export const Project = (p: P) => (
  <Icon {...p}><circle cx="5" cy="12" r="2.2" /><circle cx="19" cy="6" r="2.2" /><circle cx="19" cy="18" r="2.2" />
    <path d="M7.2 11.2 16.8 6.8M7.2 12.8l9.6 4.4" /></Icon>
)
/** A run: a play triangle in a circle. */
export const Run = (p: P) => <Icon {...p}><circle cx="12" cy="12" r="9" /><path d="m10 8 6 4-6 4Z" /></Icon>
export const Folder = (p: P) => (
  <Icon {...p}><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z" /></Icon>
)
export const FolderOpen = (p: P) => (
  <Icon {...p}><path d="M3 18V7a2 2 0 0 1 2-2h4l2 2h7a2 2 0 0 1 2 2v1" /><path d="M3 18l2.5-7h16L19 18Z" /></Icon>
)
/** Show a file in Finder: a folder with an arrow out of it. */
export const RevealInFolder = (p: P) => (
  <Icon {...p}><path d="M21 12v5a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h4l2 2h3" /><path d="M17 3h4v4M21 3l-6 6" /></Icon>
)
export const File = (p: P) => (
  <Icon {...p}><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8Z" /><path d="M14 3v5h5" /></Icon>
)
/** JSON and JSON Lines: a file with braces. */
export const FileData = (p: P) => (
  <Icon {...p}><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8Z" /><path d="M14 3v5h5" />
    <path d="M10 12c-1 0-1 .5-1 1.5s-.5 1.5-1 1.5c.5 0 1 .5 1 1.5s0 1.5 1 1.5M14 12c1 0 1 .5 1 1.5s.5 1.5 1 1.5c-.5 0-1 .5-1 1.5s0 1.5-1 1.5" /></Icon>
)
/** Weights (.pt): a grid of numbers. */
export const FileWeights = (p: P) => (
  <Icon {...p}><rect x="4" y="4" width="16" height="16" rx="2" /><path d="M4 9.3h16M4 14.7h16M9.3 4v16M14.7 4v16" /></Icon>
)
export const Cloud = (p: P) => <Icon {...p}><path d="M7 18h10a4 4 0 0 0 .5-7.97A6 6 0 0 0 6.1 9.5 4.25 4.25 0 0 0 7 18Z" /></Icon>
export const Activity = (p: P) => <Icon {...p}><path d="M3 12h4l3 8 4-16 3 8h4" /></Icon>
export const Chat = (p: P) => (
  <Icon {...p}><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20.5l1.4-4.9A8 8 0 1 1 21 12Z" /></Icon>
)
export const Sliders = (p: P) => (
  <Icon {...p}><path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0" /><circle cx="16" cy="6" r="2" />
    <circle cx="10" cy="12" r="2" /><circle cx="18" cy="18" r="2" /></Icon>
)
export const Send = (p: P) => <Icon {...p}><path d="M12 19V5M5 12l7-7 7 7" /></Icon>
export const Stop = (p: P) => <Icon {...p}><rect x="6" y="6" width="12" height="12" rx="2" /></Icon>

// ---- phases, step folders, pages ----
/** Pre-training: reading a lot of text. */
export const BookOpen = (p: P) => (
  <Icon {...p}><path d="M2 5h6a4 4 0 0 1 4 4v11a3 3 0 0 0-3-3H2ZM22 5h-6a4 4 0 0 0-4 4v11a3 3 0 0 1 3-3h7Z" /></Icon>
)
/** Annealing: heat, cooled slowly. */
export const Flame = (p: P) => (
  <Icon {...p}><path d="M12 22c4 0 7-2.7 7-7 0-4-3-6.5-4-10-1.5 2-2 3.5-2 5-1.5-1-2.5-3-2.5-5C7 7.5 5 11 5 15c0 4.3 3 7 7 7Z" /></Icon>
)
/** SFT: taught with examples. */
export const GraduationCap = (p: P) => (
  <Icon {...p}><path d="M22 10 12 5 2 10l10 5 10-5Z" /><path d="M6 12v5c3 2 9 2 12 0v-5M22 10v6" /></Icon>
)
/** A project overview: a dashboard. */
/** A project; `filled` while it is open in the explorer. */
export const Dashboard = ({ filled, ...p }: P & { filled?: boolean }) => (
  <Icon {...p}><g fill={filled ? 'currentColor' : 'none'} fillOpacity={0.28}><rect x="3" y="3" width="7" height="9" rx="1.5" /><rect x="14" y="3" width="7" height="5" rx="1.5" />
    <rect x="14" y="12" width="7" height="9" rx="1.5" /><rect x="3" y="16" width="7" height="5" rx="1.5" /></g></Icon>
)
export const Database = (p: P) => (
  <Icon {...p}><ellipse cx="12" cy="5" rx="8" ry="3" /><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3" /></Icon>
)
/** The tokenizer: cuts text into pieces. */
export const Scissors = (p: P) => (
  <Icon {...p}><circle cx="6" cy="6" r="3" /><circle cx="6" cy="18" r="3" /><path d="M20 4 8.1 15.9M14.5 14.5 20 20M8.1 8.1 12 12" /></Icon>
)
/** The architecture: layers of connected units. */
export const Network = (p: P) => (
  <Icon {...p}><circle cx="5" cy="6" r="2" /><circle cx="5" cy="18" r="2" /><circle cx="19" cy="12" r="2" /><circle cx="12" cy="6" r="2" />
    <circle cx="12" cy="18" r="2" /><path d="M7 6h3M7 18h3M7 7l3.5 9.5M7 17l3.5-9.5M14 7l3.4 3.8M14 17l3.4-3.8" /></Icon>
)
/** Training: the loss going down. */
export const LossCurve = (p: P) => (
  <Icon {...p}><path d="M3 3v18h18" /><path d="M6 6c2 7 4 10 7 11s5 .5 7 .5" /></Icon>
)
/** Evaluation: a gauge. */
export const Gauge = (p: P) => (
  <Icon {...p}><path d="M4.9 18.5A9 9 0 1 1 19.1 18.5" /><path d="m12 14 4-5" /><circle cx="12" cy="14" r="1.5" /></Icon>
)
/** Export: a package to take away. */
export const Package = (p: P) => (
  <Icon {...p}><path d="m3 7.5 9-4.5 9 4.5v9L12 21l-9-4.5Z" /><path d="m3 7.5 9 4.5 9-4.5M12 12v9" /></Icon>
)
/** The model a run starts from. */
export const Anchor = (p: P) => (
  <Icon {...p}><circle cx="12" cy="5" r="2.5" /><path d="M12 7.5V21M5 12H2a10 10 0 0 0 20 0h-3M8 11h8" /></Icon>
)
/** Saved checkpoints. */
export const History = (p: P) => (
  <Icon {...p}><path d="M3 12a9 9 0 1 0 3-6.7L3 8" /><path d="M3 3v5h5M12 7v5l3 2" /></Icon>
)
/** One saved checkpoint. */
export const Bookmark = (p: P) => <Icon {...p}><path d="M6 3h12v18l-6-4-6 4Z" /></Icon>
/** JSON Lines: rows of records. */
export const Rows = (p: P) => (
  <Icon {...p}><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M3 9.3h18M3 14.7h18" /></Icon>
)
export const Archive = (p: P) => (
  <Icon {...p}><rect x="3" y="4" width="18" height="5" rx="1" /><path d="M5 9v10a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V9M10 13h4" /></Icon>
)

/** The icon of a phase: pre-training reads (book), annealing heats (flame), SFT teaches (cap). */
export function PhaseIcon({ phase, ...p }: P & { phase: string | null | undefined }) {
  if (phase === 'pretraining') return <BookOpen {...p} />
  if (phase === 'annealing') return <Flame {...p} />
  if (phase === 'sft') return <GraduationCap {...p} />
  return <Run {...p} />
}

/** The icon of a folder of a run, by what is in it. */
export function FolderIcon({ name, parent, open, ...p }: P & { name: string; parent: string; open: boolean }) {
  if (parent === 'versions/' && /^\d+$/.test(name)) return <Bookmark {...p} />
  const byName: Record<string, (q: P) => React.ReactNode> = {
    versions: LossCurve, base: Anchor, data: Database, tokenizer: Scissors, architecture: Network,
    training: LossCurve, evaluation: Gauge, export: Package,
  }
  const F = byName[name]
  if (F) return <>{F(p)}</>
  return open ? <FolderOpen {...p} /> : <Folder {...p} />
}

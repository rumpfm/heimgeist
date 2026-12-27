import type { SubstepState } from './api'

/** A step's parts and how far the user has got: parts after `current` are greyed out. */
export interface SubstepInfo { substeps: SubstepState[]; current: number }

/** The part the user is working on: the first one that is not complete yet (or the last one). */
export function currentSubstep(subs: SubstepState[]): number {
  const blocked = subs.findIndex((s) => s.blocked)
  return blocked >= 0 ? blocked : subs.length - 1
}

/** Element id of a part's section, for scrolling to it from the sidebar. */
export const substepAnchor = (id: string) => `substep-${id}`

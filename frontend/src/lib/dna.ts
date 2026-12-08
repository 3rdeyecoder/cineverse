import type { DnaTrait } from './types'

/** One colour per DNA dimension, spread along the brand's violet → lilac → sky axis. */
export const DNA_COLORS: Record<string, string> = {
  mind_bending: '#8B5CF6',
  cerebral: '#A78BFA',
  emotional: '#D6B8FF',
  romantic: '#F0ABFC',
  suspense: '#818CF8',
  dark: '#6366F1',
  visual: '#7DD3FC',
  kinetic: '#38BDF8',
  funny: '#5EEAD4',
}
export const DNA_ORDER = ['mind_bending', 'cerebral', 'emotional', 'romantic', 'suspense', 'dark', 'visual', 'kinetic', 'funny']
export const DNA_LABELS: Record<string, string> = {
  mind_bending: 'Mind-Bending', cerebral: 'Thought-Provoking', emotional: 'Emotional', romantic: 'Romantic',
  suspense: 'Suspenseful', dark: 'Dark', visual: 'Visually Distinctive', kinetic: 'Fast-Paced', funny: 'Funny',
}
export const LABEL_TO_KEY = Object.fromEntries(Object.entries(DNA_LABELS).map(([k, v]) => [v, k]))

export function ordered(dna: DnaTrait[]): DnaTrait[] {
  const by = Object.fromEntries(dna.map((d) => [d.key, d]))
  return DNA_ORDER.map((k) => by[k]).filter(Boolean)
}

/** Deterministic pseudo-random in [0,1) from an integer seed (for procedural art). */
export function seeded(seed: number) {
  let s = (seed * 2654435761) >>> 0
  return () => {
    s ^= s << 13; s >>>= 0
    s ^= s >>> 17
    s ^= s << 5; s >>>= 0
    return (s % 10000) / 10000
  }
}

export const SIGNAL_LABELS: Record<string, string> = {
  content: 'Content match', item_cf: 'Similar viewers', als: 'Taste pattern', popularity: 'Community rating',
  preference: 'Your genres', semantic: 'Meaning', lexical: 'Key words', genre: 'Genre', dna: 'DNA traits',
  reference: 'Reference film', quality: 'Quality', personal: 'Your taste', era: 'Era', runtime: 'Runtime',
}
export const SIGNAL_COLORS: Record<string, string> = {
  content: '#8B5CF6', item_cf: '#38BDF8', als: '#7DD3FC', popularity: '#71717A', preference: '#D6B8FF',
  semantic: '#A78BFA', lexical: '#6366F1', genre: '#5EEAD4', dna: '#D6B8FF', reference: '#8B5CF6',
  quality: '#71717A', personal: '#F0ABFC', era: '#FBBF24', runtime: '#FBBF24',
}

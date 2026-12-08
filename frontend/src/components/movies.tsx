import clsx from 'clsx'
import { useRef, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { ChevronLeft, ChevronRight } from 'lucide-react'
import { DnaStrip, MovieArt } from './dna'
import { SIGNAL_COLORS, SIGNAL_LABELS } from '../lib/dna'
import type { MovieCard as Movie } from '../lib/types'

export function Poster({ m, className, compact }: { m: Movie; className?: string; compact?: boolean }) {
  if (m.poster_url) {
    return <img src={m.poster_url} alt="" loading="lazy" className={clsx('object-cover', className)} />
  }
  return <MovieArt id={m.id} title={m.title} year={m.year} scores={m.dna_scores} className={className} showTitle={!compact} />
}

export function MovieCard({ m, footer, className }: { m: Movie; footer?: ReactNode; className?: string }) {
  return (
    <div className={clsx('group relative', className)}>
      <Link to={`/movie/${m.id}`} className="block rounded-card focus-visible:outline-offset-4">
        <div className="relative overflow-hidden rounded-card border border-ink-700/60 transition duration-300 group-hover:-translate-y-1 group-hover:border-violet/50 group-hover:shadow-glow">
          <Poster m={m} className="aspect-[2/3] w-full" />
        </div>
        <div className="mt-3 flex items-start justify-between gap-2">
          <div className="min-w-0">
            <p className="truncate text-sm font-medium text-fg" title={m.title}>{m.title}</p>
            <p className="meta truncate">{[m.year, m.genres.slice(0, 2).join(', ')].filter(Boolean).join(', ')}</p>
          </div>
          <DnaStrip scores={m.dna_scores} size="xs" className="mt-1 shrink-0" />
        </div>
      </Link>
      {footer}
    </div>
  )
}

/** Horizontal reel with scroll buttons on wide screens and native swipe on touch. */
export function Reel({ children, label }: { children: ReactNode; label: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const scroll = (dir: number) => ref.current?.scrollBy({ left: dir * ref.current.clientWidth * 0.85, behavior: 'smooth' })
  return (
    <div className="relative">
      <div ref={ref} role="list" aria-label={label}
        className="no-scrollbar -mx-4 flex snap-x gap-4 overflow-x-auto scroll-smooth px-4 pb-2 sm:-mx-0 sm:px-0">
        {children}
      </div>
      <button onClick={() => scroll(-1)} aria-label={`Scroll ${label} left`}
        className="absolute -left-4 top-[38%] hidden h-10 w-10 items-center justify-center rounded-full border border-ink-700 bg-ink-900/90 text-fg shadow-lift backdrop-blur hover:border-violet lg:flex">
        <ChevronLeft className="h-5 w-5" />
      </button>
      <button onClick={() => scroll(1)} aria-label={`Scroll ${label} right`}
        className="absolute -right-4 top-[38%] hidden h-10 w-10 items-center justify-center rounded-full border border-ink-700 bg-ink-900/90 text-fg shadow-lift backdrop-blur hover:border-violet lg:flex">
        <ChevronRight className="h-5 w-5" />
      </button>
    </div>
  )
}

export function ReelItem({ children }: { children: ReactNode }) {
  return <div role="listitem" className="w-[9.5rem] shrink-0 snap-start sm:w-44">{children}</div>
}

/** Stacked bar showing how much each signal contributed to a ranking score. */
export function ScoreBreakdown({ breakdown, compact }: { breakdown: Record<string, number>; compact?: boolean }) {
  const entries = Object.entries(breakdown).filter(([, v]) => v > 0.004).sort((a, b) => b[1] - a[1])
  const total = entries.reduce((s, [, v]) => s + v, 0) || 1
  return (
    <div>
      <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-ink-800" aria-hidden>
        {entries.map(([k, v]) => (
          <span key={k} style={{ width: `${(v / total) * 100}%`, background: SIGNAL_COLORS[k] ?? '#71717A' }} />
        ))}
      </div>
      {!compact && (
        <ul className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-fg-muted">
          {entries.slice(0, 4).map(([k, v]) => (
            <li key={k} className="flex items-center gap-1.5">
              <span className="h-1.5 w-1.5 rounded-full" style={{ background: SIGNAL_COLORS[k] ?? '#71717A' }} />
              {SIGNAL_LABELS[k] ?? k} {Math.round((v / total) * 100)}%
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

export function MovieGrid({ movies, render }: { movies: Movie[]; render?: (m: Movie) => ReactNode }) {
  return (
    <div className="grid grid-cols-2 gap-x-4 gap-y-8 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-6">
      {movies.map((m) => <div key={m.id}>{render ? render(m) : <MovieCard m={m} />}</div>)}
    </div>
  )
}

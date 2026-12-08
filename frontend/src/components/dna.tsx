import clsx from 'clsx'
import { DNA_COLORS, DNA_LABELS, DNA_ORDER, seeded } from '../lib/dna'
import type { DnaTrait } from '../lib/types'

/** The DNA spectrum: nine bars, one per trait, in a fixed order so films can be compared at a glance. */
export function DnaStrip({ scores, size = 'sm', className }: {
  scores?: Record<string, number>; size?: 'xs' | 'sm' | 'md'; className?: string
}) {
  if (!scores || !Object.keys(scores).length) return null
  const h = size === 'xs' ? 12 : size === 'sm' ? 18 : 34
  const w = size === 'xs' ? 2 : size === 'sm' ? 3 : 5
  const label = DNA_ORDER.filter((k) => (scores[k] ?? 0) >= 0.6).map((k) => DNA_LABELS[k]).join(', ')
  return (
    <div className={clsx('flex items-end', className)} style={{ height: h, gap: size === 'md' ? 4 : 2 }}
      role="img" aria-label={label ? `Strongest traits: ${label}` : 'No strong DNA traits'}>
      {DNA_ORDER.map((k) => (
        <span key={k} className="rounded-full" title={`${DNA_LABELS[k]} ${Math.round((scores[k] ?? 0) * 100)}%`}
          style={{ width: w, height: Math.max(2, (scores[k] ?? 0) * h), background: DNA_COLORS[k],
            opacity: 0.35 + 0.65 * (scores[k] ?? 0) }} />
      ))}
    </div>
  )
}

/** Labelled DNA chart for the detail page; shows provenance so users can tell evidence from estimates. */
export function DnaChart({ dna }: { dna: DnaTrait[] }) {
  const by = Object.fromEntries(dna.map((d) => [d.key, d]))
  return (
    <ul className="space-y-2.5">
      {DNA_ORDER.filter((k) => by[k]).map((k) => {
        const d = by[k]
        return (
          <li key={k} className="grid grid-cols-[9.5rem_1fr_3rem] items-center gap-3 text-sm">
            <span className="text-fg-muted">{d.label}</span>
            <span className="relative h-2 overflow-hidden rounded-full bg-ink-800">
              <span className="absolute inset-y-0 left-0 rounded-full transition-[width] duration-700"
                style={{ width: `${d.score * 100}%`, background: DNA_COLORS[k],
                  backgroundImage: d.provenance === 'estimated' ? 'repeating-linear-gradient(135deg, transparent 0 4px, rgba(9,10,15,.55) 4px 6px)' : undefined }} />
            </span>
            <span className="text-right tabular-nums text-fg">{d.provenance === 'none' ? '—' : `${Math.round(d.score * 100)}`}</span>
          </li>
        )
      })}
    </ul>
  )
}

/** Procedural cover art for films without a TMDB poster.  Built from the film's own DNA,
 *  so it is a visual summary of data - never a fake poster. */
export function MovieArt({ id, title, year, scores, className, showTitle = true, variant = 'poster' }: {
  id: number; title: string; year?: number | null; scores?: Record<string, number>; className?: string
  showTitle?: boolean; variant?: 'poster' | 'backdrop'
}) {
  const rnd = seeded(id)
  const ranked = DNA_ORDER.map((k) => [k, scores?.[k] ?? 0] as const).sort((a, b) => b[1] - a[1])
  const c1 = DNA_COLORS[ranked[0]?.[1] ? ranked[0][0] : DNA_ORDER[Math.floor(rnd() * 9)]]
  const c2 = DNA_COLORS[ranked[1]?.[1] ? ranked[1][0] : DNA_ORDER[Math.floor(rnd() * 9)]]
  const vb = variant === 'poster' ? '0 0 200 300' : '0 0 640 360'
  const W = variant === 'poster' ? 200 : 640
  const H = variant === 'poster' ? 300 : 360
  const gid = `g${id}${variant}`
  return (
    <div className={clsx('grain overflow-hidden bg-ink-900', /\babsolute\b/.test(className ?? '') ? '' : 'relative', className)} aria-hidden>
      <svg viewBox={vb} preserveAspectRatio="xMidYMid slice" className="absolute inset-0 h-full w-full">
        <defs>
          <radialGradient id={`${gid}a`} cx={0.2 + rnd() * 0.6} cy={0.15 + rnd() * 0.4} r="0.75">
            <stop offset="0" stopColor={c1} stopOpacity="0.85" />
            <stop offset="1" stopColor={c1} stopOpacity="0" />
          </radialGradient>
          <radialGradient id={`${gid}b`} cx={0.1 + rnd() * 0.8} cy={0.55 + rnd() * 0.4} r="0.7">
            <stop offset="0" stopColor={c2} stopOpacity="0.7" />
            <stop offset="1" stopColor={c2} stopOpacity="0" />
          </radialGradient>
          <linearGradient id={`${gid}fade`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0.45" stopColor="#090A0F" stopOpacity="0" />
            <stop offset="1" stopColor="#090A0F" stopOpacity="0.95" />
          </linearGradient>
        </defs>
        <rect width={W} height={H} fill="#0E1018" />
        <rect width={W} height={H} fill={`url(#${gid}a)`} />
        <rect width={W} height={H} fill={`url(#${gid}b)`} />
        {DNA_ORDER.map((k, i) => {
          const s = scores?.[k] ?? 0
          const x = W * (0.12 + i * 0.085)
          return <rect key={k} x={x} y={H * (0.08 + (1 - s) * 0.5)} width={W * 0.012} height={H * s * 0.5}
            rx={W * 0.006} fill={DNA_COLORS[k]} opacity={0.25 + s * 0.45} />
        })}
        <rect width={W} height={H} fill={`url(#${gid}fade)`} />
      </svg>
      {showTitle && (
        <div className="absolute inset-x-0 bottom-0 p-3">
          <p className="line-clamp-3 font-display text-[clamp(0.9rem,1.4vw,1.15rem)] font-semibold leading-tight tracking-tight text-fg">{title}</p>
          {year && <p className="mt-0.5 text-[11px] text-fg-muted">{year}</p>}
        </div>
      )}
    </div>
  )
}

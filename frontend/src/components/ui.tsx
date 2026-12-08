import clsx from 'clsx'
import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { CheckCircle2, AlertTriangle, X, Star } from 'lucide-react'

/* ----------------------------------------------------------------- skeletons */
export function Skeleton({ className }: { className?: string }) {
  return (
    <div className={clsx('relative overflow-hidden rounded-lg bg-ink-800', className)} aria-hidden>
      <div className="absolute inset-0 -translate-x-full animate-shimmer bg-gradient-to-r from-transparent via-white/5 to-transparent" />
    </div>
  )
}
export function CardSkeletonRow({ n = 6 }: { n?: number }) {
  return (
    <div className="flex gap-4 overflow-hidden" aria-label="Loading" role="status">
      {Array.from({ length: n }).map((_, i) => (
        <div key={i} className="w-[9.5rem] shrink-0 sm:w-44">
          <Skeleton className="aspect-[2/3] w-full" />
          <Skeleton className="mt-3 h-3 w-3/4" />
        </div>
      ))}
    </div>
  )
}

/* ----------------------------------------------------------------- empty / error */
export function EmptyState({ icon, title, body, action }: { icon?: ReactNode; title: string; body?: ReactNode; action?: ReactNode }) {
  return (
    <div className="panel flex flex-col items-start gap-3 p-8 sm:p-10">
      {icon && <div className="text-violet-soft">{icon}</div>}
      <h3 className="font-display text-xl font-semibold">{title}</h3>
      {body && <div className="max-w-prose text-fg-muted">{body}</div>}
      {action && <div className="mt-2">{action}</div>}
    </div>
  )
}
export function ErrorNote({ error, retry }: { error: unknown; retry?: () => void }) {
  const msg = error instanceof Error ? error.message : 'Something went wrong.'
  return (
    <div role="alert" className="flex items-start gap-3 rounded-xl border border-bad/30 bg-bad/10 p-4 text-sm">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-bad" />
      <div className="flex-1">{msg}</div>
      {retry && <button className="btn-quiet py-1" onClick={retry}>Try again</button>}
    </div>
  )
}

/* ----------------------------------------------------------------- toasts */
type Toast = { id: number; kind: 'ok' | 'error'; text: string }
const ToastCtx = createContext<(kind: Toast['kind'], text: string) => void>(() => {})
export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, set] = useState<Toast[]>([])
  const push = useCallback((kind: Toast['kind'], text: string) => {
    const id = Date.now() + Math.random()
    set((t) => [...t.slice(-2), { id, kind, text }])
    setTimeout(() => set((t) => t.filter((x) => x.id !== id)), 3800)
  }, [])
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="pointer-events-none fixed inset-x-0 bottom-20 z-[60] flex flex-col items-center gap-2 px-4 lg:bottom-6 lg:items-end lg:pr-8"
        role="status" aria-live="polite">
        {toasts.map((t) => (
          <div key={t.id} className={clsx('pointer-events-auto flex animate-rise items-center gap-2.5 rounded-xl border px-4 py-3 text-sm shadow-lift backdrop-blur',
            t.kind === 'ok' ? 'border-ink-700 bg-ink-800/95' : 'border-bad/40 bg-ink-800/95')}>
            {t.kind === 'ok' ? <CheckCircle2 className="h-4 w-4 text-ok" /> : <AlertTriangle className="h-4 w-4 text-bad" />}
            {t.text}
          </div>
        ))}
      </div>
    </ToastCtx.Provider>
  )
}
export const useToast = () => useContext(ToastCtx)

/* ----------------------------------------------------------------- modal */
export function Modal({ open, onClose, title, children, wide }: {
  open: boolean; onClose: () => void; title: string; children: ReactNode; wide?: boolean
}) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const prev = document.activeElement as HTMLElement | null
    ref.current?.focus()
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    document.addEventListener('keydown', onKey)
    document.body.style.overflow = 'hidden'
    return () => { document.removeEventListener('keydown', onKey); document.body.style.overflow = ''; prev?.focus() }
  }, [open, onClose])
  if (!open) return null
  return createPortal(
    <div className="fixed inset-0 z-50 flex items-end justify-center bg-black/70 p-0 backdrop-blur-sm sm:items-center sm:p-6"
      onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div ref={ref} tabIndex={-1} role="dialog" aria-modal="true" aria-label={title}
        className={clsx('max-h-[90vh] w-full animate-rise overflow-y-auto rounded-t-2xl border border-ink-700 bg-ink-900 p-6 shadow-lift outline-none sm:rounded-2xl',
          wide ? 'sm:max-w-3xl' : 'sm:max-w-lg')}>
        <div className="mb-4 flex items-start justify-between gap-4">
          <h2 className="font-display text-xl font-semibold">{title}</h2>
          <button className="btn-quiet -mr-2 -mt-1 p-2" onClick={onClose} aria-label="Close"><X className="h-4 w-4" /></button>
        </div>
        {children}
      </div>
    </div>,
    document.body,
  )
}

/* ----------------------------------------------------------------- star rating */
export function StarRating({ value, onChange, size = 26, disabled }: {
  value: number | null; onChange?: (v: number | null) => void; size?: number; disabled?: boolean
}) {
  const [hover, setHover] = useState<number | null>(null)
  const shown = hover ?? value ?? 0
  const compact = size < 22
  const set = (v: number) => onChange?.(v === value ? null : v)
  return (
    <div className={clsx('flex items-center', compact ? 'gap-2' : 'gap-3')}>
      <div className="flex shrink-0" role="radiogroup" aria-label="Your rating" onMouseLeave={() => setHover(null)}
        onKeyDown={(e) => {
          if (!onChange || disabled) return
          if (e.key === 'ArrowRight' || e.key === 'ArrowUp') { e.preventDefault(); set(Math.min(5, (value ?? 0) + 0.5)) }
          if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') { e.preventDefault(); set(Math.max(0.5, (value ?? 1) - 0.5)) }
        }}>
        {[1, 2, 3, 4, 5].map((s) => {
          const fill = shown >= s ? 1 : shown >= s - 0.5 ? 0.5 : 0
          return (
            <span key={s} className="relative" style={{ width: size, height: size }}>
              <Star className="absolute inset-0 text-ink-600" style={{ width: size, height: size }} strokeWidth={1.5} />
              <span className="absolute inset-0 overflow-hidden" style={{ width: `${fill * 100}%` }}>
                <Star className="fill-lilac text-lilac" style={{ width: size, height: size }} strokeWidth={1.5} />
              </span>
              {onChange && [s - 0.5, s].map((v, k) => (
                <button key={v} type="button" disabled={disabled} role="radio" aria-checked={value === v}
                  aria-label={`${v} star${v === 1 ? '' : 's'}`} tabIndex={value === v || (!value && v === 0.5) ? 0 : -1}
                  className={clsx('absolute top-0 h-full w-1/2 cursor-pointer', k === 0 ? 'left-0' : 'right-0')}
                  onMouseEnter={() => setHover(v)} onFocus={() => setHover(v)} onBlur={() => setHover(null)}
                  onClick={() => set(v)} />
              ))}
            </span>
          )
        })}
      </div>
      {/* fixed width and a single line: if this label changed height on hover, the stars would jump
          out from under the pointer and the click would miss (found in the onboarding search) */}
      <span className={clsx('whitespace-nowrap tabular-nums text-fg-muted', compact ? 'w-7 text-xs' : 'w-20 text-sm')}>
        {shown ? shown.toFixed(1) : compact ? '' : 'Not rated'}
      </span>
    </div>
  )
}

/* ----------------------------------------------------------------- misc */
export function SectionHeading({ title, sub, action, id }: { title: string; sub?: ReactNode; action?: ReactNode; id?: string }) {
  return (
    <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
      <div>
        <h2 id={id} className="section-title">{title}</h2>
        {sub && <p className="mt-1 max-w-2xl text-sm text-fg-muted">{sub}</p>}
      </div>
      {action}
    </div>
  )
}

export function Segmented<T extends string>({ value, onChange, options, label }: {
  value: T; onChange: (v: T) => void; options: { value: T; label: string }[]; label: string
}) {
  return (
    <div role="tablist" aria-label={label} className="inline-flex flex-wrap rounded-pill border border-ink-700 bg-ink-900 p-1">
      {options.map((o) => (
        <button key={o.value} role="tab" aria-selected={value === o.value} onClick={() => onChange(o.value)}
          className={clsx('rounded-pill px-3.5 py-1.5 text-sm transition', value === o.value ? 'bg-ink-700 text-fg' : 'text-fg-muted hover:text-fg')}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

import clsx from 'clsx'
import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Bookmark, EyeOff, Compass, Plus, RefreshCw, Search, Shuffle, Star, Undo2, X } from 'lucide-react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { DnaStrip } from '../components/dna'
import { MovieCard, Poster, ScoreBreakdown } from '../components/movies'
import { EmptyState, ErrorNote, Segmented, Skeleton, StarRating, useToast } from '../components/ui'
import { RequireAuth } from '../components/RequireAuth'
import { api } from '../lib/api'
import { useAuth } from '../lib/auth'
import { useMovieActions, useMovieState, useOnboarding, useRecommendations } from '../lib/queries'
import type { MovieCard as Movie, Recommendation, RecResponse } from '../lib/types'

const GENRES = ['Action', 'Adventure', 'Animation', 'Children', 'Comedy', 'Crime', 'Documentary', 'Drama', 'Fantasy',
  'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']

const MODE_COPY: Record<RecResponse['mode'], string> = {
  cold_start_popular: "You haven't rated anything yet, so these are the catalogue's best-rated films. Rate a few below and this page becomes yours.",
  cold_start_genres: 'Based on your favourite genres and community ratings. Rate a few films to unlock personal recommendations.',
  warming_up: 'Early recommendations from your first ratings. Collaborative signals strengthen with every rating you add.',
  personalized: 'Built from your ratings, likes and favourite genres, blended across four models and diversified so the list is not ten versions of the same film.',
}

export default function ForYou() {
  return <RequireAuth reason="Sign in to get recommendations built from your own ratings."><ForYouInner /></RequireAuth>
}

function ForYouInner() {
  const { user } = useAuth()
  const [strategy, setStrategy] = useState('hybrid')
  const { data, isLoading, error, refetch, isFetching } = useRecommendations(strategy)
  const needsOnboarding = (user?.stats.ratings ?? 0) < 5 && !user?.preferences.onboarding_complete
  const [teachOpen, setTeachOpen] = useState(false)
  return (
    <div className="space-y-10">
      <header className="flex flex-wrap items-end justify-between gap-6">
        <div className="max-w-2xl">
          <h1 className="font-display text-display-lg font-bold">For You</h1>
          <p className="mt-3 text-fg-muted">{data ? MODE_COPY[data.mode] : 'Finding films for you…'}</p>
        </div>
        <div className="flex items-center gap-2">
          <Segmented label="Recommendation method" value={strategy} onChange={setStrategy} options={[
            { value: 'hybrid', label: 'Blended' }, { value: 'content', label: 'Similar content' },
            { value: 'collaborative', label: 'Similar viewers' }, { value: 'popular', label: 'Popular' }]} />
          {!needsOnboarding && (
            <button className="btn-ghost px-4 py-2" aria-expanded={teachOpen} onClick={() => setTeachOpen((o) => !o)}>
              <Star className="h-4 w-4" /> Rate more films
            </button>
          )}
          <button className="btn-quiet p-2.5" aria-label="Refresh recommendations" onClick={() => refetch()}>
            <RefreshCw className={clsx('h-4 w-4', isFetching && 'animate-spin')} />
          </button>
        </div>
      </header>

      {(needsOnboarding || teachOpen) && <Onboarding onClose={needsOnboarding ? undefined : () => setTeachOpen(false)} />}

      {error && <ErrorNote error={error} retry={refetch} />}
      {isLoading ? <ListSkeleton /> : data && (
        data.items.length ? (
          <>
            {data.notes?.map((n) => <p key={n} className="text-sm text-fg-muted">{n}</p>)}
            <p className="text-xs text-fg-faint">Signal weights for you right now: {Object.entries(data.weights).map(([k, v]) => `${label(k)} ${Math.round(v * 100)}%`).join(', ')}. Model {data.model_version}.</p>
            <ol className="grid gap-4 lg:grid-cols-2">
              {data.items.map((r, k) => <RecRow key={r.id} r={r} rank={k + 1} />)}
            </ol>
          </>
        ) : <EmptyState icon={<Compass className="h-6 w-6" />} title="You've seen everything we'd suggest here"
            body="Try a different method above, or clear some 'Not interested' choices from your profile." />
      )}
    </div>
  )
}

const label = (k: string) => ({ content: 'content', item_cf: 'similar viewers', als: 'taste pattern', popularity: 'community rating', preference: 'your genres' }[k] ?? k)

function RecRow({ r, rank }: { r: Recommendation; rank: number }) {
  const { toggle, watchlist } = useMovieActions(r.id)
  const toast = useToast()
  const [hidden, setHidden] = useState(false)
  if (hidden) return null
  return (
    <li className="panel flex gap-4 p-4">
      <span className="w-6 shrink-0 pt-1 text-right font-display text-lg font-semibold tabular-nums text-fg-faint">{rank}</span>
      <Link to={`/movie/${r.id}`} className="shrink-0"><Poster m={r} compact className="aspect-[2/3] w-24 rounded-lg sm:w-28" /></Link>
      <div className="min-w-0 flex-1 space-y-3">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <Link to={`/movie/${r.id}`} className="block truncate font-display text-lg font-semibold hover:text-lilac">{r.title}</Link>
            <p className="meta">{[r.year, r.genres.slice(0, 3).join(', ')].filter(Boolean).join(', ')}</p>
          </div>
          <DnaStrip scores={r.dna_scores} className="shrink-0" />
        </div>
        {r.discovery && <span className="inline-block rounded-md bg-sky/10 px-2 py-0.5 text-xs text-sky">Outside your usual genres</span>}
        <ul className="space-y-1 text-sm text-fg/85">{r.reasons.slice(0, 2).map((x) => <li key={x.text}>{x.text}</li>)}</ul>
        <ScoreBreakdown breakdown={r.breakdown} />
        <div className="flex flex-wrap gap-2 pt-1">
          <button className="btn-ghost px-3 py-1.5 text-xs" onClick={() => watchlist.mutate(true, { onSuccess: () => { toast('ok', `${r.title} added to your watchlist`); setHidden(true) } })}>
            <Bookmark className="h-3.5 w-3.5" /> Save for later</button>
          <button className="btn-quiet py-1.5 text-xs" onClick={() => toggle.mutate({ kind: 'not_interested', on: true }, { onSuccess: () => { toast('ok', "Got it. We won't suggest it again."); setHidden(true) } })}>
            <EyeOff className="h-3.5 w-3.5" /> Not interested</button>
        </div>
      </div>
    </li>
  )
}

function useDebounced<T>(value: T, ms = 300) {
  const [v, setV] = useState(value)
  useEffect(() => { const t = setTimeout(() => setV(value), ms); return () => clearTimeout(t) }, [value, ms])
  return v
}

function Onboarding({ onClose }: { onClose?: () => void }) {
  const { user, setUser } = useAuth()
  const qc = useQueryClient()
  const [genres, setGenres] = useState<string[]>(user?.preferences.favorite_genres ?? [])
  const [text, setText] = useState('')
  const q = useDebounced(text.trim())
  const [round, setRound] = useState(0)
  const [seed, setSeed] = useState(0)
  const [pageSize, setPageSize] = useState(18)
  // films marked "haven't seen": kept in this browser so they don't come back after a reload.
  // They aren't sent to the server as a dislike, so they still count for recommendations.
  const unseenKey = `cv-unseen-${user?.id ?? 'anon'}`
  const [unseen, setUnseen] = useState<number[]>(() => {
    try { return JSON.parse(localStorage.getItem(unseenKey) ?? '[]') } catch { return [] }
  })
  useEffect(() => {
    try { localStorage.setItem(unseenKey, JSON.stringify(unseen.slice(-400))) } catch { /* storage unavailable */ }
  }, [unseen, unseenKey])
  const { data, isLoading, isFetching } = useOnboarding(genres, round, seed, unseen)
  // films rated in this session: they leave the suggestions and appear under "Just rated"
  const [done, setDone] = useState<{ id: number; title: string; rating: number }[]>([])
  const [leaving, setLeaving] = useState<Set<number>>(new Set())
  const [lastSkipped, setLastSkipped] = useState<Movie | null>(null)
  const hidden = new Set([...done.map((d) => d.id), ...unseen])
  const remaining = (data?.items ?? []).filter((m) => !hidden.has(m.id))
  const visible = remaining.slice(0, pageSize)
  const used = done.length + unseen.length
  const [requestedAt, setRequestedAt] = useState(-1)
  useEffect(() => {
    // running low on suggestions: ask for a fresh batch (the server skips rated and unseen films)
    if (data && !isFetching && remaining.length < pageSize + 6 && data.items.length >= 48 && requestedAt !== used) {
      setRequestedAt(used)
      setRound((r) => r + 1)
    }
  }, [data, isFetching, remaining.length, pageSize, used, requestedAt])
  const fadeOut = (id: number, then: () => void) => {
    setLeaving((prev) => new Set(prev).add(id))
    window.setTimeout(() => {
      then()
      setLeaving((prev) => { const n = new Set(prev); n.delete(id); return n })
    }, 700)
  }
  const recordRating = (m: Movie, v: number | null, fromSuggestions: boolean) => {
    if (v === null) {
      setDone((prev) => prev.filter((d) => d.id !== m.id))
      return
    }
    const add = () => setDone((prev) => [{ id: m.id, title: m.title, rating: v }, ...prev.filter((d) => d.id !== m.id)])
    if (!fromSuggestions) return add()
    fadeOut(m.id, add)
  }
  const markUnseen = (m: Movie) => {
    setLastSkipped(m)
    setLeaving((prev) => new Set(prev).add(m.id))
    window.setTimeout(() => {
      setUnseen((prev) => [...prev.filter((x) => x !== m.id), m.id])
      setLeaving((prev) => { const n = new Set(prev); n.delete(m.id); return n })
    }, 250)
  }
  const undoUnseen = () => {
    if (!lastSkipped) return
    setUnseen((prev) => prev.filter((x) => x !== lastSkipped.id))
    setLastSkipped(null)
  }
  const shuffle = () => {
    setSeed(Math.floor(Math.random() * 1_000_000) + 1)
    setRound(0)
    setRequestedAt(-1)
    setPageSize(18)
    setLastSkipped(null)
  }
  const found = useQuery({
    queryKey: ['title-search', q],
    enabled: q.length >= 2,
    queryFn: () => api<{ items: Movie[]; total: number }>(`/movies?q=${encodeURIComponent(q)}&sort=relevance&page_size=12`),
    placeholderData: (prev) => prev,
  })
  const toast = useToast()
  const saveGenres = async (next: string[]) => {
    setGenres(next)
    const me = await api<typeof user>('/users/me/preferences', { method: 'PUT', json: { favorite_genres: next, discovery_level: user?.preferences.discovery_level ?? 0.5 } })
    if (me) setUser(me)
    qc.invalidateQueries({ queryKey: ['recs'] })
  }
  const rated = user?.stats.ratings ?? 0
  const searching = q.length >= 2
  return (
    <section aria-labelledby="teach-h" className="rounded-3xl border border-violet/30 bg-gradient-to-br from-violet/10 via-ink-900 to-ink-900 p-6 sm:p-8">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h2 id="teach-h" className="font-display text-2xl font-semibold">Teach CINEVERSE your taste</h2>
          <p className="mt-2 max-w-2xl text-fg-muted">Search for films you've seen, or rate the suggestions below. Pick a few genres too. Five ratings unlock your first personal recommendations.</p>
        </div>
        {onClose && <button className="btn-quiet p-2" aria-label="Close" onClick={onClose}><X className="h-4 w-4" /></button>}
      </div>

      <div className="mt-5 flex flex-wrap gap-2" aria-label="Favourite genres">
        {GENRES.map((g) => (
          <button key={g} aria-pressed={genres.includes(g)} className={clsx('chip', genres.includes(g) && 'chip-on')}
            onClick={() => saveGenres(genres.includes(g) ? genres.filter((x) => x !== g) : [...genres, g]).catch((e) => toast('error', e.message))}>{g}</button>
        ))}
      </div>

      <div className="mt-6 flex flex-wrap items-center gap-4">
        <div className="relative w-full max-w-md">
          <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-fg-faint" />
          <label htmlFor="teach-search" className="sr-only">Search for a film you've seen</label>
          <input id="teach-search" type="search" value={text} onChange={(e) => setText(e.target.value)} autoComplete="off"
            placeholder="Search a film you've seen, e.g. Friday" className="field py-2.5 pl-10" />
        </div>
        <div className="flex items-center gap-3 text-sm text-fg-muted" aria-live="polite">
          <span className="flex gap-1" aria-hidden>
            {Array.from({ length: 5 }).map((_, i) => <span key={i} className={clsx('h-1.5 w-5 rounded-full', i < rated ? 'bg-lilac' : 'bg-ink-700')} />)}
          </span>
          {rated >= 5 ? `${rated} ratings: personal recommendations are on` : `${rated} of 5 rated`}
        </div>
      </div>

      <div className="mt-6 flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-fg-muted">
          {searching ? (found.isFetching && !found.data ? 'Searching…' : `Results for “${q}”`)
            : 'Well-known films from across the catalogue. Skip any you haven\'t seen.'}
        </p>
        {!searching && (
          <div className="flex items-center gap-2">
            {lastSkipped && (
              <button className="btn-quiet text-sm" onClick={undoUnseen}>
                <Undo2 className="h-4 w-4" aria-hidden /> Bring back {lastSkipped.title}
              </button>
            )}
            <button className="btn-ghost text-sm" onClick={shuffle} disabled={isFetching}>
              <Shuffle className={clsx('h-4 w-4', isFetching && 'animate-spin')} aria-hidden /> Shuffle
            </button>
          </div>
        )}
      </div>
      <div className="mt-3 grid grid-cols-2 gap-x-4 gap-y-6 sm:grid-cols-4 lg:grid-cols-6">
        {searching ? (
          found.data?.items.length
            ? found.data.items.map((m) => <QuickRate key={m.id} m={m} onRated={(v) => recordRating(m, v, false)} />)
            : !found.isFetching && <p className="col-span-full text-sm text-fg-muted">No films match “{q}”. Check the spelling or try part of the title. Films with fewer than 20 MovieLens ratings aren't in the catalogue.</p>
        ) : isLoading ? Array.from({ length: 12 }).map((_, i) => <Skeleton key={i} className="aspect-[2/3]" />)
          : visible.map((m) => <QuickRate key={m.id} m={m} leaving={leaving.has(m.id)}
              onRated={(v) => recordRating(m, v, true)} onUnseen={() => markUnseen(m)} />)}
      </div>
      {!searching && !isLoading && remaining.length > visible.length && (
        <div className="mt-6 flex justify-center">
          <button className="btn-ghost" onClick={() => setPageSize((n) => n + 12)}>
            <Plus className="h-4 w-4" aria-hidden /> Show 12 more
          </button>
        </div>
      )}
      {!searching && !isLoading && visible.length === 0 && (
        <p className="mt-3 text-sm text-fg-muted">You've been through every suggestion for these genres. Shuffle, try other genres or search for a title.</p>
      )}
      {done.length > 0 && (
        <div className="mt-8 border-t border-ink-700/60 pt-5">
          <p className="text-sm text-fg-muted">Just rated <span className="text-fg-faint">(tap one to change your rating)</span></p>
          <ul className="mt-3 flex flex-wrap gap-2">
            {done.slice(0, 10).map((d) => (
              <li key={d.id}>
                <Link to={`/movie/${d.id}`} className="chip">
                  {d.title} <span className="tabular-nums text-lilac">{d.rating}★</span>
                </Link>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  )
}

function QuickRate({ m, onRated, onUnseen, leaving }: { m: Movie; onRated?: (v: number | null) => void; onUnseen?: () => void; leaving?: boolean }) {
  const state = useMovieState(m.id)
  const [v, setV] = useState<number | null | undefined>(undefined)
  const { rate } = useMovieActions(m.id)
  const { user, setUser } = useAuth()
  const toast = useToast()
  const value = v === undefined ? state.data?.rating ?? null : v
  return (
    <div className={clsx('animate-rise transition-all duration-500', leaving && 'pointer-events-none scale-95 opacity-0')}
      aria-hidden={leaving || undefined}>
    <MovieCard m={m} footer={
      <div className="mt-2">
        <StarRating size={18} value={value} disabled={rate.isPending} onChange={(x) => {
          setV(x)
          rate.mutate(x, {
            onSuccess: async () => { onRated?.(x); if (user) setUser(await api('/users/me')) },
            onError: (e) => { setV(undefined); toast('error', e.message) },
          })
        }} />
        {onUnseen && value == null && (
          <button className="mt-1.5 text-xs text-fg-faint underline-offset-2 hover:text-fg-muted hover:underline"
            onClick={onUnseen}>Haven't seen it</button>
        )}
      </div>} />
    </div>
  )
}

function ListSkeleton() {
  return <div className="grid gap-4 lg:grid-cols-2" role="status" aria-label="Loading recommendations">
    {Array.from({ length: 6 }).map((_, i) => <div key={i} className="panel flex gap-4 p-4"><Skeleton className="h-40 w-28" /><div className="flex-1 space-y-2"><Skeleton className="h-5 w-1/2" /><Skeleton className="h-3 w-1/3" /><Skeleton className="h-3 w-full" /></div></div>)}
  </div>
}

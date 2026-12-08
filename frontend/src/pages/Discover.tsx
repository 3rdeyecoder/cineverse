import clsx from 'clsx'
import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { Bookmark, BookmarkCheck, Clock, Search as SearchIcon, Sparkles, Info } from 'lucide-react'
import { DnaStrip, MovieArt } from '../components/dna'
import { MovieCard, Poster, Reel, ReelItem, ScoreBreakdown } from '../components/movies'
import { CardSkeletonRow, EmptyState, ErrorNote, SectionHeading, Skeleton, useToast } from '../components/ui'
import { useAuth } from '../lib/auth'
import { useCollections, useDiscoverOptions, useFeatured, useMovieActions, useMovieState, useSearch } from '../lib/queries'
import type { Collection, MovieDetail, SearchResponse } from '../lib/types'

export default function Discover() {
  return (
    <div className="space-y-16 sm:space-y-20">
      <Hero />
      <SearchSection />
      <CollectionsShowcase />
    </div>
  )
}

/* ------------------------------------------------------------------------------ hero */
function Hero() {
  const { data, isLoading, error, refetch } = useFeatured()
  const [i, setI] = useState(0)
  if (isLoading) return <Skeleton className="h-[min(72vh,620px)] w-full rounded-3xl" />
  if (error) return <ErrorNote error={error} retry={refetch} />
  if (!data?.length) return null
  const m = data[i % data.length]
  return (
    <section aria-label="Featured film" className="relative -mx-4 overflow-hidden sm:mx-0 sm:rounded-3xl">
      <div className="relative min-h-[min(74vh,640px)]">
        {m.backdrop_url
          ? <img src={m.backdrop_url} alt="" className="absolute inset-0 h-full w-full object-cover" />
          : <MovieArt id={m.id} title={m.title} scores={dnaToScores(m)} variant="backdrop" showTitle={false} className="absolute inset-0" />}
        <div className="absolute inset-0 bg-gradient-to-r from-ink-950 via-ink-950/75 to-transparent" />
        <div className="absolute inset-0 bg-gradient-to-t from-ink-950 via-transparent to-transparent" />
        <div className="relative flex min-h-[min(74vh,640px)] max-w-3xl flex-col justify-end gap-5 px-5 pb-10 pt-24 sm:px-10 sm:pb-12">
          <p className="text-sm text-lilac">Featured today</p>
          <h1 className="font-display text-display-xl font-bold text-fg">{m.title}</h1>
          <p className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-fg-muted">
            {m.year && <span>{m.year}</span>}
            {m.runtime && <span className="flex items-center gap-1"><Clock className="h-3.5 w-3.5" />{m.runtime} min</span>}
            <span>{m.genres.join(', ')}</span>
            {m.bayes_rating && <span className="text-fg">{m.bayes_rating.toFixed(2)} <span className="text-fg-muted">/ 5 from {m.rating_count.toLocaleString()} ratings</span></span>}
          </p>
          <p className="max-w-xl text-[15px] leading-relaxed text-fg/85">
            {m.overview ?? (m.genome_tags.length ? `Viewers associate it most with ${m.genome_tags.slice(0, 5).join(', ')}.` : '')}
          </p>
          <DnaStrip scores={dnaToScores(m)} size="md" />
          <div className="flex flex-wrap items-center gap-3 pt-1">
            <Link to={`/movie/${m.id}`} className="btn-primary px-6">Explore this film</Link>
            <HeroWatchlist movie={m} />
          </div>
          {data.length > 1 && (
            <div className="flex gap-2 pt-2" role="tablist" aria-label="Featured films">
              {data.map((f, k) => (
                <button key={f.id} role="tab" aria-selected={k === i} aria-label={f.title} onClick={() => setI(k)}
                  className={clsx('h-1.5 rounded-full transition-all', k === i ? 'w-8 bg-lilac' : 'w-3 bg-ink-600 hover:bg-ink-600/80')} />
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  )
}

function dnaToScores(m: MovieDetail) {
  return Object.fromEntries(m.dna.map((d) => [d.key, d.provenance === 'none' ? 0 : d.score]))
}

function HeroWatchlist({ movie }: { movie: MovieDetail }) {
  const { user } = useAuth()
  const nav = useNavigate()
  const state = useMovieState(movie.id)
  const { watchlist } = useMovieActions(movie.id)
  const toast = useToast()
  const on = state.data?.in_watchlist
  return (
    <button className="btn-ghost" disabled={watchlist.isPending}
      onClick={() => {
        if (!user) return nav('/login', { state: { from: `/movie/${movie.id}` } })
        watchlist.mutate(!on, { onSuccess: () => toast('ok', on ? 'Removed from your watchlist' : 'Added to your watchlist') })
      }}>
      {on ? <BookmarkCheck className="h-4 w-4 text-lilac" /> : <Bookmark className="h-4 w-4" />}
      {on ? 'In your watchlist' : 'Add to watchlist'}
    </button>
  )
}

/* ------------------------------------------------------------------------------ search */
function SearchSection() {
  const [params, setParams] = useSearchParams()
  const [text, setText] = useState(params.get('q') ?? '')
  const [refine, setRefine] = useState<string[]>(params.get('r')?.split(',').filter(Boolean) ?? [])
  const opts = useDiscoverOptions()
  const search = useSearch()
  const q = params.get('q') ?? ''

  useEffect(() => {
    if (q) search.mutate({ query: q, refinements: refine })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [q, refine.join(',')])

  const submit = (value: string) => {
    const v = value.trim()
    if (v.length < 2) return
    setText(v)
    setParams((p) => { p.set('q', v); p.delete('r'); return p }, { replace: false })
    setRefine([])
  }
  const toggleRefine = (k: string) => {
    const next = refine.includes(k) ? refine.filter((x) => x !== k) : [...refine, k]
    setRefine(next)
    setParams((p) => { if (next.length) p.set('r', next.join(',')); else p.delete('r'); return p }, { replace: true })
  }

  return (
    <section aria-labelledby="search-title" className="scroll-mt-24" id="search">
      <div className="grid gap-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:gap-14">
        <div>
          <h2 id="search-title" className="font-display text-display-lg font-bold">Describe what you want to watch.</h2>
          <p className="mt-3 max-w-md text-fg-muted">Mention a film you love, a feeling, a theme or an era. CINEVERSE shows what it understood and why each result fits.</p>
        </div>
        <form onSubmit={(e) => { e.preventDefault(); submit(text) }} className="relative" role="search">
          <label htmlFor="nl-search" className="sr-only">Describe the movie you want</label>
          <textarea id="nl-search" value={text} onChange={(e) => setText(e.target.value)} rows={3} maxLength={500}
            onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit(text) } }}
            placeholder="Something like Interstellar, but more emotionally intense…"
            className="field min-h-[7.5rem] resize-none rounded-2xl pb-14 pr-4 text-lg leading-snug" />
          <div className="absolute bottom-3 right-3 flex items-center gap-2">
            <span className="hidden text-xs text-fg-faint sm:inline">Enter to search</span>
            <button type="submit" className="btn-primary" disabled={text.trim().length < 2 || search.isPending}>
              <SearchIcon className="h-4 w-4" /> {search.isPending ? 'Searching…' : 'Search'}
            </button>
          </div>
          <div className="mt-4 flex flex-wrap gap-2">
            {opts.data?.examples.map((ex) => (
              <button type="button" key={ex} className="chip text-left" onClick={() => submit(ex)}>{ex}</button>
            ))}
          </div>
        </form>
      </div>

      {q && (
        <div className="mt-10">
          {search.error && <ErrorNote error={search.error} retry={() => search.mutate({ query: q, refinements: refine })} />}
          {search.data && <Interpretation data={search.data} />}
          <div className="mt-5 flex flex-wrap items-center gap-2" aria-label="Refine results">
            <span className="mr-1 text-sm text-fg-muted">Refine:</span>
            {opts.data?.refinements.map((r) => (
              <button key={r.key} aria-pressed={refine.includes(r.key)} onClick={() => toggleRefine(r.key)}
                className={clsx('chip', refine.includes(r.key) && 'chip-on')}>{r.label}</button>
            ))}
          </div>
          <div className="mt-6">
            {search.isPending && !search.data ? <ResultSkeleton /> : search.data && <Results data={search.data} pending={search.isPending} />}
          </div>
        </div>
      )}
    </section>
  )
}

function Interpretation({ data }: { data: SearchResponse }) {
  const it = data.interpretation
  const parts: { label: string; tone?: 'neg' }[] = [
    ...it.references.map((r) => ({ label: `Like ${r}` })),
    ...(it.themes ?? []).map((t) => ({ label: t.direction === 'more' ? t.label : `Not ${t.label}`, tone: t.direction === 'less' ? 'neg' as const : undefined })),
    ...it.genres.map((g) => ({ label: g })),
    ...it.excluded_genres.map((g) => ({ label: `Not ${g}`, tone: 'neg' as const })),
    ...it.traits.map((t) => ({ label: `${t.direction === 'more' ? 'More' : 'Less'} ${t.label.toLowerCase()}`, tone: t.direction === 'less' ? 'neg' as const : undefined })),
    ...(it.year_min || it.year_max ? [{ label: it.year_min && it.year_max ? `${it.year_min}–${it.year_max}` : it.year_min ? `From ${it.year_min}` : `Before ${(it.year_max ?? 0) + 1}` }] : []),
    ...(it.hidden_gem ? [{ label: 'Hidden gems' }] : []),
    ...(it.runtime_max ? [{ label: `Under ${it.runtime_max} min` }] : []),
    ...it.refinements.map((r) => ({ label: r })),
  ]
  return (
    <div className="panel p-4 sm:p-5">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <Sparkles className="h-4 w-4 text-violet-soft" />
        <span className="text-fg-muted">Understood:</span>
        {parts.length ? parts.map((p) => (
          <span key={p.label} className={clsx('rounded-md px-2 py-0.5', p.tone === 'neg' ? 'bg-bad/10 text-bad' : 'bg-violet/15 text-lilac')}>{p.label}</span>
        )) : <span className="text-fg-muted">no specific genres or traits; matching on meaning and keywords</span>}
      </div>
      {it.unmatched_terms.length > 0 && (
        <p className="mt-2 text-xs text-fg-faint">Matched by meaning only: {it.unmatched_terms.join(', ')}</p>
      )}
      {(it.year_min || it.year_max) && <p className="mt-1 text-xs text-fg-faint">Relative dates count back from {it.relative_year_basis}, the latest year in the catalogue.</p>}
      {data.notices.map((n) => <p key={n} className="mt-2 flex items-start gap-2 text-xs text-warn"><Info className="mt-0.5 h-3.5 w-3.5" />{n}</p>)}
      <p className="mt-2 text-xs text-fg-faint">{data.candidates_considered.toLocaleString()} films considered{data.personalized ? ', ranked with your ratings in mind' : ''}.</p>
    </div>
  )
}

function Results({ data, pending }: { data: SearchResponse; pending: boolean }) {
  if (!data.items.length) {
    return <EmptyState title="No films matched that description" body="Try loosening a constraint such as the era, or describe the feeling instead of a specific detail." />
  }
  return (
    <ol className={clsx('grid gap-3 transition-opacity md:grid-cols-2', pending && 'opacity-60')} aria-busy={pending}>
      {data.items.map((m, k) => (
        <li key={m.id} className="animate-rise" style={{ animationDelay: `${Math.min(k, 8) * 30}ms` }}>
          <Link to={`/movie/${m.id}`} className="panel group flex gap-4 p-3 transition hover:border-violet/50 sm:p-4">
            <span className="w-7 shrink-0 pt-1 text-right font-display text-lg font-semibold tabular-nums text-fg-faint">{k + 1}</span>
            <Poster m={m} compact className="aspect-[2/3] w-20 shrink-0 rounded-lg sm:w-24" />
            <div className="min-w-0 flex-1">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <h3 className="truncate font-display text-lg font-semibold group-hover:text-lilac">{m.title}</h3>
                  <p className="meta">{[m.year, m.genres.slice(0, 3).join(', ')].filter(Boolean).join(', ')}</p>
                </div>
                <DnaStrip scores={m.dna_scores} size="sm" className="shrink-0" />
              </div>
              <ul className="mt-2 space-y-1 text-sm text-fg/80">
                {m.reasons.slice(0, 3).map((r) => <li key={r} className="line-clamp-2">{r}</li>)}
              </ul>
              <div className="mt-3"><ScoreBreakdown breakdown={m.breakdown} compact /></div>
            </div>
          </Link>
        </li>
      ))}
    </ol>
  )
}

function ResultSkeleton() {
  return <div className="grid gap-3 md:grid-cols-2" role="status" aria-label="Searching">
    {Array.from({ length: 6 }).map((_, i) => <div key={i} className="panel flex gap-4 p-4"><Skeleton className="h-32 w-24" /><div className="flex-1 space-y-2"><Skeleton className="h-5 w-2/3" /><Skeleton className="h-3 w-1/3" /><Skeleton className="h-3 w-full" /><Skeleton className="h-3 w-5/6" /></div></div>)}
  </div>
}

/* ------------------------------------------------------------------------------ collections */
function CollectionsShowcase() {
  const { data, isLoading, error, refetch } = useCollections(12)
  const bySlug = useMemo(() => Object.fromEntries((data ?? []).map((c) => [c.slug, c])), [data])
  if (isLoading) return <div className="space-y-10"><CardSkeletonRow /><CardSkeletonRow /></div>
  if (error) return <ErrorNote error={error} retry={refetch} />
  if (!data) return null
  const spotlight = bySlug['hidden-gems']
  const ranked = bySlug['community-acclaimed']
  const reels = data.filter((c) => c.slug !== 'hidden-gems' && c.slug !== 'community-acclaimed')
  return (
    <div className="space-y-16">
      {spotlight && <Spotlight c={spotlight} />}
      {reels.slice(0, 4).map((c) => <CollectionReel key={c.slug} c={c} />)}
      {ranked && <RankedList c={ranked} />}
      {reels.slice(4).map((c) => <CollectionReel key={c.slug} c={c} />)}
    </div>
  )
}

function CollectionHeading({ c }: { c: Collection }) {
  return <SectionHeading title={c.title} sub={c.tagline}
    action={<Link to={`/collections/${c.slug}`} className="btn-quiet">See all {c.count}</Link>} />
}

function Spotlight({ c }: { c: Collection }) {
  const [lead, ...rest] = c.items
  if (!lead) return null
  return (
    <section>
      <CollectionHeading c={c} />
      <div className="grid gap-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <Link to={`/movie/${lead.id}`} className="group relative block overflow-hidden rounded-3xl border border-ink-700/60">
          <Poster m={lead} className="aspect-[4/5] w-full transition duration-500 group-hover:scale-[1.02] sm:aspect-[16/11] lg:aspect-[4/5]" />
          <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-ink-950 to-transparent p-6 pt-24">
            <p className="font-display text-display-md font-bold">{lead.title}</p>
            <p className="meta mt-1">{lead.year}, {lead.genres.join(', ')}. {lead.rating_count.toLocaleString()} ratings, {lead.bayes_rating?.toFixed(2)} weighted average.</p>
          </div>
        </Link>
        <div className="grid grid-cols-2 gap-x-4 gap-y-6 sm:grid-cols-4 lg:grid-cols-3 xl:grid-cols-4">
          {rest.slice(0, 8).map((m) => <MovieCard key={m.id} m={m} />)}
        </div>
      </div>
      <p className="mt-4 text-xs text-fg-faint">How this list is made: {c.rule}</p>
    </section>
  )
}

function CollectionReel({ c }: { c: Collection }) {
  if (!c.items.length) return null
  return (
    <section>
      <CollectionHeading c={c} />
      <Reel label={c.title}>{c.items.map((m) => <ReelItem key={m.id}><MovieCard m={m} /></ReelItem>)}</Reel>
    </section>
  )
}

function RankedList({ c }: { c: Collection }) {
  return (
    <section>
      <CollectionHeading c={c} />
      <ol className="grid gap-x-10 gap-y-1 md:grid-cols-2">
        {c.items.slice(0, 10).map((m, k) => (
          <li key={m.id}>
            <Link to={`/movie/${m.id}`} className="group flex items-center gap-4 rounded-xl px-2 py-3 hover:bg-ink-900">
              <span className="w-10 text-right font-display text-3xl font-bold tabular-nums text-ink-600 group-hover:text-violet-soft">{k + 1}</span>
              <Poster m={m} compact className="aspect-[2/3] w-11 shrink-0 rounded-md" />
              <span className="min-w-0 flex-1">
                <span className="block truncate font-medium">{m.title}</span>
                <span className="meta">{m.year}, {m.genres.slice(0, 2).join(', ')}</span>
              </span>
              <span className="text-right text-sm tabular-nums">{m.bayes_rating?.toFixed(2)}<span className="block text-[11px] text-fg-faint">{m.rating_count.toLocaleString()} ratings</span></span>
            </Link>
          </li>
        ))}
      </ol>
      <p className="mt-4 text-xs text-fg-faint">How this list is made: {c.rule}</p>
    </section>
  )
}

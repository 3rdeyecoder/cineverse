import clsx from 'clsx'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { Bookmark, BookmarkCheck, Clock, Eye, Heart, Dna, ThumbsDown, ThumbsUp, Network } from 'lucide-react'
import { DnaChart, DnaStrip, MovieArt } from '../components/dna'
import { MovieCard, Poster } from '../components/movies'
import { EmptyState, ErrorNote, Skeleton, StarRating, useToast } from '../components/ui'
import { useAuth } from '../lib/auth'
import { useMovie, useMovieActions, useMovieState, useSimilar, useWhy } from '../lib/queries'
import type { MovieDetail as Movie } from '../lib/types'

export default function MovieDetail() {
  const id = Number(useParams().id)
  const { data: m, isLoading, error, refetch } = useMovie(id)
  if (isLoading) return <DetailSkeleton />
  if (error) {
    return (error as { status?: number }).status === 404
      ? <EmptyState title="We couldn't find that film" body="It may have been removed from the catalogue." action={<Link to="/" className="btn-primary">Back to Discover</Link>} />
      : <ErrorNote error={error} retry={refetch} />
  }
  if (!m) return null
  const scores = Object.fromEntries(m.dna.map((d) => [d.key, d.provenance === 'none' ? 0 : d.score]))
  return (
    <article className="space-y-14">
      <header className="relative -mx-4 -mt-6 overflow-hidden sm:-mx-6 lg:-mx-10 lg:-mt-8">
        <div className="absolute inset-0">
          {m.backdrop_url ? <img src={m.backdrop_url} alt="" className="h-full w-full object-cover opacity-50" />
            : <MovieArt id={m.id} title={m.title} scores={scores} variant="backdrop" showTitle={false} className="h-full w-full opacity-70" />}
          <div className="absolute inset-0 bg-gradient-to-t from-ink-950 via-ink-950/80 to-ink-950/30" />
        </div>
        <div className="relative mx-auto grid max-w-[1400px] gap-8 px-4 pb-10 pt-16 sm:px-6 md:grid-cols-[14rem_1fr] lg:px-10 lg:pt-24">
          <Poster m={{ ...m, dna_scores: scores }} className="mx-auto aspect-[2/3] w-48 rounded-2xl border border-ink-700 shadow-lift md:mx-0 md:w-full" />
          <div className="flex flex-col justify-end gap-4">
            {m.content_only && (
              <p className="w-fit rounded-pill border border-sky/40 bg-sky/10 px-3 py-1 text-xs text-sky"
                title="This film was released after the MovieLens data was collected. It is matched on its content (plot, cast, keywords, genres) until people rate it.">
                New since MovieLens: recommended on content
              </p>
            )}
            <h1 className="font-display text-display-lg font-bold">{m.title}</h1>
            <p className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-fg-muted">
              {m.year && <span>{m.year}</span>}
              {m.runtime && <span className="flex items-center gap-1"><Clock className="h-3.5 w-3.5" /> {m.runtime} min</span>}
              {m.certification && <span className="rounded border border-ink-600 px-1.5 text-xs">{m.certification}</span>}
              <span>{m.genres.join(', ')}</span>
            </p>
            <Ratings m={m} />
            <DnaStrip scores={scores} size="md" />
            <Actions m={m} />
          </div>
        </div>
      </header>

      <div className="grid gap-12 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]">
        <div className="space-y-12">
          <section aria-labelledby="about">
            <h2 id="about" className="section-title mb-4">About the film</h2>
            {m.overview ? <p className="max-w-prose text-[16px] leading-relaxed text-fg/90">{m.overview}</p>
              : m.metadata_source === 'tmdb'
                ? <p className="max-w-prose text-fg-muted">TMDB has no English synopsis for this film yet.</p>
                : <p className="max-w-prose text-fg-muted">No synopsis yet. This film could not be matched on TMDB, or TMDB metadata has not been fetched for this catalogue.</p>}
            <dl className="mt-6 grid max-w-prose grid-cols-[7rem_1fr] gap-x-4 gap-y-2 text-sm">
              {m.director && <><dt className="text-fg-muted">Director</dt><dd>{m.director}</dd></>}
              {m.cast.length > 0 && <><dt className="text-fg-muted">Cast</dt><dd>{m.cast.slice(0, 6).join(', ')}</dd></>}
              {m.cluster && <><dt className="text-fg-muted">DNA group</dt><dd><Link className="link" to={`/dna?cluster=${m.cluster.id}`}>{m.cluster.label}</Link></dd></>}
              <dt className="text-fg-muted">Sources</dt>
              <dd className="text-fg-muted">MovieLens{m.metadata_source === 'tmdb' ? ' and TMDB' : ''}
                {m.imdb_id && <> · <a className="link" href={`https://www.imdb.com/title/tt${m.imdb_id}/`} target="_blank" rel="noreferrer">IMDb</a></>}
                {m.tmdb_id && <> · <a className="link" href={`https://www.themoviedb.org/movie/${m.tmdb_id}`} target="_blank" rel="noreferrer">TMDB</a></>}
              </dd>
            </dl>
          </section>
          <Why id={m.id} />
          <Similar id={m.id} />
        </div>

        <aside className="space-y-10">
          <section aria-labelledby="dna-h" className="panel p-6">
            <div className="mb-5 flex items-center justify-between">
              <h2 id="dna-h" className="font-display text-xl font-semibold">Movie DNA</h2>
              <Link to={`/dna?center=${m.id}`} className="btn-quiet py-1 text-xs"><Network className="h-3.5 w-3.5" /> Explore connections</Link>
            </div>
            {m.in_catalog_model ? <DnaChart dna={m.dna} /> : <p className="text-sm text-fg-muted">This film has too few ratings to be modelled.</p>}
            <p className="mt-5 text-xs leading-relaxed text-fg-faint">Solid bars come from the MovieLens tag genome or viewer tags. Striped bars are estimates from a classifier trained on films with tag evidence. Scores describe character, not quality.</p>
          </section>
          {(m.genome_tags.length > 0 || m.community_tags.length > 0) && (
            <section aria-labelledby="tags-h">
              <h2 id="tags-h" className="mb-3 font-display text-xl font-semibold">Keywords and themes</h2>
              {m.genome_tags.length > 0 && <>
                <p className="mb-2 text-xs text-fg-faint">Most relevant tag-genome themes</p>
                <div className="flex flex-wrap gap-1.5">{m.genome_tags.slice(0, 15).map((t) => <span key={t} className="chip">{t}</span>)}</div>
              </>}
              {m.community_tags.length > 0 && <>
                <p className="mb-2 mt-5 text-xs text-fg-faint">Tags MovieLens viewers applied most</p>
                <div className="flex flex-wrap gap-1.5">{m.community_tags.slice(0, 12).map(([t, c]) => <span key={t} className="chip">{t} <span className="text-fg-faint">{c}</span></span>)}</div>
              </>}
              {m.keywords.length > 0 && <>
                <p className="mb-2 mt-5 text-xs text-fg-faint">TMDB keywords</p>
                <div className="flex flex-wrap gap-1.5">{m.keywords.slice(0, 12).map((t) => <span key={t} className="chip">{t}</span>)}</div>
              </>}
            </section>
          )}
        </aside>
      </div>
    </article>
  )
}

function Ratings({ m }: { m: Movie }) {
  const { user } = useAuth()
  const state = useMovieState(m.id)
  return (
    <div className="flex flex-wrap gap-x-8 gap-y-3 text-sm">
      {m.rating_mean != null && !m.content_only && (
        <div><p className="font-display text-2xl font-semibold tabular-nums">{m.rating_mean.toFixed(2)}</p>
          <p className="meta">MovieLens audience, {m.rating_count.toLocaleString()} ratings</p></div>
      )}
      {m.bayes_rating != null && m.quality_source !== 'none' && (
        <div><p className="font-display text-2xl font-semibold tabular-nums">{m.bayes_rating.toFixed(2)}</p>
          <p className="meta">{m.quality_source === 'tmdb' ? 'Estimated from TMDB votes' : 'Bayesian weighted'}</p></div>
      )}
      {m.tmdb_vote_average != null && (
        <div><p className="font-display text-2xl font-semibold tabular-nums">{m.tmdb_vote_average.toFixed(1)}<span className="text-sm text-fg-muted">/10</span></p>
          <p className="meta">TMDB users, {m.tmdb_vote_count?.toLocaleString()} votes</p></div>
      )}
      {user && state.data?.rating != null && (
        <div><p className="font-display text-2xl font-semibold tabular-nums text-lilac">{state.data.rating.toFixed(1)}</p><p className="meta">Your rating</p></div>
      )}
    </div>
  )
}

function Actions({ m }: { m: Movie }) {
  const { user } = useAuth()
  const nav = useNavigate()
  const toast = useToast()
  const state = useMovieState(m.id)
  const { rate, toggle, watchlist } = useMovieActions(m.id)
  if (!user) {
    return (
      <div className="flex flex-wrap items-center gap-3">
        <button className="btn-primary" onClick={() => nav('/login', { state: { from: `/movie/${m.id}` } })}>Sign in to rate and save</button>
        <span className="text-sm text-fg-muted">Your ratings power your recommendations.</span>
      </div>
    )
  }
  const s = state.data
  const err = (e: Error) => toast('error', e.message)
  const tog = (kind: string, on: boolean, msg: string) => toggle.mutate({ kind, on }, { onSuccess: () => toast('ok', msg), onError: err })
  return (
    <div className="space-y-4">
      <StarRating value={s?.rating ?? null} disabled={rate.isPending}
        onChange={(v) => rate.mutate(v, { onSuccess: () => toast('ok', v ? `Rated ${v} stars` : 'Rating removed'), onError: err })} />
      <div className="flex flex-wrap gap-2">
        <Toggle on={!!s?.liked} icon={ThumbsUp} label="Like" onLabel="Liked" onClick={() => tog('like', !s?.liked, s?.liked ? 'Like removed' : 'Liked')} />
        <Toggle on={!!s?.disliked} icon={ThumbsDown} label="Dislike" onLabel="Disliked" onClick={() => tog('dislike', !s?.disliked, s?.disliked ? 'Dislike removed' : 'Marked as disliked')} />
        <Toggle on={!!s?.in_watchlist} icon={s?.in_watchlist ? BookmarkCheck : Bookmark} label="Add to watchlist" onLabel="In watchlist"
          onClick={() => watchlist.mutate(!s?.in_watchlist, { onSuccess: () => toast('ok', s?.in_watchlist ? 'Removed from your watchlist' : 'Added to your watchlist'), onError: err })} />
        <Toggle on={!!s?.watched} icon={Eye} label="Mark as watched" onLabel="Watched" onClick={() => tog('watched', !s?.watched, s?.watched ? 'Unmarked as watched' : 'Marked as watched')} />
        <Toggle on={!!s?.favorite} icon={Heart} label="Favourite" onLabel="Favourite" onClick={() => tog('favorite', !s?.favorite, s?.favorite ? 'Removed from favourites' : 'Added to favourites')} />
        <a href="#similar" className="btn-ghost px-4 py-2"><Dna className="h-4 w-4" /> Find similar</a>
      </div>
    </div>
  )
}

function Toggle({ on, icon: Icon, label, onLabel, onClick }: { on: boolean; icon: typeof Eye; label: string; onLabel: string; onClick: () => void }) {
  return (
    <button aria-pressed={on} onClick={onClick}
      className={clsx('btn px-4 py-2', on ? 'border border-violet/60 bg-violet/15 text-lilac' : 'border border-ink-700 text-fg hover:border-ink-600 hover:bg-ink-800')}>
      <Icon className={clsx('h-4 w-4', on && 'fill-current')} /> {on ? onLabel : label}
    </button>
  )
}

function Why({ id }: { id: number }) {
  const { data, isLoading } = useWhy(id)
  return (
    <section aria-labelledby="why-h">
      <h2 id="why-h" className="section-title mb-4">Why You Might Like This Movie</h2>
      {isLoading ? <Skeleton className="h-32 w-full" /> : (
        <ul className="space-y-3">
          {data?.reasons.map((r, k) => (
            <li key={k} className="panel p-4">
              {r.type === 'your_ratings' && r.anchor_movie_id ? (
                <p className="text-sm">You rated <Link className="link" to={`/movie/${r.anchor_movie_id}`}>{r.anchor_title}</Link> {r.anchor_rating}★.
                  <span className="text-fg-muted"> Similarity {Math.round((r.similarity ?? 0) * 100)}%.</span></p>
              ) : null}
              <ul className={clsx('space-y-1 text-sm', r.type === 'your_ratings' ? 'mt-1.5 text-fg-muted' : 'text-fg/85')}>
                {r.details.map((d) => <li key={d}>{d}</li>)}
              </ul>
            </li>
          ))}
          {!data?.personalized && <li className="text-sm text-fg-muted"><Link to="/login" className="link">Sign in</Link> to see how this film relates to the ones you've rated.</li>}
        </ul>
      )}
    </section>
  )
}

function Similar({ id }: { id: number }) {
  const { data, isLoading, error } = useSimilar(id)
  return (
    <section aria-labelledby="similar-h" id="similar" className="scroll-mt-24">
      <h2 id="similar-h" className="section-title mb-1">Similar films</h2>
      <p className="mb-5 text-sm text-fg-muted">{data?.note}</p>
      {isLoading && <Skeleton className="h-64 w-full" />}
      {error && <p className="text-sm text-fg-muted">Similar films are unavailable for this title.</p>}
      <div className="grid grid-cols-2 gap-x-4 gap-y-8 sm:grid-cols-3">
        {data?.items.slice(0, 9).map((s) => (
          <MovieCard key={s.id} m={s} footer={
            <div className="mt-2 text-xs text-fg-muted">
              <span className="text-lilac">{Math.round(s.similarity * 100)}% similar.</span> {s.reasons[0]}
            </div>} />
        ))}
      </div>
    </section>
  )
}

function DetailSkeleton() {
  return <div className="space-y-6" role="status" aria-label="Loading film">
    <div className="flex gap-8"><Skeleton className="aspect-[2/3] w-56" /><div className="flex-1 space-y-4 pt-20"><Skeleton className="h-12 w-2/3" /><Skeleton className="h-4 w-1/3" /><Skeleton className="h-10 w-1/2" /></div></div>
    <Skeleton className="h-40 w-full" />
  </div>
}

import { Link, useParams, useSearchParams } from 'react-router-dom'
import { Poster, MovieGrid } from '../components/movies'
import { ErrorNote, Skeleton } from '../components/ui'
import { useCollection, useCollections } from '../lib/queries'

export function CollectionsIndex() {
  const { data, isLoading, error, refetch } = useCollections(4)
  return (
    <div className="space-y-10">
      <header className="max-w-2xl">
        <h1 className="font-display text-display-lg font-bold">Collections</h1>
        <p className="mt-3 text-fg-muted">Each collection is a rule applied to community ratings and Movie DNA, never a hand-picked list. The rule is printed on every one.</p>
      </header>
      {error && <ErrorNote error={error} retry={refetch} />}
      <div className="grid gap-5 md:grid-cols-2">
        {isLoading && Array.from({ length: 6 }).map((_, i) => <Skeleton key={i} className="h-60" />)}
        {data?.map((c) => (
          <Link key={c.slug} to={`/collections/${c.slug}`} className="panel group flex flex-col gap-5 overflow-hidden p-5 transition hover:border-violet/50 sm:flex-row">
            <div className="flex shrink-0 -space-x-10">
              {c.items.slice(0, 4).map((m) => (
                <Poster key={m.id} m={m} compact className="aspect-[2/3] w-20 rounded-lg border-2 border-ink-900 shadow-lift transition group-hover:translate-x-0"
                  /* stacked fan */ />
              )).map((el, k) => <div key={k} style={{ transform: `rotate(${(k - 1.5) * 3}deg)`, zIndex: 4 - k }}>{el}</div>)}
            </div>
            <div className="min-w-0">
              <h2 className="font-display text-xl font-semibold group-hover:text-lilac">{c.title}</h2>
              <p className="mt-1 text-sm text-fg-muted">{c.tagline}</p>
              <p className="mt-3 line-clamp-3 text-xs text-fg-faint">{c.rule}</p>
              <p className="mt-3 text-xs text-fg-muted">{c.count} films</p>
            </div>
          </Link>
        ))}
      </div>
    </div>
  )
}

export function CollectionPage() {
  const { slug = '' } = useParams()
  const [params, setParams] = useSearchParams()
  const page = Number(params.get('page') ?? 1)
  const { data, isLoading, error, refetch } = useCollection(slug, page)
  if (error) return <ErrorNote error={error} retry={refetch} />
  const pages = data ? Math.ceil(data.total / data.page_size) : 1
  return (
    <div className="space-y-8">
      <Link to="/collections" className="btn-quiet -ml-3">All collections</Link>
      {isLoading || !data ? <Skeleton className="h-96" /> : (<>
        <header className="max-w-3xl">
          <h1 className="font-display text-display-lg font-bold">{data.title}</h1>
          <p className="mt-3 text-lg text-fg-muted">{data.tagline}</p>
          <p className="mt-4 rounded-xl border border-ink-700 bg-ink-900 p-4 text-sm text-fg-muted"><span className="text-fg">How this list is made.</span> {data.rule}</p>
        </header>
        <MovieGrid movies={data.items} />
        {pages > 1 && (
          <nav className="flex items-center justify-center gap-3" aria-label="Pages">
            <button className="btn-ghost" disabled={page <= 1} onClick={() => setParams({ page: String(page - 1) })}>Previous</button>
            <span className="text-sm text-fg-muted">Page {page} of {pages}</span>
            <button className="btn-ghost" disabled={page >= pages} onClick={() => setParams({ page: String(page + 1) })}>Next</button>
          </nav>
        )}
      </>)}
    </div>
  )
}

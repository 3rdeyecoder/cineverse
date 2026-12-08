import clsx from 'clsx'
import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Crosshair, X } from 'lucide-react'
import { CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from 'recharts'
import { api } from '../lib/api'
import { useClusters, useDimensions, useDnaMap, useGenres, useGraph } from '../lib/queries'
import type { GraphEdge, GraphNode, MovieCard } from '../lib/types'
import { MovieCard as Card } from '../components/movies'
import { ErrorNote, Segmented, Skeleton } from '../components/ui'
import { DNA_COLORS, DNA_LABELS } from '../lib/dna'
import { useQuery } from '@tanstack/react-query'

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const ForceGraph = lazy(() => import('react-force-graph-2d')) as any
export const CLUSTER_COLORS = ['#8B5CF6', '#38BDF8', '#D6B8FF', '#5EEAD4', '#F0ABFC', '#818CF8', '#7DD3FC', '#A78BFA',
  '#FBBF24', '#F87171', '#4ADE80', '#C084FC', '#22D3EE', '#FDA4AF', '#93C5FD', '#FCD34D']

export default function MovieDna() {
  const [params, setParams] = useSearchParams()
  const tab = (params.get('tab') ?? (params.get('cluster') ? 'clusters' : 'graph')) as 'graph' | 'clusters' | 'dimensions'
  return (
    <div className="space-y-8">
      <header className="max-w-3xl">
        <h1 className="font-display text-display-lg font-bold">Movie DNA</h1>
        <p className="mt-3 text-fg-muted">Every film is described by nine traits learned from MovieLens tags, plus its genres, themes and who watched it. Explore how films connect, which families they form, and how each trait is measured.</p>
      </header>
      <Segmented label="Movie DNA views" value={tab} onChange={(v) => setParams((p) => { p.set('tab', v); return p })}
        options={[{ value: 'graph', label: 'Connections' }, { value: 'clusters', label: 'Families' }, { value: 'dimensions', label: 'How traits are measured' }]} />
      {tab === 'graph' && <GraphView />}
      {tab === 'clusters' && <Clusters />}
      {tab === 'dimensions' && <Dimensions />}
    </div>
  )
}

/* ---------------------------------------------------------------- relationship graph */
function GraphView() {
  const [params, setParams] = useSearchParams()
  const center = params.get('center') ? Number(params.get('center')) : undefined
  const [genre, setGenre] = useState('')
  const [decade, setDecade] = useState<number | undefined>()
  const [threshold, setThreshold] = useState(0.35)
  const [limit, setLimit] = useState(120)
  const { data, isFetching, error, refetch } = useGraph({ center, genre: genre || undefined, decade, threshold, limit })
  const genres = useGenres()
  const [selected, setSelected] = useState<GraphNode | null>(null)
  const [edge, setEdge] = useState<{ a: GraphNode; b: GraphNode } | null>(null)
  const box = useRef<HTMLDivElement>(null)
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const fg = useRef<any>(null)
  const [size, setSize] = useState({ w: 800, h: 560 })
  useEffect(() => {
    if (!box.current) return
    const ro = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: Math.max(420, Math.min(680, window.innerHeight * 0.68)) }))
    ro.observe(box.current)
    return () => ro.disconnect()
  }, [])
  const graph = useMemo(() => data ? { nodes: data.nodes.map((n) => ({ ...n })), links: data.edges.map((e) => ({ ...e })) } : { nodes: [], links: [] }, [data])
  const neighbours = useMemo(() => {
    if (!selected || !data) return new Set<number>()
    const s = new Set<number>([selected.id])
    data.edges.forEach((e) => { if (e.source === selected.id) s.add(e.target as number); if (e.target === selected.id) s.add(e.source as number) })
    return s
  }, [selected, data])
  const maxCount = Math.max(1, ...(data?.nodes.map((n) => n.rating_count) ?? [1]))

  return (
    <div className="space-y-4">
      <div className="panel flex flex-wrap items-end gap-4 p-4">
        <CenterPicker center={center} onPick={(id) => setParams((p) => { if (id) p.set('center', String(id)); else p.delete('center'); return p })} />
        <label className="text-sm"><span className="mb-1 block text-xs text-fg-muted">Genre</span>
          <select className="field py-2" value={genre} onChange={(e) => setGenre(e.target.value)}>
            <option value="">All genres</option>
            {genres.data?.map((g) => <option key={g.name} value={g.name}>{g.name}</option>)}
          </select></label>
        <label className="text-sm"><span className="mb-1 block text-xs text-fg-muted">Decade</span>
          <select className="field py-2" value={decade ?? ''} onChange={(e) => setDecade(e.target.value ? Number(e.target.value) : undefined)}>
            <option value="">Any decade</option>
            {Array.from({ length: 11 }, (_, i) => 1920 + i * 10).map((d) => <option key={d} value={d}>{d}s</option>)}
          </select></label>
        <label className="min-w-[12rem] flex-1 text-sm"><span className="mb-1 flex justify-between text-xs text-fg-muted"><span>Similarity threshold</span><span className="tabular-nums text-fg">{threshold.toFixed(2)}</span></span>
          <input type="range" min={0.1} max={0.8} step={0.01} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} className="w-full accent-violet" /></label>
        <label className="text-sm"><span className="mb-1 block text-xs text-fg-muted">Films</span>
          <select className="field py-2" value={limit} onChange={(e) => setLimit(Number(e.target.value))}>
            {[60, 120, 200, 300].map((n) => <option key={n} value={n}>{n}</option>)}
          </select></label>
      </div>
      {error && <ErrorNote error={error} retry={refetch} />}
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_20rem]">
        <div ref={box} className="relative overflow-hidden rounded-2xl border border-ink-700/70 bg-[radial-gradient(ellipse_at_center,#151824,#090A0F)]" style={{ height: size.h }}>
          {isFetching && <div className="absolute right-3 top-3 z-10 rounded-pill bg-ink-800 px-3 py-1 text-xs text-fg-muted">Updating…</div>}
          {data && data.nodes.length === 0 && <p className="absolute inset-0 flex items-center justify-center p-6 text-center text-fg-muted">No films match these filters. Lower the threshold or clear a filter.</p>}
          <Suspense fallback={<Skeleton className="h-full w-full" />}>
            <ForceGraph
              ref={fg} onEngineStop={() => fg.current?.zoomToFit(500, 50)}
              graphData={graph} width={size.w} height={size.h} backgroundColor="rgba(0,0,0,0)"
              nodeId="id" cooldownTicks={120} d3VelocityDecay={0.3}
              nodeLabel={(n: GraphNode) => `${n.title}${n.year ? ` (${n.year})` : ''}`}
              linkColor={(l: GraphEdge) => {
                const s = typeof l.source === 'object' ? l.source.id : l.source
                const t = typeof l.target === 'object' ? l.target.id : l.target
                const hot = selected && (s === selected.id || t === selected.id)
                return hot ? 'rgba(214,184,255,0.8)' : `rgba(139,92,246,${0.08 + l.similarity * 0.35})`
              }}
              linkWidth={(l: GraphEdge) => 0.4 + l.similarity * 2.2}
              linkHoverPrecision={6}
              onLinkClick={(l: GraphEdge) => setEdge({ a: l.source as GraphNode, b: l.target as GraphNode })}
              onNodeClick={(n: GraphNode) => { setSelected(n); setEdge(null) }}
              onBackgroundClick={() => { setSelected(null); setEdge(null) }}
              nodeCanvasObject={(n: GraphNode, ctx: CanvasRenderingContext2D, scale: number) => {
                const r = 2.5 + 7 * Math.sqrt(n.rating_count / maxCount)
                const dim = selected && !neighbours.has(n.id)
                ctx.globalAlpha = dim ? 0.18 : 1
                ctx.beginPath(); ctx.arc(n.x!, n.y!, r, 0, 2 * Math.PI)
                ctx.fillStyle = CLUSTER_COLORS[(n.cluster + 16) % 16]; ctx.fill()
                if (n.id === center || n.id === selected?.id) { ctx.lineWidth = 2 / scale; ctx.strokeStyle = '#F8FAFC'; ctx.stroke() }
                if (scale > 1.6 || n.id === center || (selected && neighbours.has(n.id))) {
                  ctx.font = `${11 / scale}px "Inter Variable", sans-serif`
                  ctx.fillStyle = '#F8FAFC'; ctx.textAlign = 'center'
                  ctx.fillText(n.title.length > 28 ? n.title.slice(0, 26) + '…' : n.title, n.x!, n.y! + r + 11 / scale)
                }
                ctx.globalAlpha = 1
              }}
              nodePointerAreaPaint={(n: GraphNode, color: string, ctx: CanvasRenderingContext2D) => {
                ctx.fillStyle = color; ctx.beginPath(); ctx.arc(n.x!, n.y!, 9, 0, 2 * Math.PI); ctx.fill()
              }}
            />
          </Suspense>
          <p className="pointer-events-none absolute bottom-3 left-3 text-[11px] text-fg-faint">Scroll to zoom, drag to pan. Click a film or a connection.</p>
        </div>
        <aside className="panel p-5 text-sm" aria-live="polite">
          {edge ? <EdgeExplain a={edge.a} b={edge.b} onClose={() => setEdge(null)} />
            : selected ? (
              <div className="space-y-4">
                <div className="flex items-start justify-between gap-2">
                  <div><p className="font-display text-lg font-semibold">{selected.title}</p><p className="meta">{selected.year}, {selected.genres.join(', ')}</p></div>
                  <button className="btn-quiet p-1.5" aria-label="Clear selection" onClick={() => setSelected(null)}><X className="h-4 w-4" /></button>
                </div>
                <p className="text-fg-muted">Family: <span className="text-fg">{data?.clusters[String(selected.cluster)] ?? '—'}</span></p>
                {selected.top_traits.length > 0 && <p className="text-fg-muted">Strongest traits: <span className="text-fg">{selected.top_traits.join(', ')}</span></p>}
                <p className="text-fg-muted">{neighbours.size - 1} connection{neighbours.size === 2 ? '' : 's'} above the threshold. Click one to see why it exists.</p>
                <div className="flex flex-wrap gap-2">
                  <button className="btn-ghost px-3 py-1.5" onClick={() => setParams((p) => { p.set('center', String(selected.id)); return p })}><Crosshair className="h-4 w-4" /> Center here</button>
                  <Link className="btn-primary px-3 py-1.5" to={`/movie/${selected.id}`}>Open film</Link>
                </div>
              </div>
            ) : (
              <div className="space-y-3 text-fg-muted">
                <p className="font-display text-lg font-semibold text-fg">{center ? 'Neighbourhood view' : 'Most-rated films'}</p>
                <p>{center ? 'Films within two steps of the centre film.' : 'The most-rated films matching your filters, linked when their similarity passes the threshold.'} Node size reflects number of ratings; colour shows the discovered family.</p>
                {data && <p>{data.nodes.length} films, {data.edges.length} connections.</p>}
                {data && <p className="text-xs">For reference, a typical film's closest match scores {data.similarity_scale.p50.toFixed(2)}; the top 10% score above {data.similarity_scale.p90.toFixed(2)}.</p>}
              </div>
            )}
        </aside>
      </div>
    </div>
  )
}

function CenterPicker({ center, onPick }: { center?: number; onPick: (id?: number) => void }) {
  const [q, setQ] = useState('')
  const { data } = useQuery({
    queryKey: ['title-search', q], enabled: q.trim().length >= 2,
    queryFn: () => api<{ items: MovieCard[] }>(`/movies?q=${encodeURIComponent(q)}&page_size=6&sort=relevance`),
  })
  const { data: current } = useQuery({ queryKey: ['movie', center], enabled: !!center, queryFn: () => api<MovieCard>(`/movies/${center}`) })
  return (
    <div className="relative min-w-[14rem] flex-[2] text-sm">
      <span className="mb-1 block text-xs text-fg-muted">Centre on a film</span>
      {center && current ? (
        <div className="field flex items-center justify-between py-2"><span className="truncate">{current.title}</span>
          <button aria-label="Clear centre film" className="text-fg-muted hover:text-fg" onClick={() => onPick(undefined)}><X className="h-4 w-4" /></button></div>
      ) : (
        <input className="field py-2" placeholder="Search a title…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search a title to centre on" />
      )}
      {!center && q.length >= 2 && data && (
        <ul className="absolute z-20 mt-1 w-full overflow-hidden rounded-xl border border-ink-700 bg-ink-850 shadow-lift">
          {data.items.map((m) => <li key={m.id}><button className="block w-full px-3 py-2 text-left hover:bg-ink-700" onClick={() => { onPick(m.id); setQ('') }}>{m.title} <span className="text-fg-muted">{m.year}</span></button></li>)}
          {!data.items.length && <li className="px-3 py-2 text-fg-muted">No matching titles</li>}
        </ul>
      )}
    </div>
  )
}

function EdgeExplain({ a, b, onClose }: { a: GraphNode; b: GraphNode; onClose: () => void }) {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const { data, isLoading } = useQuery({ queryKey: ['compare', a.id, b.id], queryFn: () => api<any>(`/movies/${a.id}/compare/${b.id}`) })
  return (
    <div className="space-y-4">
      <div className="flex items-start justify-between gap-2">
        <p className="font-display text-lg font-semibold leading-snug">{a.title} <span className="text-fg-muted">and</span> {b.title}</p>
        <button className="btn-quiet p-1.5" aria-label="Close connection" onClick={onClose}><X className="h-4 w-4" /></button>
      </div>
      {isLoading ? <Skeleton className="h-32" /> : data && (<>
        <p className="font-display text-3xl font-bold tabular-nums text-lilac">{Math.round(data.similarity * 100)}%<span className="ml-2 text-sm font-normal text-fg-muted">overall similarity</span></p>
        <ul className="space-y-1.5 text-fg/85">{data.reasons.map((r: string) => <li key={r}>{r}</li>)}</ul>
        <table className="w-full text-xs">
          <caption className="mb-1 text-left text-fg-faint">Similarity by feature (weight in brackets)</caption>
          <tbody>
            {Object.entries(data.components as Record<string, { similarity: number | null; weight: number; available: boolean }>).map(([k, v]) => (
              <tr key={k} className="border-t border-ink-700/60"><td className="py-1.5 capitalize text-fg-muted">{k} ({v.weight})</td>
                <td className="py-1.5 text-right tabular-nums">{v.available && v.similarity != null ? v.similarity.toFixed(2) : 'not available'}</td></tr>
            ))}
          </tbody>
        </table>
      </>)}
    </div>
  )
}

/* ---------------------------------------------------------------- clusters */
function Clusters() {
  const [params, setParams] = useSearchParams()
  const { data, isLoading, error, refetch } = useClusters()
  const map = useDnaMap()
  const active = params.get('cluster') ? Number(params.get('cluster')) : null
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const members = useQuery({ queryKey: ['cluster', active], enabled: active !== null, queryFn: () => api<any>(`/dna/clusters/${active}?page_size=18`) })
  if (isLoading) return <Skeleton className="h-96" />
  if (error) return <ErrorNote error={error} retry={refetch} />
  const km = data.metrics.comparison.kmeans
  const ward = data.metrics.comparison.hierarchical_ward
  const kmSame = data.metrics.comparison.kmeans_on_same_sample
  return (
    <div className="space-y-10">
      <div className="grid gap-6 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]">
        <div className="panel p-4">
          <p className="mb-2 text-sm text-fg-muted">The catalogue projected onto its first two principal components ({(map.data?.explained_variance ?? []).map((v: number) => `${(v * 100).toFixed(1)}%`).join(' and ')} of variance). Each dot is a film; colours are K-means families.</p>
          <div className="h-[380px]" role="img" aria-label="Scatter plot of films coloured by family">
            {map.data && (
              <ResponsiveContainer>
                <ScatterChart margin={{ top: 10, right: 10, bottom: 10, left: -10 }}>
                  <CartesianGrid stroke="#272A36" strokeDasharray="2 4" />
                  <XAxis type="number" dataKey="x" stroke="#71717A" tick={{ fontSize: 11 }} name="PC1" />
                  <YAxis type="number" dataKey="y" stroke="#71717A" tick={{ fontSize: 11 }} name="PC2" />
                  <ZAxis range={[10, 10]} />
                  <Tooltip cursor={false} content={({ payload }) => payload?.[0] ? <div className="rounded-lg border border-ink-700 bg-ink-850 px-3 py-2 text-xs">{payload[0].payload.title}</div> : null} />
                  {/* eslint-disable-next-line @typescript-eslint/no-explicit-any */}
                  {data.clusters.map((c: any) => (
                    <Scatter key={c.id} data={map.data.points.filter((p: { cluster: number }) => p.cluster === c.id)} fill={CLUSTER_COLORS[c.id % 16]}
                      fillOpacity={active === null || active === c.id ? 0.8 : 0.08} isAnimationActive={false}
                      onClick={() => setParams((p) => { p.set('cluster', String(c.id)); p.set('tab', 'clusters'); return p })} />
                  ))}
                </ScatterChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
        <div className="panel space-y-4 p-5 text-sm">
          <h2 className="font-display text-xl font-semibold">How well do the families separate?</h2>
          <table className="w-full">
            <thead className="text-xs text-fg-muted"><tr><th className="py-1 text-left font-normal">Method</th><th className="text-right font-normal">Silhouette ↑</th><th className="text-right font-normal">Davies–Bouldin ↓</th></tr></thead>
            <tbody className="tabular-nums">
              <tr className="border-t border-ink-700/60"><td className="py-2">K-means, k={km.k} (all)</td><td className="text-right">{km.silhouette.toFixed(3)}</td><td className="text-right">{km.davies_bouldin.toFixed(3)}</td></tr>
              {kmSame && <tr className="border-t border-ink-700/60"><td className="py-2">K-means (same {ward?.evaluated_on?.toLocaleString()}-film sample)</td><td className="text-right">{kmSame.silhouette.toFixed(3)}</td><td className="text-right">{kmSame.davies_bouldin.toFixed(3)}</td></tr>}
              {ward && <tr className="border-t border-ink-700/60"><td className="py-2">Hierarchical Ward ({ward.evaluated_on?.toLocaleString()}-film sample)</td><td className="text-right">{ward.silhouette.toFixed(3)}</td><td className="text-right">{ward.davies_bouldin.toFixed(3)}</td></tr>}
            </tbody>
          </table>
          <p className="text-fg-muted">k was chosen by the best silhouette score between {data.metrics.sweep[0].k} and {data.metrics.sweep.at(-1).k}. Scores well below 0.5 mean the families overlap: films blend into each other more than they form separate islands. Treat the families as neighbourhoods, not official genres.</p>
          <p className="text-xs text-fg-faint">{data.caution}</p>
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {/* eslint-disable-next-line @typescript-eslint/no-explicit-any */}
        {data.clusters.map((c: any) => (
          <button key={c.id} onClick={() => setParams((p) => { p.set('cluster', String(c.id)); p.set('tab', 'clusters'); return p })}
            aria-pressed={active === c.id}
            className={clsx('panel p-4 text-left transition hover:border-ink-600', active === c.id && 'border-violet/60 shadow-glow')}>
            <div className="flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full" style={{ background: CLUSTER_COLORS[c.id % 16] }} />
              <span className="font-medium">{c.label}</span><span className="ml-auto text-xs text-fg-muted">{c.size.toLocaleString()} films</span></div>
            <p className="mt-2 line-clamp-2 text-xs text-fg-muted">{c.distinctive_tags.length ? `Distinctive themes: ${c.distinctive_tags.join(', ')}` : `Genres: ${c.top_genres.join(', ') || 'mixed'}`}</p>
            <p className="mt-2 truncate text-xs text-fg-faint">e.g. {c.exemplars.map((e: MovieCard) => e.title).slice(0, 3).join(', ')}</p>
          </button>
        ))}
      </div>

      {active !== null && (
        <section className="space-y-4">
          {members.isLoading ? <Skeleton className="h-64" /> : members.data && (<>
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div><h2 className="section-title">{members.data.label}</h2>
                <p className="mt-1 max-w-2xl text-sm text-fg-muted">{members.data.total.toLocaleString()} films. Label generated from over-represented traits and genres. Average Bayesian rating {members.data.mean_bayes_rating.toFixed(2)}.</p></div>
              <button className="btn-quiet" onClick={() => setParams((p) => { p.delete('cluster'); return p })}>Close family</button>
            </div>
            <div className="grid grid-cols-2 gap-x-4 gap-y-8 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-6">
              {members.data.items.map((m: MovieCard) => <Card key={m.id} m={m} />)}
            </div>
          </>)}
        </section>
      )}
    </div>
  )
}

/* ---------------------------------------------------------------- dimensions */
function Dimensions() {
  const { data, isLoading, error } = useDimensions()
  if (isLoading) return <Skeleton className="h-96" />
  if (error) return <ErrorNote error={error} />
  return (
    <div className="space-y-6">
      <div className="max-w-3xl space-y-2 text-fg-muted">
        <p><span className="text-fg">Observed evidence:</span> {data.source}. {data.movies_with_genome ? `${data.movies_with_genome.toLocaleString()} of ${data.movies_total.toLocaleString()} modelled films have it.` : ''}</p>
        <p><span className="text-fg">Estimates:</span> for films without that evidence, one logistic-regression classifier per trait predicts it from genres, collaborative-filtering factors and year (labels: {data.classifier_labels ?? 'films with tag evidence'}). Accuracy is measured with 5-fold cross-validated ROC-AUC, where 0.5 is chance and 1.0 is perfect.</p>
      </div>
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {/* eslint-disable-next-line @typescript-eslint/no-explicit-any */}
        {data.dimensions.map((d: any) => (
          <div key={d.key} className="panel p-5">
            <div className="flex items-center gap-2.5"><span className="h-5 w-1.5 rounded-full" style={{ background: DNA_COLORS[d.key] }} />
              <h3 className="font-display text-lg font-semibold">{DNA_LABELS[d.key] ?? d.label}</h3></div>
            <p className="mt-2 text-sm text-fg-muted">{d.description}</p>
            <p className="mt-3 text-xs text-fg-faint">Evidence tags: {d.evidence_terms.slice(0, 10).join(', ')}</p>
            {d.classifier?.cv_roc_auc != null ? (
              <p className="mt-3 text-sm">Classifier ROC-AUC <span className="font-semibold tabular-nums text-lilac">{d.classifier.cv_roc_auc.toFixed(3)}</span>
                <span className="text-fg-muted"> on {(d.classifier.positives + d.classifier.negatives).toLocaleString()} labelled films</span></p>
            ) : <p className="mt-3 text-sm text-warn">Not estimated: too few labelled examples.</p>}
          </div>
        ))}
      </div>
    </div>
  )
}

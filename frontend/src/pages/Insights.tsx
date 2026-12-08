/* eslint-disable @typescript-eslint/no-explicit-any */
import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, PolarAngleAxis, PolarGrid, PolarRadiusAxis, Radar, RadarChart,
  ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis, ReferenceLine } from 'recharts'
import { Lock } from 'lucide-react'
import { RequireAuth } from '../components/RequireAuth'
import { ErrorNote, Skeleton } from '../components/ui'
import { useInsights } from '../lib/queries'

const AXIS = { stroke: '#71717A', tick: { fontSize: 11, fill: '#A1A1AA' } }
const TIP = { contentStyle: { background: '#151824', border: '1px solid #272A36', borderRadius: 10, fontSize: 12 }, cursor: { fill: 'rgba(139,92,246,.08)' } }

export default function Insights() {
  return <RequireAuth reason="Insights are built from your own ratings, so you need an account."><InsightsInner /></RequireAuth>
}

function InsightsInner() {
  const { data: d, isLoading, error, refetch } = useInsights()
  if (isLoading) return <div className="grid gap-4 md:grid-cols-2">{Array.from({ length: 6 }).map((_, i) => <Skeleton key={i} className="h-72" />)}</div>
  if (error) return <ErrorNote error={error} retry={refetch} />
  return (
    <div className="space-y-10">
      <header className="flex flex-wrap items-end justify-between gap-6">
        <div className="max-w-2xl">
          <h1 className="font-display text-display-lg font-bold">Your taste, measured</h1>
          <p className="mt-3 text-fg-muted">Patterns in your {d.n_ratings} rating{d.n_ratings === 1 ? '' : 's'}. Each chart appears once there is enough data to say something honest.</p>
        </div>
        {d.summary.available && (
          <dl className="flex gap-8">
            <Stat label="Average rating" value={d.summary.average_rating.toFixed(2)} />
            <Stat label="Rated 4★ or more" value={`${Math.round(d.summary.share_4_plus * 100)}%`} />
            <Stat label="Spread (std. dev.)" value={d.summary.std_rating.toFixed(2)} />
          </dl>
        )}
      </header>

      <div className="grid gap-5 lg:grid-cols-12">
        <Panel title="Your Movie DNA" sub="Average trait strength of films you rated 4★+, against the catalogue average." span="lg:col-span-5" section={d.dna}>
          {d.dna.available && (<>
            <div className="h-72"><ResponsiveContainer>
              <RadarChart data={d.dna.profile} outerRadius="72%">
                <PolarGrid stroke="#272A36" />
                <PolarAngleAxis dataKey="label" tick={{ fontSize: 10, fill: '#A1A1AA' }} />
                <PolarRadiusAxis domain={[0, Math.min(1, Math.max(...d.dna.profile.map((p: any) => Math.max(p.you, p.catalog))) * 1.1)]} tick={false} axisLine={false} />
                <Radar name="Catalogue" dataKey="catalog" stroke="#71717A" fill="#71717A" fillOpacity={0.12} />
                <Radar name="You" dataKey="you" stroke="#8B5CF6" fill="#8B5CF6" fillOpacity={0.35} />
                <Tooltip {...TIP} />
              </RadarChart>
            </ResponsiveContainer></div>
            <p className="text-sm text-fg-muted">Your taste is <span className="text-lilac">{d.dna.consistency}</span>. {d.dna.explanation}</p>
          </>)}
        </Panel>

        <Panel title="Favourite genres" sub="How often you rate each genre, and how you rate it relative to your own average." span="lg:col-span-7" section={d.genres}>
          {d.genres.available && <div className="h-80"><ResponsiveContainer>
            <BarChart data={d.genres.items.slice(0, 10)} layout="vertical" margin={{ left: 20 }}>
              <CartesianGrid stroke="#272A36" horizontal={false} />
              <XAxis type="number" {...AXIS} allowDecimals={false} />
              <YAxis type="category" dataKey="genre" {...AXIS} width={90} />
              <Tooltip {...TIP} formatter={(v: any, n: any, p: any) => n === 'count' ? [`${v} films, avg ${p.payload.mean} (${p.payload.lift >= 0 ? '+' : ''}${p.payload.lift} vs you)`, 'Rated'] : v} />
              <Bar dataKey="count" radius={[0, 6, 6, 0]}>
                {d.genres.items.slice(0, 10).map((g: any) => <Cell key={g.genre} fill={g.lift >= 0 ? '#8B5CF6' : '#38BDF8'} fillOpacity={g.low_confidence ? 0.4 : 1} />)}
              </Bar>
            </BarChart></ResponsiveContainer></div>}
          {d.genres.available && <p className="text-xs text-fg-faint">Violet: you rate it above your average. Blue: below. Faded bars rest on fewer than three films.</p>}
        </Panel>

        <Panel title="Rating distribution" sub="How you use the five-star scale." span="lg:col-span-6" section={d.distribution}>
          {d.distribution.available && <div className="h-60"><ResponsiveContainer>
            <BarChart data={d.distribution.bins}>
              <CartesianGrid stroke="#272A36" vertical={false} />
              <XAxis dataKey="rating" {...AXIS} />
              <YAxis {...AXIS} allowDecimals={false} />
              <Tooltip {...TIP} />
              {d.distribution.community_mean && <ReferenceLine x={Math.round(d.distribution.community_mean * 2) / 2} stroke="#D6B8FF" strokeDasharray="4 4" label={{ value: 'community mean', fill: '#D6B8FF', fontSize: 10, position: 'top' }} />}
              <Bar dataKey="count" fill="#A78BFA" radius={[6, 6, 0, 0]} />
            </BarChart></ResponsiveContainer></div>}
        </Panel>

        <Panel title="Favourite decades" sub="Films rated per decade, with your average." span="lg:col-span-6" section={d.decades}>
          {d.decades.available && <div className="h-60"><ResponsiveContainer>
            <BarChart data={d.decades.items}>
              <CartesianGrid stroke="#272A36" vertical={false} />
              <XAxis dataKey="decade" {...AXIS} />
              <YAxis {...AXIS} allowDecimals={false} />
              <Tooltip {...TIP} formatter={(v: any, _n: any, p: any) => [`${v} films, avg ${p.payload.mean}`, 'Rated']} />
              <Bar dataKey="count" fill="#38BDF8" radius={[6, 6, 0, 0]} />
            </BarChart></ResponsiveContainer></div>}
        </Panel>

        <Panel title="Genre × rating heatmap" sub="Where your high and low ratings fall, by genre." span="lg:col-span-7" section={d.heatmap}>
          {d.heatmap.available && <Heatmap h={d.heatmap} />}
        </Panel>

        <Panel title="Ratings over time" sub={`Each rating in order, with a ${d.timeline?.window ?? 5}-rating rolling average.`} span="lg:col-span-5" section={d.timeline}>
          {d.timeline.available && <div className="h-60"><ResponsiveContainer>
            <LineChart data={d.timeline.points.map((p: any, i: number) => ({ ...p, i: i + 1, avg: d.timeline.rolling_mean[i] }))}>
              <CartesianGrid stroke="#272A36" vertical={false} />
              <XAxis dataKey="i" {...AXIS} />
              <YAxis domain={[0.5, 5]} {...AXIS} />
              <Tooltip {...TIP} labelFormatter={(i) => `Rating #${i}`} formatter={(v: any, n: any, p: any) => n === 'rating' ? [`${v}★ ${p.payload.title}`, 'Rated'] : [v, 'Rolling avg']} />
              <Line dataKey="rating" stroke="#71717A" dot={{ r: 2 }} strokeWidth={0} />
              <Line dataKey="avg" stroke="#D6B8FF" dot={false} strokeWidth={2} />
            </LineChart></ResponsiveContainer></div>}
        </Panel>

        <Panel title="Preferred runtime" sub="Runtime against your rating." span="lg:col-span-6" section={d.runtime}>
          {d.runtime.available && (<>
            <div className="h-56"><ResponsiveContainer>
              <ScatterChart><CartesianGrid stroke="#272A36" />
                <XAxis dataKey="runtime" name="Runtime" unit=" min" {...AXIS} type="number" />
                <YAxis dataKey="rating" name="Rating" domain={[0, 5]} {...AXIS} type="number" />
                <ZAxis range={[30, 30]} /><Tooltip {...TIP} />
                <Scatter data={d.runtime.points} fill="#8B5CF6" /></ScatterChart>
            </ResponsiveContainer></div>
            <p className="text-sm text-fg-muted">Median runtime you rate: {d.runtime.median_minutes} min; of films you loved: {d.runtime.liked_median_minutes} min.</p>
          </>)}
        </Panel>

        <Panel title="Favourite directors" sub="Directors with at least two films you've rated." span="lg:col-span-6" section={d.directors}>
          {d.directors.available && <ul className="divide-y divide-ink-700/60">{d.directors.items.map((x: any) => (
            <li key={x.director} className="flex justify-between py-2 text-sm"><span>{x.director}</span><span className="tabular-nums text-fg-muted">{x.count} films, avg {x.mean}</span></li>))}</ul>}
        </Panel>

        <Panel title="Families you return to" sub="Discovered DNA families of the films you rated 4★+." span="lg:col-span-6" section={d.dna}>
          {d.dna.available && <ul className="space-y-2">{d.dna.clusters.slice(0, 6).map((c: any) => (
            <li key={c.id} className="flex items-center gap-3 text-sm">
              <Link to={`/dna?tab=clusters&cluster=${c.id}`} className="link min-w-0 flex-1 truncate">{c.label}</Link>
              <span className="h-1.5 rounded-full bg-violet" style={{ width: `${Math.max(6, (c.count / d.dna.clusters[0].count) * 120)}px` }} />
              <span className="w-6 text-right tabular-nums text-fg-muted">{c.count}</span></li>))}</ul>}
        </Panel>

        <Panel title="Discovery history" sub="Your recent searches and activity." span="lg:col-span-6" section={d.discovery.available ? d.discovery : { available: false, reason: 'Search, open films or rate something and your history will appear here.' }}>
          {d.discovery.available && <ul className="space-y-1.5 text-sm">{d.discovery.recent.slice(0, 8).map((e: any, i: number) => (
            <li key={i} className="flex gap-3"><span className="w-28 shrink-0 text-fg-faint">{new Date(e.at).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })}</span>
              <span className="min-w-0 truncate text-fg-muted">{e.type === 'search' ? <>Searched “{e.payload?.query}”</> : e.movie_id ? <><span className="capitalize">{e.type.replace('_', ' ')}</span> <Link className="link" to={`/movie/${e.movie_id}`}>{e.title ?? `film #${e.movie_id}`}</Link></> : e.type}</span></li>))}</ul>}
        </Panel>
      </div>
    </div>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return <div><dd className="font-display text-3xl font-bold tabular-nums">{value}</dd><dt className="meta">{label}</dt></div>
}

function Panel({ title, sub, span, section, children }: { title: string; sub: string; span: string; section: any; children: ReactNode }) {
  return (
    <section className={`panel flex flex-col gap-4 p-5 ${span}`}>
      <div><h2 className="font-display text-lg font-semibold">{title}</h2><p className="text-sm text-fg-muted">{sub}</p></div>
      {section?.available ? children : (
        <div className="flex flex-1 items-center gap-3 rounded-xl border border-dashed border-ink-700 p-5 text-sm text-fg-muted">
          <Lock className="h-4 w-4 shrink-0 text-fg-faint" />
          <span>{section?.reason ?? 'Not enough data yet.'} {section?.needed != null && <Link to="/for-you" className="link">Rate films</Link>}</span>
        </div>
      )}
    </section>
  )
}

function Heatmap({ h }: { h: any }) {
  const max = Math.max(1, ...h.cells.map((c: any) => c.count))
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[420px] border-separate border-spacing-1 text-xs">
        <thead><tr><th />{h.buckets.map((b: string) => <th key={b} className="pb-1 font-normal text-fg-muted">{b}★</th>)}</tr></thead>
        <tbody>{h.genres.map((g: string) => (
          <tr key={g}><th className="pr-2 text-left font-normal text-fg-muted">{g}</th>
            {h.buckets.map((b: string) => {
              const c = h.cells.find((x: any) => x.genre === g && x.bucket === b)?.count ?? 0
              return <td key={b} title={`${g}, ${b}★: ${c}`} className="h-8 rounded-md text-center tabular-nums"
                style={{ background: c ? `rgba(139,92,246,${0.15 + 0.85 * (c / max)})` : '#151824', color: c / max > 0.5 ? '#fff' : '#A1A1AA' }}>{c || ''}</td>
            })}</tr>))}</tbody>
      </table>
    </div>
  )
}

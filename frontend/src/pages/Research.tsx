/* eslint-disable @typescript-eslint/no-explicit-any */
import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { EmptyState, ErrorNote, Segmented, Skeleton } from '../components/ui'
import { useExperiments, useModelCard } from '../lib/queries'

const NAMES: Record<string, string> = {
  popularity: 'Popularity (Bayesian)', content: 'Content-based', semantic: 'Semantic embedding', item_cf: 'Item-based CF',
  user_cf: 'User-based CF', als: 'ALS matrix factorisation', hybrid: 'Hybrid (served)', hybrid_no_mmr: 'Hybrid without diversity', ncf: 'Neural CF (NeuMF)',
}
const AXIS = { stroke: '#71717A', tick: { fontSize: 11, fill: '#A1A1AA' } }
const TIP = { contentStyle: { background: '#151824', border: '1px solid #272A36', borderRadius: 10, fontSize: 12 }, cursor: { fill: 'rgba(139,92,246,.08)' } }

export default function Research() {
  const exps = useExperiments()
  const card = useModelCard()
  const [sel, setSel] = useState(0)
  const [metric, setMetric] = useState('ndcg')
  if (exps.isLoading) return <Skeleton className="h-96" />
  if (exps.error) return <ErrorNote error={exps.error} />
  const e = exps.data?.[sel]
  return (
    <div className="space-y-10">
      <header className="max-w-3xl">
        <h1 className="font-display text-display-lg font-bold">Research Lab</h1>
        <p className="mt-3 text-fg-muted">Offline comparison of every recommendation method on the same leakage-resistant split. All numbers come from recorded experiment runs; nothing here is typed in by hand.</p>
      </header>
      {!e ? <EmptyState title="No experiments recorded yet" body={<>Run <code className="rounded bg-ink-800 px-1.5">python -m cineverse_ml.cli evaluate</code>, then load the results with <code className="rounded bg-ink-800 px-1.5">python -m scripts.load_catalog</code>.</>} /> : (<>
        {exps.data!.length > 1 && (
          <label className="text-sm text-fg-muted">Experiment{' '}
            <select className="field ml-2 inline-block w-auto py-1.5" value={sel} onChange={(x) => setSel(Number(x.target.value))}>
              {exps.data!.map((x, i) => <option key={x.id} value={i}>{x.id}</option>)}
            </select></label>
        )}
        <section className="grid gap-4 text-sm sm:grid-cols-2 lg:grid-cols-4">
          <Fact k="Split" v={e.split.split === 'global_temporal' ? `Global temporal, cut at ${e.split.cutoff_date}` : 'Per-user temporal'} />
          <Fact k="Users evaluated" v={`${e.eval_users.toLocaleString()} of ${e.population_users.toLocaleString()} sampled`} />
          <Fact k="Relevant item" v={`Test rating ≥ ${e.record_threshold ?? 4}★, K = ${e.k}`} />
          <Fact k="Catalogue / run time" v={`${e.catalog_size.toLocaleString()} films, ${Math.round(e.runtime_seconds / 60)} min`} />
        </section>
        <section className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="section-title">Accuracy at {e.k}</h2>
            <Segmented label="Metric" value={metric} onChange={setMetric} options={[
              { value: 'ndcg', label: 'NDCG' }, { value: 'precision', label: 'Precision' }, { value: 'recall', label: 'Recall' }, { value: 'map', label: 'MAP' }]} />
          </div>
          <div className="panel h-80 p-4"><ResponsiveContainer>
            <BarChart data={Object.entries(e.results).map(([m, r]: [string, any]) => ({ m: NAMES[m] ?? m, v: r[`${metric}@${e.k}`] })).sort((a, b) => b.v - a.v)} layout="vertical" margin={{ left: 40 }}>
              <CartesianGrid stroke="#272A36" horizontal={false} />
              <XAxis type="number" {...AXIS} />
              <YAxis type="category" dataKey="m" width={170} {...AXIS} />
              <Tooltip {...TIP} formatter={(v: any) => Number(v).toFixed(4)} />
              <Bar dataKey="v" fill="#8B5CF6" radius={[0, 6, 6, 0]} />
            </BarChart></ResponsiveContainer></div>
        </section>
        <section className="space-y-3">
          <h2 className="section-title">All metrics</h2>
          <div className="overflow-x-auto rounded-card border border-ink-700/70">
            <table className="w-full min-w-[860px] text-sm">
              <thead className="bg-ink-900 text-xs text-fg-muted"><tr>
                {['Method', `Precision@${e.k}`, `Recall@${e.k}`, `NDCG@${e.k}`, `MAP@${e.k}`, 'Coverage', 'Diversity', 'Novelty (bits)', 'Serendipity', 'ms / user'].map((h) => <th key={h} className="px-3 py-2.5 text-right font-normal first:text-left">{h}</th>)}
              </tr></thead>
              <tbody className="tabular-nums">{Object.entries(e.results).sort((a: any, b: any) => b[1][`ndcg@${e.k}`] - a[1][`ndcg@${e.k}`]).map(([m, r]: [string, any]) => (
                <tr key={m} className="border-t border-ink-700/60">
                  <td className="px-3 py-2.5">{NAMES[m] ?? m}</td>
                  {[`precision@${e.k}`, `recall@${e.k}`, `ndcg@${e.k}`, `map@${e.k}`, 'catalog_coverage', 'intra_list_diversity', 'novelty_bits', 'serendipity', 'ms_per_user'].map((k) => (
                    <td key={k} className="px-3 py-2.5 text-right">{k === 'ms_per_user' || k === 'novelty_bits' ? r[k].toFixed(2) : r[k].toFixed(4)}</td>))}
                </tr>))}</tbody>
            </table>
          </div>
          <p className="text-xs text-fg-faint">Coverage: share of the catalogue recommended to anyone. Diversity: average dissimilarity within a list. Novelty: how rarely recommended films are rated (higher means less obvious). Serendipity: share of recommendations that were relevant and that the popularity baseline would not have suggested.</p>
        </section>
        {e.ncf_training && (
          <section className="grid gap-6 lg:grid-cols-2">
            <div className="panel p-5"><h2 className="font-display text-lg font-semibold">Neural CF training</h2>
              <p className="mb-3 text-sm text-fg-muted">Validation NDCG@10 (leave-last-out, 99 sampled negatives) per epoch. Best epoch {e.ncf_training.best_epoch}; early stopping after 3 epochs without improvement.</p>
              <div className="h-56"><ResponsiveContainer><LineChart data={e.ncf_training.history}>
                <CartesianGrid stroke="#272A36" vertical={false} /><XAxis dataKey="epoch" {...AXIS} /><YAxis {...AXIS} domain={['auto', 'auto']} />
                <Tooltip {...TIP} /><Line dataKey="val_ndcg@10" stroke="#D6B8FF" strokeWidth={2} /><Line dataKey="train_bce" stroke="#38BDF8" strokeWidth={2} />
              </LineChart></ResponsiveContainer></div></div>
            <div className="panel p-5 text-sm"><h2 className="font-display text-lg font-semibold">Limits of offline evaluation</h2>
              <ul className="mt-3 list-disc space-y-2 pl-5 text-fg-muted">{e.limitations.map((l: string) => <li key={l}>{l}</li>)}</ul></div>
          </section>
        )}
        <p className="text-xs text-fg-faint">Experiment {e.id}. Model {e.model_version}. Dataset {e.dataset_version}. Config hash {e.config_hash}. Run {new Date(e.run_at).toLocaleString()}.</p>
      </>)}
      {card.data && (
        <section className="space-y-3">
          <h2 className="section-title">Serving model card</h2>
          <div className="grid gap-4 text-sm sm:grid-cols-2 lg:grid-cols-4">
            <Fact k="Version" v={card.data.model_version} />
            <Fact k="Training data" v={`${card.data.training_ratings.toLocaleString()} ratings from ${card.data.training_users.toLocaleString()} users`} />
            <Fact k="Embedding" v={`${card.data.embedding_backend}${card.data.lsa_explained_variance ? `, ${(card.data.lsa_explained_variance * 100).toFixed(1)}% variance kept` : ''}`} />
            <Fact k="Quality regression" v={`RMSE ${card.data.quality_regression.cv_rmse} vs ${card.data.quality_regression.baseline_rmse_predict_mean} baseline (R² ${card.data.quality_regression.cv_r2})`} />
          </div>
          <div className="panel h-48 p-4"><p className="mb-1 text-xs text-fg-muted">ALS training objective by iteration</p><ResponsiveContainer>
            <LineChart data={card.data.als_loss_history.map((v: number, i: number) => ({ i: i + 1, v }))}>
              <XAxis dataKey="i" {...AXIS} /><YAxis {...AXIS} domain={['auto', 'auto']} tickFormatter={(v) => `${(v / 1e6).toFixed(1)}M`} width={50} />
              <Tooltip {...TIP} /><Line dataKey="v" stroke="#8B5CF6" strokeWidth={2} dot={false} /></LineChart></ResponsiveContainer></div>
        </section>
      )}
    </div>
  )
}

function Fact({ k, v }: { k: string; v: string }) {
  return <div className="panel p-4"><p className="text-xs text-fg-muted">{k}</p><p className="mt-1">{v}</p></div>
}

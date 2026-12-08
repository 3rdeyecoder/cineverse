import clsx from 'clsx'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { Compass, Dna, Sparkles, LibraryBig, BarChart3, Bookmark, CircleUser, FlaskConical } from 'lucide-react'
import { useEffect } from 'react'
import { useAuth } from '../lib/auth'
import { useMeta } from '../lib/queries'

export const NAV = [
  { to: '/', label: 'Discover', icon: Compass, end: true },
  { to: '/dna', label: 'Movie DNA', icon: Dna },
  { to: '/for-you', label: 'For You', icon: Sparkles },
  { to: '/collections', label: 'Collections', icon: LibraryBig },
  { to: '/insights', label: 'Insights', icon: BarChart3 },
  { to: '/watchlist', label: 'My Watchlist', icon: Bookmark },
  { to: '/profile', label: 'Profile', icon: CircleUser },
]

function Wordmark() {
  return (
    <NavLink to="/" className="flex items-center gap-2.5" aria-label="CINEVERSE home">
      <span className="flex h-6 items-end gap-[3px]" aria-hidden>
        {[14, 22, 10, 18, 8].map((h, i) => (
          <span key={i} className="w-[3px] rounded-full" style={{ height: h, background: ['#8B5CF6', '#A78BFA', '#D6B8FF', '#7DD3FC', '#38BDF8'][i] }} />
        ))}
      </span>
      <span className="font-display text-[1.05rem] font-bold tracking-[0.18em] text-fg">CINEVERSE</span>
    </NavLink>
  )
}

function DataBanner() {
  const { data } = useMeta()
  if (!data) return null
  if (data.data_mode === 'synthetic') {
    return <div className="border-b border-warn/30 bg-warn/10 px-4 py-2 text-center text-xs text-warn">
      Demo data: the films, people and ratings shown are invented for development and are not real.</div>
  }
  if (data.data_mode === 'unavailable') {
    return <div className="border-b border-bad/30 bg-bad/10 px-4 py-2 text-center text-xs text-bad">
      The recommendation models are not loaded. Run the training pipeline, then restart the API.</div>
  }
  return null
}

export function Layout() {
  const { user } = useAuth()
  const loc = useLocation()
  useEffect(() => { window.scrollTo(0, 0) }, [loc.pathname])
  return (
    <div className="min-h-screen lg:pl-60">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-ink-800 focus:px-4 focus:py-2">Skip to content</a>
      {/* desktop rail */}
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-60 flex-col border-r border-ink-700/60 bg-ink-950/95 px-5 py-6 backdrop-blur lg:flex">
        <Wordmark />
        <nav className="mt-10 flex flex-1 flex-col gap-1" aria-label="Main">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink key={to} to={to} end={end} className={({ isActive }) => clsx(
              'group flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm transition',
              isActive ? 'bg-ink-800 text-fg' : 'text-fg-muted hover:bg-ink-900 hover:text-fg')}>
              {({ isActive }) => (<>
                <Icon className={clsx('h-[18px] w-[18px]', isActive ? 'text-violet-soft' : '')} strokeWidth={1.75} />
                {label}
              </>)}
            </NavLink>
          ))}
          <NavLink to="/research" className={({ isActive }) => clsx('mt-4 flex items-center gap-3 rounded-xl px-3 py-2 text-xs transition',
            isActive ? 'bg-ink-800 text-fg' : 'text-fg-faint hover:text-fg')}>
            <FlaskConical className="h-4 w-4" strokeWidth={1.75} /> Research Lab
          </NavLink>
        </nav>
        {user ? (
          <NavLink to="/profile" className="flex items-center gap-3 rounded-xl border border-ink-700/70 p-3 hover:border-ink-600">
            <span className="flex h-8 w-8 items-center justify-center rounded-full font-display text-sm font-bold text-ink-950"
              style={{ background: `hsl(${user.avatar_hue} 80% 78%)` }}>{user.display_name.slice(0, 1).toUpperCase()}</span>
            <span className="min-w-0"><span className="block truncate text-sm">{user.display_name}</span>
              <span className="block text-xs text-fg-muted">{user.stats.ratings ?? 0} ratings</span></span>
          </NavLink>
        ) : (
          <div className="flex gap-2">
            <NavLink to="/login" className="btn-ghost flex-1 px-3">Sign in</NavLink>
            <NavLink to="/register" className="btn-primary flex-1 px-3">Join</NavLink>
          </div>
        )}
      </aside>

      {/* mobile top bar */}
      <header className="sticky top-0 z-30 flex items-center justify-between border-b border-ink-700/60 bg-ink-950/90 px-4 py-3 backdrop-blur lg:hidden">
        <Wordmark />
        {user ? <NavLink to="/research" className="btn-quiet p-2" aria-label="Research Lab"><FlaskConical className="h-5 w-5" /></NavLink>
          : <NavLink to="/login" className="btn-ghost px-4 py-1.5">Sign in</NavLink>}
      </header>

      <DataBanner />
      <main id="main" className="mx-auto max-w-[1400px] px-4 pb-28 pt-6 sm:px-6 lg:px-10 lg:pb-16 lg:pt-8">
        <Outlet />
      </main>
      <Footer />

      {/* mobile tab bar */}
      <nav aria-label="Main" className="fixed inset-x-0 bottom-0 z-30 grid grid-cols-7 border-t border-ink-700/60 bg-ink-950/95 pb-[env(safe-area-inset-bottom)] backdrop-blur lg:hidden">
        {NAV.map(({ to, label, icon: Icon, end }) => (
          <NavLink key={to} to={to} end={end} className={({ isActive }) => clsx('flex flex-col items-center gap-1 py-2.5 text-[10px]',
            isActive ? 'text-lilac' : 'text-fg-muted')}>
            <Icon className="h-5 w-5" strokeWidth={1.75} />
            <span className="max-w-full truncate px-0.5">{label.replace('My ', '')}</span>
          </NavLink>
        ))}
      </nav>
    </div>
  )
}

function Footer() {
  const { data } = useMeta()
  return (
    <footer className="mx-auto max-w-[1400px] border-t border-ink-700/50 px-4 pb-28 pt-8 text-xs leading-relaxed text-fg-faint sm:px-6 lg:px-10 lg:pb-10">
      <p className="max-w-3xl">{data?.attribution.movielens}</p>
      <p className="mt-2 flex flex-wrap items-center gap-2">
        {data?.attribution.tmdb}
        {data && !data.tmdb_enriched && ' TMDB metadata has not been fetched for this catalogue yet.'}
      </p>
      {data?.model_version && <p className="mt-2">Model {data.model_version}. Dataset {data.dataset_version}.</p>}
    </footer>
  )
}

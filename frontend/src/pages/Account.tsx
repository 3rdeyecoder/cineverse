import clsx from 'clsx'
import { useState, type FormEvent, type ReactNode } from 'react'
import { Link, useLocation, useNavigate, useSearchParams } from 'react-router-dom'
import { Bookmark, Trash2 } from 'lucide-react'
import { useQueryClient } from '@tanstack/react-query'
import { MovieCard } from '../components/movies'
import { RequireAuth } from '../components/RequireAuth'
import { EmptyState, ErrorNote, Modal, Segmented, Skeleton, useToast } from '../components/ui'
import { api, ApiError } from '../lib/api'
import { useAuth } from '../lib/auth'
import { useWatchlist } from '../lib/queries'
import type { Me } from '../lib/types'

/* ------------------------------------------------------------------ auth pages */
function AuthShell({ title, sub, children }: { title: string; sub: ReactNode; children: ReactNode }) {
  return (
    <div className="mx-auto grid max-w-5xl items-center gap-10 py-6 md:grid-cols-2 md:py-16">
      <div className="hidden md:block">
        <div className="flex h-56 items-end gap-3" aria-hidden>
          {[0.55, 0.9, 0.4, 0.75, 0.3, 0.65, 0.85, 0.5, 0.7].map((h, i) => (
            <span key={i} className="w-4 rounded-full" style={{ height: `${h * 100}%`, background: ['#8B5CF6', '#A78BFA', '#D6B8FF', '#F0ABFC', '#818CF8', '#6366F1', '#7DD3FC', '#38BDF8', '#5EEAD4'][i], opacity: 0.85 }} />
          ))}
        </div>
        <p className="mt-6 max-w-sm font-display text-2xl font-semibold leading-snug">Every film has a fingerprint. Yours does too.</p>
      </div>
      <div className="panel p-6 sm:p-8">
        <h1 className="font-display text-3xl font-bold">{title}</h1>
        <div className="mt-2 text-sm text-fg-muted">{sub}</div>
        <div className="mt-6">{children}</div>
      </div>
    </div>
  )
}

function Field({ label, error, ...p }: React.InputHTMLAttributes<HTMLInputElement> & { label: string; error?: string }) {
  return (
    <label className="block text-sm">
      <span className="mb-1.5 block text-fg-muted">{label}</span>
      <input {...p} className={clsx('field', error && 'border-bad')} aria-invalid={!!error} />
      {error && <span className="mt-1 block text-xs text-bad">{error}</span>}
    </label>
  )
}

function fieldErrors(e: unknown) {
  return e instanceof ApiError ? Object.fromEntries((e.fields ?? []).map((f) => [f.field, f.message])) : {}
}

export function Login() {
  const { login } = useAuth()
  const nav = useNavigate()
  const from = (useLocation().state as { from?: string } | null)?.from ?? '/for-you'
  const [err, setErr] = useState<unknown>(null)
  const [busy, setBusy] = useState(false)
  const submit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const f = new FormData(e.currentTarget)
    setBusy(true); setErr(null)
    try { await login(String(f.get('email')), String(f.get('password'))); nav(from, { replace: true }) } catch (x) { setErr(x) } finally { setBusy(false) }
  }
  return (
    <AuthShell title="Sign in" sub={<>New here? <Link to="/register" className="link">Create an account</Link></>}>
      <form onSubmit={submit} className="space-y-4">
        <Field label="Email" name="email" type="email" autoComplete="email" required />
        <Field label="Password" name="password" type="password" autoComplete="current-password" required />
        {err != null && <ErrorNote error={err} />}
        <button className="btn-primary w-full" disabled={busy}>{busy ? 'Signing in…' : 'Sign in'}</button>
        <Link to="/forgot-password" className="link block text-center text-sm">Forgot your password?</Link>
      </form>
    </AuthShell>
  )
}

export function Register() {
  const { register } = useAuth()
  const nav = useNavigate()
  const [err, setErr] = useState<unknown>(null)
  const [busy, setBusy] = useState(false)
  const fe = fieldErrors(err)
  const submit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const f = new FormData(e.currentTarget)
    setBusy(true); setErr(null)
    try { await register(String(f.get('email')), String(f.get('password')), String(f.get('display_name'))); nav('/for-you', { replace: true }) }
    catch (x) { setErr(x) } finally { setBusy(false) }
  }
  return (
    <AuthShell title="Create your account" sub={<>Already have one? <Link to="/login" className="link">Sign in</Link></>}>
      <form onSubmit={submit} className="space-y-4">
        <Field label="Display name" name="display_name" autoComplete="nickname" required maxLength={80} error={fe.display_name} />
        <Field label="Email" name="email" type="email" autoComplete="email" required error={fe.email} />
        <Field label="Password" name="password" type="password" autoComplete="new-password" required minLength={10} error={fe.password} />
        <p className="text-xs text-fg-faint">At least 10 characters with upper- and lower-case letters and a number.</p>
        {err != null && !Object.keys(fe).length && <ErrorNote error={err} />}
        <button className="btn-primary w-full" disabled={busy}>{busy ? 'Creating account…' : 'Create account'}</button>
      </form>
    </AuthShell>
  )
}

export function ForgotPassword() {
  const [done, setDone] = useState<{ message: string; dev_reset_url?: string } | null>(null)
  const [err, setErr] = useState<unknown>(null)
  const submit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    try { setDone(await api('/auth/password-reset/request', { method: 'POST', json: { email: new FormData(e.currentTarget).get('email') } })) } catch (x) { setErr(x) }
  }
  return (
    <AuthShell title="Reset your password" sub="Enter your account email and we'll send a reset link.">
      {done ? (
        <div className="space-y-3 text-sm"><p>{done.message}</p>
          {done.dev_reset_url && <p className="rounded-lg border border-warn/30 bg-warn/10 p-3 text-warn">Email delivery isn't configured in development. <a className="underline" href={done.dev_reset_url}>Open the reset link</a>.</p>}
        </div>
      ) : (
        <form onSubmit={submit} className="space-y-4">
          <Field label="Email" name="email" type="email" required autoComplete="email" />
          {err != null && <ErrorNote error={err} />}
          <button className="btn-primary w-full">Send reset link</button>
        </form>
      )}
    </AuthShell>
  )
}

export function ResetPassword() {
  const [params] = useSearchParams()
  const nav = useNavigate()
  const toast = useToast()
  const [err, setErr] = useState<unknown>(null)
  const submit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    try {
      await api('/auth/password-reset/confirm', { method: 'POST', json: { token: params.get('token'), new_password: new FormData(e.currentTarget).get('password') } })
      toast('ok', 'Password updated. Sign in with your new password.')
      nav('/login')
    } catch (x) { setErr(x) }
  }
  return (
    <AuthShell title="Choose a new password" sub="All your other sessions will be signed out.">
      <form onSubmit={submit} className="space-y-4">
        <Field label="New password" name="password" type="password" required minLength={10} autoComplete="new-password" />
        {err != null && <ErrorNote error={err} />}
        <button className="btn-primary w-full">Update password</button>
      </form>
    </AuthShell>
  )
}

/* ------------------------------------------------------------------ watchlist */
export function Watchlist() {
  return <RequireAuth reason="Sign in to keep a watchlist."><WatchlistInner /></RequireAuth>
}
function WatchlistInner() {
  const [sort, setSort] = useState('added')
  const { data, isLoading, error, refetch } = useWatchlist(sort)
  const qc = useQueryClient()
  const toast = useToast()
  const remove = async (id: number, title: string) => {
    await api(`/watchlist/${id}`, { method: 'DELETE' })
    qc.invalidateQueries({ queryKey: ['watchlist'] })
    qc.invalidateQueries({ queryKey: ['movie-state', id] })
    toast('ok', `${title} removed from your watchlist`)
  }
  const markWatched = async (id: number, title: string) => {
    await api(`/movies/${id}/interactions/watched`, { method: 'PUT' })
    await api(`/watchlist/${id}`, { method: 'DELETE' })
    qc.invalidateQueries({ queryKey: ['watchlist'] })
    toast('ok', `${title} marked as watched`)
  }
  return (
    <div className="space-y-8">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div><h1 className="font-display text-display-lg font-bold">My Watchlist</h1>
          <p className="mt-2 text-fg-muted">{data ? `${data.total} film${data.total === 1 ? '' : 's'} saved` : ' '}</p></div>
        <Segmented label="Sort watchlist" value={sort} onChange={setSort} options={[
          { value: 'added', label: 'Recently added' }, { value: 'rating', label: 'Highest rated' }, { value: 'year', label: 'Newest' }, { value: 'title', label: 'A–Z' }]} />
      </header>
      {error && <ErrorNote error={error} retry={refetch} />}
      {isLoading ? <div className="grid grid-cols-2 gap-4 sm:grid-cols-4 xl:grid-cols-6">{Array.from({ length: 6 }).map((_, i) => <Skeleton key={i} className="aspect-[2/3]" />)}</div>
        : data && (data.items.length === 0 ? (
          <EmptyState icon={<Bookmark className="h-6 w-6" />} title="Your watchlist is empty"
            body="Save films from Discover, For You or any film page and they'll wait for you here."
            action={<Link to="/" className="btn-primary">Discover films</Link>} />
        ) : (
          <ul className="grid grid-cols-2 gap-x-4 gap-y-8 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-6" aria-label="Watchlist">
            {data.items.map((m) => (
              <li key={m.id}><MovieCard m={m} footer={
                <div className="mt-2 flex gap-1">
                  <button className="btn-quiet flex-1 px-2 py-1 text-xs" onClick={() => markWatched(m.id, m.title)}>Watched</button>
                  <button className="btn-quiet px-2 py-1 text-xs" aria-label={`Remove ${m.title} from watchlist`} onClick={() => remove(m.id, m.title)}><Trash2 className="h-3.5 w-3.5" /></button>
                </div>} /></li>
            ))}
          </ul>
        ))}
    </div>
  )
}

/* ------------------------------------------------------------------ profile */
const GENRES = ['Action', 'Adventure', 'Animation', 'Children', 'Comedy', 'Crime', 'Documentary', 'Drama', 'Fantasy',
  'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']

export function Profile() {
  return <RequireAuth reason="Sign in to manage your profile."><ProfileInner /></RequireAuth>
}
function ProfileInner() {
  const { user, setUser, logout } = useAuth()
  const toast = useToast()
  const nav = useNavigate()
  const [genres, setGenres] = useState(user!.preferences.favorite_genres)
  const discovery = user!.preferences.discovery_level
  const [del, setDel] = useState(false)
  const [delErr, setDelErr] = useState<unknown>(null)
  const [pwErr, setPwErr] = useState<unknown>(null)
  if (!user) return null
  const saveProfile = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const f = new FormData(e.currentTarget)
    try { setUser(await api<Me>('/users/me/profile', { method: 'PATCH', json: { display_name: f.get('display_name'), bio: f.get('bio') || null } })); toast('ok', 'Profile saved') }
    catch (x) { toast('error', (x as Error).message) }
  }
  const savePrefs = async () => {
    try { setUser(await api<Me>('/users/me/preferences', { method: 'PUT', json: { favorite_genres: genres, discovery_level: discovery, onboarding_complete: true } })); toast('ok', 'Preferences saved') }
    catch (x) { toast('error', (x as Error).message) }
  }
  const changePw = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const form = e.currentTarget
    const f = new FormData(form)
    try { await api('/auth/change-password', { method: 'POST', json: { current_password: f.get('current'), new_password: f.get('new') } }); form.reset(); setPwErr(null); toast('ok', 'Password changed') }
    catch (x) { setPwErr(x) }
  }
  const exportData = async () => {
    const data = await api('/users/me/export')
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }))
    const a = document.createElement('a'); a.href = url; a.download = 'cineverse-my-data.json'; a.click(); URL.revokeObjectURL(url)
  }
  const deleteAccount = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    try {
      await api('/users/me', { method: 'DELETE', json: { password: new FormData(e.currentTarget).get('password') } })
      await logout().catch(() => {})
      toast('ok', 'Your account and all its data were deleted')
      nav('/')
    } catch (x) { setDelErr(x) }
  }
  return (
    <div className="mx-auto max-w-3xl space-y-10">
      <header className="flex items-center gap-5">
        <span className="flex h-16 w-16 items-center justify-center rounded-full font-display text-2xl font-bold text-ink-950" style={{ background: `hsl(${user.avatar_hue} 80% 78%)` }}>{user.display_name.slice(0, 1).toUpperCase()}</span>
        <div><h1 className="font-display text-display-md font-bold">{user.display_name}</h1>
          <p className="meta">{user.email}. Member since {new Date(user.created_at).toLocaleDateString(undefined, { month: 'long', year: 'numeric' })}. {user.stats.ratings ?? 0} ratings, {user.stats.watchlist ?? 0} saved.</p></div>
      </header>

      <Card title="Profile">
        <form onSubmit={saveProfile} className="space-y-4">
          <Field label="Display name" name="display_name" defaultValue={user.display_name} required maxLength={80} />
          <label className="block text-sm"><span className="mb-1.5 block text-fg-muted">About you</span>
            <textarea name="bio" defaultValue={user.bio ?? ''} maxLength={500} rows={3} className="field" /></label>
          <button className="btn-primary">Save profile</button>
        </form>
      </Card>

      <Card title="Taste preferences" sub="Favourite genres steer recommendations before you've rated much; afterwards your ratings take over.">
        <div className="flex flex-wrap gap-2">{GENRES.map((g) => (
          <button key={g} aria-pressed={genres.includes(g)} className={clsx('chip', genres.includes(g) && 'chip-on')}
            onClick={() => setGenres(genres.includes(g) ? genres.filter((x) => x !== g) : [...genres, g])}>{g}</button>))}</div>
        <button className="btn-primary mt-5" onClick={savePrefs}>Save preferences</button>
      </Card>

      <Card title="Password">
        <form onSubmit={changePw} className="grid gap-4 sm:grid-cols-2">
          <Field label="Current password" name="current" type="password" required autoComplete="current-password" />
          <Field label="New password" name="new" type="password" required minLength={10} autoComplete="new-password" />
          {pwErr != null && <div className="sm:col-span-2"><ErrorNote error={pwErr} /></div>}
          <div><button className="btn-ghost">Change password</button></div>
        </form>
      </Card>

      <Card title="Your data" sub="Download everything CINEVERSE stores about you, or delete it permanently.">
        <div className="flex flex-wrap gap-3">
          <button className="btn-ghost" onClick={() => exportData().catch((x) => toast('error', x.message))}>Download my data</button>
          <button className="btn-ghost" onClick={async () => { await api('/users/me/history', { method: 'DELETE' }); toast('ok', 'Search and recommendation history cleared') }}>Clear history</button>
          <button className="btn-quiet" onClick={() => logout().then(() => nav('/'))}>Sign out</button>
          <button className="btn border border-bad/40 text-bad hover:bg-bad/10" onClick={() => setDel(true)}>Delete account</button>
        </div>
      </Card>

      <Modal open={del} onClose={() => setDel(false)} title="Delete your account?">
        <form onSubmit={deleteAccount} className="space-y-4">
          <p className="text-sm text-fg-muted">This permanently deletes your account, ratings, watchlist, interactions and history. It can't be undone.</p>
          <Field label="Confirm with your password" name="password" type="password" required autoComplete="current-password" />
          {delErr != null && <ErrorNote error={delErr} />}
          <div className="flex justify-end gap-3"><button type="button" className="btn-ghost" onClick={() => setDel(false)}>Keep my account</button>
            <button className="btn bg-bad text-ink-950 hover:bg-bad/90">Delete account</button></div>
        </form>
      </Modal>
    </div>
  )
}

function Card({ title, sub, children }: { title: string; sub?: string; children: ReactNode }) {
  return <section className="panel p-6"><h2 className="font-display text-xl font-semibold">{title}</h2>{sub && <p className="mt-1 text-sm text-fg-muted">{sub}</p>}<div className="mt-5">{children}</div></section>
}

export function NotFound() {
  return <EmptyState title="This page doesn't exist" body="The link may be broken or the page may have moved." action={<Link to="/" className="btn-primary">Go to Discover</Link>} />
}

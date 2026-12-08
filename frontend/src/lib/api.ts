/**
 * Thin fetch wrapper.
 * - The access token lives only in memory (never localStorage), so XSS cannot read a persisted token.
 * - On a 401 it calls /auth/refresh once (the HttpOnly refresh cookie travels automatically) and retries.
 * - Errors become ApiError with the server's human-readable `detail`.
 */
const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? '/api/v1'

let accessToken: string | null = null
let refreshing: Promise<boolean> | null = null
const listeners = new Set<(token: string | null) => void>()

export function setAccessToken(token: string | null) {
  accessToken = token
  listeners.forEach((l) => l(token))
}
export function getAccessToken() { return accessToken }
export function onTokenChange(fn: (t: string | null) => void) {
  listeners.add(fn)
  return () => listeners.delete(fn)
}

export class ApiError extends Error {
  status: number
  fields?: { field: string; message: string }[]
  constructor(status: number, message: string, fields?: { field: string; message: string }[]) {
    super(message)
    this.status = status
    this.fields = fields
  }
}

export async function refreshSession(): Promise<boolean> {
  if (!refreshing) {
    refreshing = fetch(`${BASE}/auth/refresh`, { method: 'POST', credentials: 'include' })
      .then(async (r) => {
        if (!r.ok) { setAccessToken(null); return false }
        const body = await r.json()
        setAccessToken(body.access_token)
        sessionUser = body.user
        return true
      })
      .catch(() => false)
      .finally(() => { setTimeout(() => { refreshing = null }, 0) })
  }
  return refreshing
}

export let sessionUser: unknown = null

export async function api<T>(path: string, init: RequestInit & { json?: unknown; retry?: boolean } = {}): Promise<T> {
  const headers = new Headers(init.headers)
  if (init.json !== undefined) headers.set('Content-Type', 'application/json')
  if (accessToken) headers.set('Authorization', `Bearer ${accessToken}`)
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers,
    credentials: 'include',
    body: init.json !== undefined ? JSON.stringify(init.json) : init.body,
  })
  if (res.status === 401 && init.retry !== false && accessToken && !path.startsWith('/auth/')) {
    if (await refreshSession()) return api<T>(path, { ...init, retry: false })
  }
  if (!res.ok) {
    let detail = res.statusText || 'Request failed'
    let fields
    try {
      const body = await res.json()
      detail = typeof body.detail === 'string' ? body.detail : body.detail?.model_error ?? detail
      fields = body.errors
    } catch { /* non-JSON error */ }
    if (res.status === 429) detail = 'Too many requests. Wait a moment and try again.'
    throw new ApiError(res.status, detail, fields)
  }
  if (res.status === 204) return undefined as T
  return res.json() as Promise<T>
}

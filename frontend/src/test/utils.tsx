import type { ReactElement } from 'react'
import { render } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { vi } from 'vitest'
import { AuthProvider } from '../lib/auth'
import { ToastProvider } from '../components/ui'

type Route = { match: RegExp; method?: string; status?: number; body: unknown }

/** Mocks fetch with a small route table and records every call. */
export function mockApi(routes: Route[]) {
  const calls: { url: string; method: string; body?: unknown }[] = []
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET'
    calls.push({ url, method, body: init?.body ? JSON.parse(String(init.body)) : undefined })
    const r = routes.find((x) => x.match.test(url) && (!x.method || x.method === method))
    const status = r?.status ?? (r ? 200 : 404)
    return new Response(status === 204 ? null : JSON.stringify(r?.body ?? { detail: 'not mocked' }), { status, headers: { 'Content-Type': 'application/json' } })
  }))
  return calls
}

export function renderApp(ui: ReactElement, path = '/') {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter initialEntries={[path]}>
        <AuthProvider><ToastProvider>{ui}</ToastProvider></AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

export const movie = (id: number, extra: Record<string, unknown> = {}) => ({
  id, title: `Film ${id}`, year: 2001, genres: ['Drama'], runtime: null, poster_url: null, backdrop_url: null,
  bayes_rating: 4.1, rating_mean: 4.2, rating_count: 1234, top_traits: [], dna_scores: { emotional: 0.8, funny: 0.1 }, ...extra,
})

/**
 * Data fetching with TanStack Query: one hook per resource, consistent keys, sensible
 * stale times (catalogue data is static per model version, user data refetches on change).
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from './api'
import { useAuth } from './auth'
import type {
  Collection, GraphEdge, GraphNode, Meta, MovieCard, MovieDetail, RecResponse, SearchResponse, UserMovieState,
} from './types'

const STATIC = 1000 * 60 * 30

export const useMeta = () => useQuery({ queryKey: ['meta'], queryFn: () => api<Meta>('/meta'), staleTime: STATIC })
export const useFeatured = () =>
  useQuery({ queryKey: ['featured'], queryFn: () => api<MovieDetail[]>('/movies/featured'), staleTime: STATIC })
export const useCollections = (preview = 10) =>
  useQuery({ queryKey: ['collections', preview], queryFn: () => api<Collection[]>(`/collections?preview=${preview}`), staleTime: STATIC })
export const useCollection = (slug: string, page: number) =>
  useQuery({
    queryKey: ['collection', slug, page],
    queryFn: () => api<Collection & { total: number; page: number; page_size: number }>(`/collections/${slug}?page=${page}`),
    staleTime: STATIC,
  })
export const useDiscoverOptions = () =>
  useQuery({
    queryKey: ['discover-options'],
    queryFn: () => api<{ refinements: { key: string; label: string }[]; examples: string[] }>('/discover/options'),
    staleTime: Infinity,
  })

export const useMovie = (id: number) =>
  useQuery({ queryKey: ['movie', id], queryFn: () => api<MovieDetail>(`/movies/${id}`), staleTime: STATIC })
export const useSimilar = (id: number) =>
  useQuery({
    queryKey: ['similar', id],
    queryFn: () => api<{ items: (MovieCard & { similarity: number; reasons: string[] })[]; note: string }>(`/movies/${id}/similar?limit=12`),
    staleTime: STATIC,
  })
export function useWhy(id: number) {
  const { user } = useAuth()
  return useQuery({
    queryKey: ['why', id, user?.id ?? 0],
    queryFn: () => api<{ personalized: boolean; reasons: { type: string; details: string[]; anchor_title?: string; anchor_movie_id?: number; anchor_rating?: number; similarity?: number }[] }>(`/movies/${id}/why`),
  })
}
export function useMovieState(id: number) {
  const { user } = useAuth()
  return useQuery({ queryKey: ['movie-state', id], queryFn: () => api<UserMovieState>(`/movies/${id}/me`), enabled: !!user })
}

export function useSearch() {
  return useMutation({
    mutationFn: (body: { query: string; refinements: string[]; limit?: number }) =>
      api<SearchResponse>('/discover/search', { method: 'POST', json: { limit: 20, ...body } }),
  })
}

export function useRecommendations(strategy: string) {
  const { user } = useAuth()
  return useQuery({
    queryKey: ['recs', strategy],
    queryFn: () => api<RecResponse>(`/recommendations?strategy=${strategy}&limit=20`),
    enabled: !!user,
  })
}
/** `round` changes when the client wants a fresh batch (the server skips films the user already rated). */
/** Onboarding suggestions. `seed` > 0 shuffles; `skip` (films marked "haven't seen") is sent with
 * each fetch but is not part of the key, so marking a film doesn't refetch on its own. */
export const useOnboarding = (genres: string[], round = 0, seed = 0, skip: number[] = []) =>
  useQuery({
    queryKey: ['onboarding', genres.join(','), round, seed],
    queryFn: () => {
      const p = new URLSearchParams({ limit: '48' })
      if (genres.length) p.set('genres', genres.join(','))
      if (seed) p.set('seed', String(seed))
      if (skip.length) p.set('skip', skip.slice(-400).join(','))
      return api<{ items: MovieCard[] }>(`/recommendations/onboarding?${p}`)
    },
    staleTime: STATIC,
    placeholderData: (prev) => prev,
  })

export function useWatchlist(sort = 'added') {
  const { user } = useAuth()
  return useQuery({
    queryKey: ['watchlist', sort],
    queryFn: () => api<{ items: (MovieCard & { note: string | null; added_at: string })[]; total: number }>(`/watchlist?sort=${sort}`),
    enabled: !!user,
  })
}

/** Every per-movie user action goes through here so all affected views refresh together. */
export function useMovieActions(id: number) {
  const qc = useQueryClient()
  const settle = (state?: UserMovieState) => {
    if (state) qc.setQueryData(['movie-state', id], state)
    qc.invalidateQueries({ queryKey: ['recs'] })
    qc.invalidateQueries({ queryKey: ['insights'] })
    qc.invalidateQueries({ queryKey: ['why', id] })
  }
  const rate = useMutation({
    mutationFn: (rating: number | null) =>
      rating === null ? api<UserMovieState>(`/movies/${id}/rating`, { method: 'DELETE' })
        : api<UserMovieState>(`/movies/${id}/rating`, { method: 'PUT', json: { rating } }),
    onSuccess: settle,
  })
  const toggle = useMutation({
    mutationFn: ({ kind, on }: { kind: string; on: boolean }) =>
      api<UserMovieState>(`/movies/${id}/interactions/${kind}`, { method: on ? 'PUT' : 'DELETE' }),
    onSuccess: settle,
  })
  const watchlist = useMutation({
    mutationFn: (on: boolean) => on
      ? api(`/watchlist`, { method: 'POST', json: { movie_id: id } })
      : api(`/watchlist/${id}`, { method: 'DELETE' }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['movie-state', id] })
      qc.invalidateQueries({ queryKey: ['watchlist'] })
      qc.invalidateQueries({ queryKey: ['recs'] })
    },
  })
  return { rate, toggle, watchlist }
}

export const useInsights = () => {
  const { user } = useAuth()
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  return useQuery({ queryKey: ['insights'], queryFn: () => api<any>('/insights/me'), enabled: !!user })
}
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export const useExperiments = () => useQuery({ queryKey: ['experiments'], queryFn: () => api<any[]>('/research/experiments'), staleTime: STATIC })
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export const useModelCard = () => useQuery({ queryKey: ['model-card'], queryFn: () => api<any>('/research/model-card'), staleTime: STATIC })

export function useGraph(params: { center?: number; genre?: string; decade?: number; threshold: number; limit: number }) {
  const q = new URLSearchParams({ threshold: String(params.threshold), limit: String(params.limit) })
  if (params.center) q.set('center', String(params.center))
  if (params.genre) q.set('genre', params.genre)
  if (params.decade) q.set('decade', String(params.decade))
  return useQuery({
    queryKey: ['graph', q.toString()],
    queryFn: () => api<{ nodes: GraphNode[]; edges: GraphEdge[]; clusters: Record<string, string>; similarity_scale: { p50: number; p90: number } }>(`/dna/graph?${q}`),
    staleTime: STATIC,
    placeholderData: (prev) => prev,
  })
}
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export const useClusters = () => useQuery({ queryKey: ['clusters'], queryFn: () => api<any>('/dna/clusters'), staleTime: STATIC })
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export const useDnaMap = () => useQuery({ queryKey: ['dna-map'], queryFn: () => api<any>('/dna/map?points=2500'), staleTime: STATIC })
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export const useDimensions = () => useQuery({ queryKey: ['dimensions'], queryFn: () => api<any>('/dna/dimensions'), staleTime: STATIC })
export const useGenres = () =>
  useQuery({ queryKey: ['genres'], queryFn: () => api<{ name: string; count: number }[]>('/movies/genres'), staleTime: STATIC })

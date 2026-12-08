export type Provenance = 'observed' | 'estimated' | 'none'

export interface DnaTrait { key: string; label: string; score: number; provenance: Provenance }

export interface MovieCard {
  id: number
  title: string
  year: number | null
  genres: string[]
  runtime: number | null
  poster_url: string | null
  backdrop_url: string | null
  bayes_rating: number | null
  rating_mean: number | null
  rating_count: number
  top_traits: string[]
  dna_scores?: Record<string, number>
  content_only?: boolean
  quality_source?: 'movielens' | 'tmdb' | 'none'
}

export interface MovieDetail extends MovieCard {
  overview: string | null
  director: string | null
  cast: string[]
  keywords: string[]
  community_tags: [string, number][]
  genome_tags: string[]
  certification: string | null
  tmdb_vote_average: number | null
  tmdb_vote_count: number | null
  imdb_id: string | null
  tmdb_id: number | null
  metadata_source: string
  dna: DnaTrait[]
  cluster: { id: number; label: string } | null
  in_catalog_model: boolean
}

export interface UserMovieState {
  rating: number | null
  liked: boolean
  disliked: boolean
  watched: boolean
  favorite: boolean
  not_interested: boolean
  in_watchlist: boolean
}

export interface Me {
  id: number
  email: string
  display_name: string
  bio: string | null
  avatar_hue: number
  created_at: string
  preferences: { favorite_genres: string[]; discovery_level: number; onboarding_complete: boolean }
  stats: { ratings?: number; watchlist?: number; liked?: number }
}

export interface Interpretation {
  genres: string[]
  excluded_genres: string[]
  traits: { key: string; label: string; direction: 'more' | 'less' }[]
  themes?: { key: string; label: string; direction: 'more' | 'less' }[]
  references: string[]
  year_min: number | null
  year_max: number | null
  hidden_gem: boolean
  runtime_max: number | null
  runtime_min: number | null
  refinements: string[]
  unmatched_terms: string[]
  relative_year_basis: number
}

export interface SearchResult extends MovieCard { score: number; breakdown: Record<string, number>; reasons: string[] }

export interface SearchResponse {
  query: string
  interpretation: Interpretation
  notices: string[]
  weights: Record<string, number>
  items: SearchResult[]
  candidates_considered: number
  personalized: boolean
}

export interface RecReason { signal: string; text: string; evidence_movie_id?: number }
export interface Recommendation extends MovieCard {
  score: number
  breakdown: Record<string, number>
  primary_signal: string | null
  discovery: boolean
  reasons: RecReason[]
}
export interface RecResponse {
  mode: 'cold_start_popular' | 'cold_start_genres' | 'warming_up' | 'personalized'
  strategy: string
  n_ratings: number
  weights: Record<string, number>
  model_version: string
  notes?: string[]
  items: Recommendation[]
}

export interface Collection { slug: string; title: string; tagline: string; rule: string; count: number; items: MovieCard[] }

export interface Meta {
  model_version: string | null
  dataset_version: string | null
  data_mode: 'synthetic' | 'movielens' | 'unavailable'
  catalog_size: number | null
  training_ratings: number | null
  tmdb_enriched: boolean
  metadata_coverage: Record<string, number>
  attribution: { movielens: string; tmdb: string }
}

export interface GraphNode {
  id: number; title: string; year: number | null; genres: string[]; cluster: number
  rating_count: number; bayes_rating: number; top_traits: string[]
  x?: number; y?: number
}
export interface GraphEdge { source: number | GraphNode; target: number | GraphNode; similarity: number }

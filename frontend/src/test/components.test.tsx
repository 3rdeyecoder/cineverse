import { screen, fireEvent, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { describe, expect, it, vi, beforeEach } from 'vitest'
import { DnaStrip } from '../components/dna'
import { StarRating } from '../components/ui'
import { Layout } from '../components/Layout'
import Discover from '../pages/Discover'
import { Watchlist, Login } from '../pages/Account'
import ForYou from '../pages/ForYou'
import { mockApi, movie, renderApp } from './utils'

const META = { data_mode: 'movielens', attribution: { movielens: 'MovieLens attribution', tmdb: 'TMDB attribution' }, tmdb_enriched: false, model_version: 'cv-1', dataset_version: 'ml', metadata_coverage: {} }
const ME = { id: 1, email: 'a@b.co', display_name: 'Ada', bio: null, avatar_hue: 200, created_at: '2026-01-01T00:00:00Z', preferences: { favorite_genres: [], discovery_level: 0.5, onboarding_complete: true }, stats: { ratings: 12 } }
const signedOut = { match: /auth\/refresh/, method: 'POST', status: 401, body: { detail: 'No session' } }
const signedIn = { match: /auth\/refresh/, method: 'POST', body: { access_token: 't', expires_in: 900, user: ME } }

beforeEach(() => { vi.unstubAllGlobals() })

describe('DnaStrip', () => {
  it('renders one bar per trait and describes strong traits for screen readers', () => {
    render9()
    const img = screen.getByRole('img')
    expect(img.querySelectorAll('span')).toHaveLength(9)
    expect(img).toHaveAccessibleName('Strongest traits: Emotional')
  })
  function render9() { renderApp(<DnaStrip scores={{ emotional: 0.9, funny: 0.2 }} />) }
})

describe('StarRating', () => {
  it('supports half stars, clicking and keyboard, and clearing by clicking the same value', async () => {
    const onChange = vi.fn()
    mockApi([signedOut])
    const { rerender } = renderApp(<StarRating value={3} onChange={onChange} />)
    await userEvent.click(screen.getByRole('radio', { name: '4.5 stars' }))
    expect(onChange).toHaveBeenLastCalledWith(4.5)
    fireEvent.keyDown(screen.getByRole('radiogroup'), { key: 'ArrowRight' })
    expect(onChange).toHaveBeenLastCalledWith(3.5)
    rerender(<StarRating value={3} onChange={onChange} />)
    await userEvent.click(screen.getByRole('radio', { name: '3 stars' }))
    expect(onChange).toHaveBeenLastCalledWith(null)
  })
})

describe('Navigation', () => {
  it('shows all seven sections and the synthetic-data banner', async () => {
    mockApi([signedOut, { match: /\/meta/, body: { ...META, data_mode: 'synthetic' } }])
    renderApp(<Routes><Route element={<Layout />}><Route index element={<p>home</p>} /></Route></Routes>)
    const nav = screen.getAllByRole('navigation', { name: 'Main' })[0]
    for (const label of ['Discover', 'Movie DNA', 'For You', 'Collections', 'Insights', 'My Watchlist', 'Profile']) {
      expect(within(nav).getByRole('link', { name: new RegExp(label) })).toBeInTheDocument()
    }
    expect(await screen.findByText(/Demo data/)).toBeInTheDocument()
  })
})

describe('Natural-language search', () => {
  it('sends the query, shows what was understood, ranks results and applies refinements', async () => {
    const result = { ...movie(7, { title: 'Arrival' }), score: 0.9, breakdown: { semantic: 0.4, dna: 0.3 }, reasons: ['Strong on Thought-Provoking (90%, viewer tags)'] }
    const calls = mockApi([
      signedOut,
      { match: /\/meta/, body: META },
      { match: /movies\/featured/, body: [] },
      { match: /\/collections/, body: [] },
      { match: /discover\/options/, body: { refinements: [{ key: 'more_emotional', label: 'More emotional' }], examples: ['Find me a mind-bending science fiction movie.'] } },
      { match: /discover\/search/, method: 'POST', body: { query: 'q', interpretation: { genres: ['Sci-Fi'], excluded_genres: [], traits: [{ key: 'cerebral', label: 'Thought-Provoking', direction: 'more' }], references: ['Interstellar'], year_min: null, year_max: null, hidden_gem: false, runtime_max: null, runtime_min: null, refinements: [], unmatched_terms: ['afterward'], relative_year_basis: 2023 }, notices: [], weights: {}, items: [result], candidates_considered: 5000, personalized: false } },
    ])
    renderApp(<Discover />)
    await userEvent.type(screen.getByLabelText('Describe the movie you want'), 'like Interstellar but smarter')
    await userEvent.click(screen.getByRole('button', { name: /Search/ }))
    expect(await screen.findByText('Like Interstellar')).toBeInTheDocument()
    expect(screen.getByText('More thought-provoking')).toBeInTheDocument()
    expect(screen.getByText(/Matched by meaning only: afterward/)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Arrival' })).toBeInTheDocument()
    const posted = calls.filter((c) => /discover\/search/.test(c.url))
    expect(posted[0].body).toMatchObject({ query: 'like Interstellar but smarter', refinements: [] })
    await userEvent.click(await screen.findByRole('button', { name: 'More emotional' }))
    await waitFor(() => expect(calls.filter((c) => /discover\/search/.test(c.url)).at(-1)!.body).toMatchObject({ refinements: ['more_emotional'] }))
  })
})

describe('Watchlist', () => {
  it('asks signed-out users to sign in', async () => {
    mockApi([signedOut])
    renderApp(<Watchlist />)
    expect(await screen.findByText('Sign in to continue')).toBeInTheDocument()
  })
  it('lists saved films and removes one', async () => {
    const calls = mockApi([signedIn, { match: /\/watchlist\/7/, method: 'DELETE', status: 204, body: null },
      { match: /\/watchlist\?/, body: { items: [{ ...movie(7), note: null, added_at: '2026-01-01' }], total: 1 } }])
    renderApp(<Watchlist />)
    expect(await screen.findByRole('link', { name: /^Film 7/ })).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Remove Film 7 from watchlist' }))
    await waitFor(() => expect(calls.some((c) => c.method === 'DELETE' && /watchlist\/7/.test(c.url))).toBe(true))
    expect(await screen.findByText(/removed from your watchlist/)).toBeInTheDocument()
  })
  it('shows a helpful empty state', async () => {
    mockApi([signedIn, { match: /\/watchlist\?/, body: { items: [], total: 0 } }])
    renderApp(<Watchlist />)
    expect(await screen.findByText('Your watchlist is empty')).toBeInTheDocument()
  })
})

describe('For You', () => {
  it('explains the recommendation mode and shows reasons', async () => {
    mockApi([signedIn, { match: /recommendations\?strategy=hybrid/, body: { mode: 'personalized', strategy: 'hybrid', n_ratings: 12, weights: { content: 0.5, als: 0.5 }, model_version: 'cv-1',
      items: [{ ...movie(3, { title: 'Moon' }), score: 0.8, breakdown: { content: 0.5 }, primary_signal: 'content', discovery: true, reasons: [{ signal: 'content', text: 'Because you rated Arrival 5★ — Both are Sci-Fi.' }] }] } }])
    renderApp(<ForYou />)
    expect(await screen.findByRole('link', { name: 'Moon' })).toBeInTheDocument()
    expect(screen.getByText(/Because you rated Arrival/)).toBeInTheDocument()
    expect(screen.getByText('Outside your usual genres')).toBeInTheDocument()
    expect(screen.getByText(/Built from your ratings/)).toBeInTheDocument()
  })
})

describe('Login', () => {
  it('shows the server error message on bad credentials', async () => {
    mockApi([signedOut, { match: /auth\/login/, method: 'POST', status: 401, body: { detail: 'Incorrect email or password' } }])
    renderApp(<Login />)
    await userEvent.type(screen.getByLabelText('Email'), 'a@b.co')
    await userEvent.type(screen.getByLabelText('Password'), 'nope')
    await userEvent.click(screen.getByRole('button', { name: 'Sign in' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Incorrect email or password')
  })
})

describe('Teach CINEVERSE your taste', () => {
  it('lets a new user search for a film they have seen and rate it', async () => {
    const newUser = { ...ME, stats: { ratings: 0 }, preferences: { ...ME.preferences, onboarding_complete: false } }
    const calls = mockApi([
      { match: /auth\/refresh/, method: 'POST', body: { access_token: 't', expires_in: 900, user: newUser } },
      { match: /recommendations\?strategy=hybrid/, body: { mode: 'cold_start_popular', strategy: 'hybrid', n_ratings: 0, weights: {}, model_version: 'cv-1', items: [] } },
      { match: /recommendations\/onboarding/, body: { items: [movie(1, { title: 'Titanic' })] } },
      { match: /\/movies\?q=friday/, body: { items: [movie(42, { title: 'Friday', year: 1995, genres: ['Comedy'] })], total: 1 } },
      { match: /\/movies\/42\/me/, body: { rating: null, liked: false, disliked: false, watched: false, favorite: false, not_interested: false, in_watchlist: false } },
      { match: /\/movies\/1\/me/, body: { rating: null, liked: false, disliked: false, watched: false, favorite: false, not_interested: false, in_watchlist: false } },
      { match: /\/movies\/42\/rating/, method: 'PUT', body: { rating: 4.5, liked: false, disliked: false, watched: true, favorite: false, not_interested: false, in_watchlist: false } },
      { match: /\/users\/me$/, body: { ...newUser, stats: { ratings: 1 } } },
    ])
    renderApp(<ForYou />)
    expect(await screen.findByRole('heading', { name: 'Teach CINEVERSE your taste' })).toBeInTheDocument()
    expect(await screen.findByRole('link', { name: /^Titanic/ })).toBeInTheDocument()
    await userEvent.type(screen.getByLabelText("Search for a film you've seen"), 'friday')
    expect(await screen.findByText('Results for “friday”')).toBeInTheDocument()
    const card = (await screen.findByRole('link', { name: /^Friday/ })).closest('div.group') as HTMLElement
    await userEvent.click(within(card).getByRole('radio', { name: '4.5 stars' }))
    await waitFor(() => expect(calls.find((c) => c.method === 'PUT' && /movies\/42\/rating/.test(c.url))?.body).toEqual({ rating: 4.5 }))
    expect(await screen.findByText('1 of 5 rated')).toBeInTheDocument()
  })
})

describe('Rating suggestions', () => {
  it('replaces a rated suggestion with the next one and lists it under Just rated', async () => {
    const newUser = { ...ME, stats: { ratings: 0 }, preferences: { ...ME.preferences, onboarding_complete: false } }
    const films = Array.from({ length: 20 }, (_, i) => movie(i + 1, { title: `Suggestion ${i + 1}` }))
    const state = { rating: null, liked: false, disliked: false, watched: false, favorite: false, not_interested: false, in_watchlist: false }
    const calls = mockApi([
      { match: /auth\/refresh/, method: 'POST', body: { access_token: 't', expires_in: 900, user: newUser } },
      { match: /recommendations\?strategy=hybrid/, body: { mode: 'cold_start_popular', strategy: 'hybrid', n_ratings: 0, weights: {}, model_version: 'cv-1', items: [] } },
      { match: /recommendations\/onboarding/, body: { items: films } },
      { match: /\/movies\/1\/rating/, method: 'PUT', body: { ...state, rating: 4, watched: true } },
      { match: /\/movies\/\d+\/me/, body: state },
      { match: /\/users\/me$/, body: { ...newUser, stats: { ratings: 1 } } },
    ])
    renderApp(<ForYou />)
    const first = (await screen.findByRole('link', { name: /^Suggestion 1\b/ })).closest('div.group') as HTMLElement
    expect(screen.queryByRole('link', { name: /^Suggestion 19\b/ })).not.toBeInTheDocument()   // only 18 shown
    await userEvent.click(within(first).getByRole('radio', { name: '4 stars' }))
    await waitFor(() => expect(calls.some((c) => c.method === 'PUT' && /movies\/1\/rating/.test(c.url))).toBe(true))
    expect(await screen.findByRole('link', { name: /^Suggestion 19\b/ }, { timeout: 3000 })).toBeInTheDocument()
    const cards = Array.from(document.querySelectorAll('div.group')).map((e) => e.textContent ?? '')
    expect(cards.some((t) => /Suggestion 1\b/.test(t))).toBe(false)
    expect(screen.getByText(/Just rated/)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /Suggestion 1 4★/ })).toHaveAttribute('href', '/movie/1')
  })
})

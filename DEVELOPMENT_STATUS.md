# Development status

_Last updated: 2026-12-08. Data: MovieLens `ml-latest` (real). Metadata: TMDB not yet fetched._

## Stage summary

| Stage | Status | Notes |
|---|---|---|
| 1 Architecture & design system | ✅ Done | Tokens in `tailwind.config.js` (brief palette), Space Grotesk + Inter, DNA-spectrum signature element |
| 2 Frontend & navigation | ✅ Done | 7 sections + Research Lab, detail page, auth pages; desktop rail and mobile tab bar |
| 3 Backend & database | ✅ Done | FastAPI, 18 tables, 2 Alembic migrations, auth, rate limiting, logging, health checks |
| 4 Data ingestion | ✅ Done (MovieLens) / ⏳ Ready (TMDB) | TMDB client is implemented and unit-safe; it needs your token on a machine that can reach TMDB |
| 5 Statistics & feature engineering | ✅ Done | Bayesian ratings, 7 feature views, missing-value strategy |
| 6 Content-based engine | ✅ Done | Weighted multi-view similarity, explanations |
| 7 Collaborative filtering | ✅ Done | Item-kNN, user-kNN, implicit ALS with fold-in |
| 8 Hybrid recommendations | ✅ Done | Cold-start modes, MMR, evidence-based explanations |
| 9 NLP & semantic discovery | ✅ Done | Parser, LSA embeddings, refinements; sentence-transformers optional |
| 10 Movie DNA & clustering | ✅ Done | Genome-grounded traits + classifiers, K-means vs Ward, graph explorer |
| 11 Personalisation & analytics | ✅ Done | Insights with data-sufficiency rules, export/delete |
| 12 Advanced ML | ✅ Done | NeuMF trained and evaluated; not served (did not beat baselines) |
| 13 Testing & optimisation | ✅ Done | 49 backend, 9 component, 1 e2e journey (desktop + mobile) |
| 14 Deployment & documentation | ✅ Done | Docker Compose, env templates, README, Learning Guide, docs/ |

## Completed features
- Natural-language discovery with interpretation, negation, reference titles, eras, hidden gems and 8 working refinements
- 10 rule-based collections; hero rotation
- Movie detail with DNA provenance, tags, similar films with reasons, personalised "Why You Might Like This Movie", and all interactions (rate, like, dislike, watchlist, watched, favourite, not interested)
- Movie DNA graph (zoom, pan, select, centre, genre/decade filters, threshold, edge explanations), families with metrics, PCA map, trait model cards
- Hybrid / content / collaborative / popular recommendations with breakdowns; onboarding for cold start
- Insights: DNA radar, genres, distribution, decades, heatmap, timeline, runtime, directors, families, history
- Research Lab with recorded experiment, NCF curves, serving model card
- Auth: Argon2id, JWT access tokens in memory, rotating HttpOnly refresh cookies with reuse detection, reset flow, change password, export, delete

## Recent changes
- **Skip, shuffle and show more in onboarding (2026-12-08).** Each suggestion has a "Haven't seen it" link that swaps it for another film (one-step undo). These are stored in the browser per user and sent as `skip` so they don't return; they are not treated as dislikes. **Shuffle** passes a random `seed`, which reshuffles within popularity tiers of 40 per cluster so suggestions stay well known. **Show 12 more** grows the grid.
- **Rate-and-replace onboarding (2026-12-08).** Rating a suggestion moves it to a "Just rated" row (tap to change) and the next suggestion takes its place; the server skips films the user already rated, liked, disliked or dismissed, refills in batches of 48, mixes in recent releases and leaves out stand-up specials.
- **Recent releases, TMDB robustness, stand-up gate, evidence-weighted similarity (2026-12-08).**
  - `enrich-tmdb` now resolves films by link → IMDb id → title+year search, falls back to English translations for missing synopses, records results in `data/raw/tmdb/resolved.json`, and prints a coverage report.
  - Recent releases (from the year MovieLens ends to today, ≥ 150 TMDB votes) are added as **content-only** films: searchable, recommendable by content, quality calibrated from TMDB votes to the MovieLens scale by OLS (recorded in the model card), no DNA/theme guesses, a "New Since MovieLens" collection, and UI labels. Migration 0004.
  - Stand-up specials: detected from tags/genome/TMDB keywords or "Name: Title" + Comedy-only + runtime ≤ 85 min; hidden from recommendations until the user rates/likes one, down-ranked in search unless asked for. A learned detector was evaluated and rejected (CV precision < 70 %).
  - Content similarity now scales by the share of feature weight actually comparable (sparse films no longer look "very similar" on genre alone).
- **Onboarding search + performance (2026-12-08).** "Teach CINEVERSE your taste" now has title search, a 5-step progress bar, and a "Rate more films" button after onboarding. Fixed two bugs found while testing it: (1) `/recommendations/onboarding` took ~40 s because bundle lookups (`genre_sets`, `titles`, `index_of`) were rebuilt on every access inside loops; now cached (0.03 s); (2) small star ratings jumped ~10 px on hover because the "Not rated" label wrapped, so clicks missed; the label now has a fixed single-line width.
- **Themes in search (2026-12-08).** Bug report: "black film 90s old comedy" returned *Black Cat, White Cat* and generic comedies because "black" was matched as a word. Added 15 evidence-grounded themes (`dna/themes.py`); the query now returns *Friday*, *House Party*, *Boomerang*, *Life*, *CB4*, *The Players Club*… with the viewer tags that justify each. "black comedy" is read as Black-cinema comedy with a notice pointing to "dark comedy" for dark humour.
- `.env` parsing fixes: CLI reads `backend/.env`; `CORS_ORIGINS` accepts plain comma-separated values.

## In progress / outstanding
- **TMDB enrichment run**: blocked here by network policy; run `enrich-tmdb` locally with your token. After that, plots, posters, cast, runtime and directors flow through automatically.
- Email delivery for password reset (needs an email provider choice and credentials).
- Feeding CINEVERSE users' ratings back into scheduled retraining.
- Redis-backed rate limiting/caching for multi-replica deployments.
- Optional UMAP map; optional sentence-transformer embeddings (needs local model download).

## Known bugs / rough edges
- The ranked lists and family descriptions use MovieLens's own title formatting for alternative titles, e.g. "Amelie (Fabuleux destin d'Amélie Poulain, Le)". Leading articles are restored only for the main title.
- The graph explorer at 300 nodes is smooth on desktop but can be heavy on older phones.
- Vite warns that the chart chunk is > 400 kB (code-split already; acceptable).

## Test results (latest run)
- `pytest`: **71 passed** against PostgreSQL 16, ~26 s
- `vitest`: **11 passed**
- Playwright `journey.spec.ts`: **2 passed** (desktop 1440×900 and Pixel 7) against the real ml-latest stack
- Frontend type-check (`tsc -b`) and production build: clean

## Technical decisions
| Decision | Why |
|---|---|
| Ship `ml-latest` (33.8M ratings) instead of `ml-latest-small` | You supplied it; it includes the tag genome, which makes DNA far more reliable |
| Catalogue = films with ≥ 20 ratings | Below that, averages, neighbours and DNA are noise |
| Train CF on a 60k-user sample | Fits an 8 GB machine; configurable |
| Implicit ALS from stars instead of explicit-rating MF | Top-N ranking objective; handles "rated low" as negative confidence |
| Custom numpy ALS rather than the `implicit` library | Transparent for study; fold-in for new users; no compiled dependency |
| LSA as default embedding | Reproducible and offline; transformer model download was blocked in the build environment |
| DNA = lexicon over tags/genome + classifier estimates with provenance | Subjective traits must be grounded in what viewers wrote, never assigned by hand |
| `tmdb_id` not unique | MovieLens maps some movieIds to the same TMDB id (found during the real-data load; migration 0002) |
| Access token in memory, refresh token HttpOnly cookie | Limits XSS token theft; rotation + reuse detection limits replay |
| NCF not served | It underperformed popularity on the temporal split |
| Procedural DNA art instead of posters when TMDB is absent | Never fabricate posters |

## Run log
- 2026-12-07 23:53 UTC: first real-data model `cv-20261207235322-d96c03caa1`
- 2026-12-08 00:22 UTC: experiment `exp-20261208-002242-baseline-comparison` (9 models, 27.5 min incl. NCF)
- 2026-12-08: title-cleaning fix ("X, The (alt)" → "The X (alt)"), re-ingest and retrain → serving model `cv-20261208003112-6651b8e293`
- 2026-12-08: E2E found two real session bugs, both fixed: (1) a refresh response lost to a page navigation made the next refresh look like token theft → 30 s rotation grace window (migration 0003); (2) `/auth/refresh` shared the 10/min login rate limit → own bucket
- 2026-12-08: screenshot review fixes: hero art positioning, "emotionally intense" parsed as emotional (not suspense), compact thumbnails, radar scaling, "top 0%" wording

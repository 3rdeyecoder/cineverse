# CINEVERSE

**Describe the film you want to feel, and see exactly why each recommendation fits.**

CINEVERSE is a full-stack movie discovery platform built on real MovieLens data (33.8 million ratings, 2.3 million tags, the 1,128-tag genome). It combines natural-language search, a "Movie DNA" engine, five families of recommendation algorithms, unsupervised clustering, personal analytics and a reproducible research lab. Every score it shows can be traced back to data.

| | |
|---|---|
| **Frontend** | React 19, TypeScript, Vite, Tailwind CSS, TanStack Query, Recharts, react-force-graph |
| **Backend** | Python 3.13, FastAPI, SQLAlchemy 2, Alembic, PostgreSQL 16 (pg_trgm), Argon2id, JWT + rotating refresh cookies |
| **ML** | NumPy, SciPy (sparse), scikit-learn, PyTorch (research), pandas/pyarrow |
| **Data** | MovieLens `ml-latest` (GroupLens), TMDB API enrichment (optional) |

![Discover](docs/screenshots/discover.png)

More screenshots: [docs/screenshots](docs/screenshots).

---

## Contents
1. [What it does](#what-it-does)
2. [Architecture](#architecture)
3. [Quick start](#quick-start)
4. [Data pipeline](#data-pipeline)
5. [Models](#models)
6. [Results](#results)
7. [API](#api)
8. [Testing](#testing)
9. [Deployment](#deployment)
10. [Known limitations](#known-limitations)
11. [Future development](#future-development)
12. [Licences and attribution](#licences-and-attribution)

Further reading: **[LEARNING_GUIDE.md](LEARNING_GUIDE.md)** (concepts, maths and a file-by-file code guide), [DEVELOPMENT_STATUS.md](DEVELOPMENT_STATUS.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/DATABASE.md](docs/DATABASE.md), [docs/API.md](docs/API.md), [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

---

## What it does

- **Discover.** A hero film chosen daily from highly rated, widely seen titles with a strong DNA identity. Natural-language search ("something like Gone Girl with psychological tension and unpredictable storytelling") that shows what it understood: reference films, genres, traits with negation, eras, hidden-gem intent, and the words it could only match by meaning. Eight refinements (more emotional, less mainstream, older, shorter…) change the ranking itself. Ten rule-based collections, each with its rule printed.
- **Themes.** Fifteen subject themes (Black cinema, Christmas, high school, time travel, zombies, superheroes, LGBTQ+, true stories, sports, hip hop, anime, dogs, space, heists, historical) understood in search. Each is grounded in tag-genome relevance and viewer tags, and an explicitly requested theme filters results to films with evidence.
- **Movie detail.** Ratings (MovieLens average, Bayesian-weighted, TMDB when enriched), DNA chart with provenance, tag-genome themes and community tags, rate in half stars, like/dislike, watchlist, watched, favourite. "Why You Might Like This Movie" compares the film with the ones *you* rated. Similar films come with reasons.
- **Movie DNA.** Nine traits (Mind-Bending, Thought-Provoking, Emotional, Romantic, Suspenseful, Dark, Visually Distinctive, Fast-Paced, Funny) grounded in the tag genome and viewer tags, estimated by classifiers where evidence is missing. Includes an interactive similarity graph (zoom, pan, select, centre, filter by genre and decade, similarity threshold, click an edge for its explanation), discovered families with silhouette and Davies–Bouldin scores, a PCA map, and per-trait model cards with ROC-AUC.
- **For You.** A hybrid recommender (content + item-CF + ALS + popularity + preferences) with cold-start onboarding, a method switch, MMR diversity, per-item contribution bars and evidence-based reasons. "Not interested" feeds back immediately.
- **Insights.** DNA radar against the catalogue, genre affinities, rating distribution, decades, a genre × rating heatmap, ratings over time, runtime, directors, the families you return to, and discovery history. Each panel unlocks only when there is enough data.
- **Research Lab.** Eight algorithms compared on a leakage-resistant temporal split: Precision, Recall, NDCG, MAP, coverage, diversity, novelty and serendipity, plus NCF training curves and the serving model card.
- **Accounts.** Registration, login, rotating refresh sessions with reuse detection, password reset, profile, preferences, JSON data export, history clearing and full account deletion.

## Architecture

```mermaid
flowchart LR
  ZIP[MovieLens zip] --> RAW[(data/raw · read-only)] --> PROC[(data/processed · parquet + lineage)]
  TMDB[TMDB API] -.optional.-> RAW
  PROC --> TRAIN[train] --> ART[(data/artifacts · bundle + model card)]
  PROC --> EVAL[evaluate] --> EXP[(data/experiments)]
  ART --> API[FastAPI /api/v1] <--> PG[(PostgreSQL)]
  EXP --> PG
  WEB[React SPA] --> API
```

Offline training and online serving are separate: the API only loads a versioned bundle. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```
cineverse/
├── backend/
│   ├── app/                 FastAPI app (core, db, api/v1, services)
│   ├── cineverse_ml/        offline ML package (data, features, models, dna, evaluation, train, cli)
│   ├── alembic/             migrations
│   ├── config/model_config.json
│   ├── scripts/load_catalog.py
│   └── tests/               pytest (ml + api, real PostgreSQL)
├── frontend/                React app, Vitest tests, Playwright e2e
├── data/                    raw / processed / artifacts / experiments (git-ignored except experiments)
├── docs/                    architecture, database, API, deployment, screenshots
├── docker-compose.yml
├── LEARNING_GUIDE.md
└── DEVELOPMENT_STATUS.md
```

## Quick start

Prerequisites: Python 3.12+, Node 20+, PostgreSQL 16, and `ml-latest.zip` from <https://grouplens.org/datasets/movielens/latest/>.

```bash
# database
createuser cineverse --pwprompt && createdb cineverse -O cineverse

# backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env                  # set JWT_SECRET; DATABASE_URL if your password differs
alembic upgrade head
python -m cineverse_ml.cli ingest --zip ~/Downloads/ml-latest.zip
python -m cineverse_ml.cli train
python -m scripts.load_catalog
uvicorn app.main:app --reload --port 8000     # API docs at http://localhost:8000/api/docs

# frontend (new terminal)
cd frontend && npm install && npm run dev     # http://localhost:5173
```

`make` targets wrap these steps (`make ingest ZIP=…`, `make train`, `make load`, `make api`, `make web`, `make test`).

### Environment
`backend/.env.example` documents every variable. Secrets (`JWT_SECRET`, `TMDB_API_TOKEN`, database password) are read from the environment only and never reach the frontend.

### TMDB enrichment (posters, plots, cast, runtime, recent releases)
1. Put your **API Read Access Token** in `backend/.env` as `TMDB_API_TOKEN=…`.
2. `python -m cineverse_ml.cli enrich-tmdb`. Step 1 fetches the ~23k catalogue films (≤ 20 requests/s, backoff, cached in `data/raw/tmdb/`), recovering stale MovieLens links via IMDb id and title search. Step 2 adds **recent releases** (MovieLens ends July 2023) that have ≥ 150 TMDB votes. It ends with a coverage report.
3. `python -m cineverse_ml.cli ingest --raw-dir ../data/raw/ml-latest && python -m cineverse_ml.cli train && python -m scripts.load_catalog`.

Without TMDB the app is fully functional. Films get procedural cover art generated from their own DNA, which is clearly not a poster, and synopsis/runtime/director panels say the data is not loaded.

## Data pipeline

`acquire → validate → clean → (enrich) → features → train → evaluate → artifacts`. Implemented in `backend/cineverse_ml/data/` and `train.py`.

- **Raw** files are extracted read-only and never modified; processed data is written to `data/processed/<dataset_version>/` with `lineage.json` (SHA-256 of every source file, validation report, processing steps).
- **Validation** checks schema, rating range and half-steps, duplicates, referential integrity, timestamps, missing years and shared TMDB ids. Errors stop the pipeline; warnings are recorded.
- **Cleaning** parses years, restores inverted titles ("Matrix, The" → "The Matrix"), splits genres, normalises tags, keeps the latest duplicate rating and filters the genome to known films.
- **Catalogue**: films with ≥ 20 ratings (23,426 of 86,537) are modelled; below that, averages and similarities are not reliable.
- **Training sample**: collaborative models train on a reproducible random sample of 60,000 users with ≥ 10 ratings (7.1M ratings) to fit an 8 GB machine; set `training.max_users` to `null` to use everyone.

A synthetic dataset in MovieLens format (`python -m cineverse_ml.cli synthetic`) exists for tests only. It is flagged end to end, and the UI shows a "Demo data" banner if it is ever served.

## Models

| Component | File | Notes |
|---|---|---|
| Bayesian popularity | `models/popularity.py` | `WR = v/(v+m)·R + m/(v+m)·C`, m = 80th percentile of counts |
| Content similarity | `models/content.py` | weighted cosine over genome, genres, tags, plot, DNA, LSA embedding, people; weights renormalised over available views; top-30 neighbours precomputed |
| Item-based CF | `models/knn.py` | adjusted cosine with significance shrinkage, top-50 neighbours |
| User-based CF | `models/knn.py` | request-time, shrunk centred cosine |
| ALS | `models/als.py` | implicit-feedback ALS with confidence from stars; closed-form fold-in for app users |
| Hybrid | `models/hybrid.py` | normalised signal blend, CF ramp `n/(n+8)`, cold-start modes, MMR (λ = 0.82), evidence-based explanations |
| Semantic search | `models/search.py` | parser (references, genres, traits, negation, eras, runtime, gems) + semantic, lexical, genre, DNA, reference, quality and personal signals |
| Movie DNA | `dna/scoring.py` | tag-genome evidence; per-trait logistic regression (CV ROC-AUC 0.92–0.97) for films without it; provenance on every score |
| Themes | `dna/themes.py` | genome + viewer-tag evidence (relative to how heavily a film is tagged); classifier estimates only if ≥ 85 % CV precision **and** a distribution-shift sanity check pass (none currently do, so themes are observed-only) |
| Clustering | `dna/clustering.py` | PCA → K-means sweep (silhouette) vs Ward; auto-described families |
| Quality prior | `train.py` | ridge regression for new films (CV RMSE 0.21 vs 0.35 baseline) |
| Neural CF | `models/ncf.py` | NeuMF, negative sampling, early stopping, checkpoints; research only |

All hyperparameters live in `backend/config/model_config.json`, documented inline and in the Learning Guide.

```bash
python -m cineverse_ml.cli train                                   # ≈ 5 min, ≈ 4 GB peak
python -m cineverse_ml.cli evaluate --models popularity,content,semantic,item_cf,user_cf,als,hybrid,hybrid_no_mmr,ncf
python -m scripts.load_catalog                                     # registers model + experiments in PostgreSQL
```

## Results

Recorded experiment `exp-20261208-002242-baseline-comparison` (also shown in the in-app Research Lab):

- **Split**: global temporal, cut-off 2018-07-03 (train before, test after). The population is a reproducible sample of 20,000 MovieLens users. Every model is trained from scratch on the same 1.88M training ratings.
- **Evaluated**: 547 users with ≥ 5 training ratings and ≥ 1 test rating ≥ 4★. Catalogue: 6,810 films with ≥ 20 training ratings. K = 10.

| Method | P@10 | R@10 | NDCG@10 | MAP@10 | Coverage | Diversity | Novelty (bits) | Serendipity |
|---|---|---|---|---|---|---|---|---|
| Hybrid without MMR | **0.182** | 0.073 | **0.205** | **0.125** | 0.127 | 0.592 | 10.41 | 0.142 |
| **Hybrid (served)** | 0.179 | **0.074** | 0.201 | 0.120 | 0.142 | 0.677 | 10.57 | **0.144** |
| ALS | 0.157 | 0.068 | 0.178 | 0.103 | **0.169** | **0.696** | 10.46 | 0.134 |
| Item-based CF | 0.147 | 0.063 | 0.169 | 0.101 | 0.139 | 0.656 | 10.75 | 0.118 |
| Semantic embedding | 0.137 | 0.057 | 0.157 | 0.086 | 0.093 | 0.500 | 10.61 | 0.108 |
| User-based CF | 0.135 | 0.060 | 0.155 | 0.087 | 0.090 | 0.637 | 10.03 | 0.083 |
| Content-based | 0.130 | 0.051 | 0.148 | 0.081 | 0.146 | 0.556 | **11.57** | 0.109 |
| Popularity (Bayesian) | 0.099 | 0.040 | 0.108 | 0.055 | 0.015 | 0.577 | 9.53 | 0.000 |
| Neural CF (NeuMF) | 0.094 | 0.033 | 0.102 | 0.053 | 0.049 | 0.587 | 8.96 | 0.058 |

How to read this:
- The served hybrid is **86 % better than popularity on NDCG@10** and 13 % better than the best single model (ALS).
- MMR diversity costs 2 % NDCG and buys 14 % more intra-list diversity and 12 % more coverage. That is the trade-off it is designed to make.
- **NeuMF did not beat the simpler baselines**: it scores slightly below popularity on accuracy despite a rising validation curve (best epoch 15, validation NDCG@10 0.42 on the sampled-negative protocol). Following the brief, it is kept as a documented research model and is **not** used for serving. This matches published re-evaluations of NCF on MovieLens (Rendle et al., 2020).
- Absolute numbers are low because the task is hard: predicting which of ~6,800 films a user will rate highly in the *future*, counting unrated films as misses.

Clustering on the full catalogue (serving model): K-means k = 13, silhouette 0.16, Davies–Bouldin 1.60; Ward linkage on a 4,000-film sample scores lower (silhouette 0.08). Films form a continuum, so the UI calls clusters "families" and generates their labels from their contents.

**Re-check after the evidence-weighted similarity change** (`exp-20261208-071435-evidence-weighted-similarity`, same split and users): served hybrid NDCG@10 0.2011 → 0.2016, content-based 0.1476 → 0.1464, all other models identical. The change removes odd sparse-data recommendations without costing measured accuracy.

These numbers come from one run on one split. Re-running `evaluate` reproduces them exactly (seeded; see `test_evaluation_is_reproducible`), but they are not a statement about other datasets.

## API

Versioned REST under `/api/v1` with Pydantic validation, typed responses, consistent JSON errors, request IDs and OpenAPI docs at `/api/docs`. Full table: [docs/API.md](docs/API.md).

## Testing

```bash
cd backend && python -m pytest -q          # 70 tests: ML + API on a real PostgreSQL test database
cd frontend && npx vitest run              # 11 component tests
cd frontend && npx playwright test         # core journey e2e, desktop + mobile (API must be running)
```

- **Backend** (`tests/`) covers data validation, cleaning, Bayesian shrinkage, DNA provenance, item-kNN, ALS loss and fold-in, metrics against hand-computed values, bundle consistency, cold-start modes, explanation evidence, search parsing (references, negation, eras), refinements changing rankings, serialisation round-trip, evaluation reproducibility, temporal-split leakage, NCF checkpoints, auth flows, refresh-token reuse detection, password policy and hashing, reset tokens, authorisation isolation between users, rate limiting, catalogue filters, collections, DNA endpoints, watchlist, recommendations, insights thresholds, account-deletion cascade and DB constraints. The test DB uses `TEST_DATABASE_URL` (default `cineverse_test`), and tests run on the synthetic dataset in a temp directory.
- **E2E** (`frontend/e2e/journey.spec.ts`): register → search → open the first result → rate 4.5★ (asserts the API stored it) → add to watchlist (asserts it appears) → For You (asserts ≥ 10 recommendations and an explanation citing the film just rated, and that the rated film isn't recommended back).

## Deployment

Local and production instructions are kept separate in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md): Docker Compose (PostgreSQL, API, nginx-served SPA, pipeline service), env templates, migrations on start-up, health checks, structured logs, backup guidance, and a production checklist. The API refuses to start in production with a default JWT secret or insecure cookies.

## Known limitations

- **No TMDB metadata yet in this build.** Plots, posters, cast, directors and runtimes appear after you run `enrich-tmdb` with your token. Until then, the runtime refinement and the director/runtime insights say so instead of guessing.
- **Catalogue threshold.** Films with fewer than 20 MovieLens ratings are not modelled.
- **Training sample.** Collaborative models use 60,000 of 330,975 users by default (memory). Raising it should improve CF slightly.
- **Embeddings.** The default LSA embedding is trained only on this catalogue's text. Sentence-transformers is wired in but needs the model downloaded locally.
- **App users are not yet in training.** CINEVERSE users' ratings are used at request time (content, item-CF, ALS fold-in) but are not exported into the next training run.
- **In-process rate limiting** suits a single API process; multiple replicas need Redis or proxy-level limits.
- **Email delivery** for password reset is not configured. In development the reset link is returned by the API and logged.
- **Offline evaluation** measures agreement with future ratings, not satisfaction. The tag genome is a static snapshot and may leak post-cut-off information into content features.
- **Recent releases are content-only.** Films after July 2023 come from TMDB and are recommended on content (plot, cast, keywords, genres) with a TMDB-calibrated quality score; collaborative signals start only when they get ratings.
- **Theme coverage depends on viewer tagging.** Films nobody tagged (for example *Coming to America* is tagged only weakly for Black cinema) can be missing from theme searches; the app says so in a notice.
- **Clusters overlap** (silhouette ≈ 0.16); they are neighbourhoods, not genres.

## Future development

- Scheduled retraining that includes CINEVERSE users' ratings, plus A/B testing of hybrid weights with online metrics.
- Transformer embeddings by default, and learned (LambdaMART) hybrid weights instead of hand-set ones.
- Approximate-nearest-neighbour index (FAISS/pgvector) for larger catalogues.
- Redis for rate limiting and response caching; background job queue for retraining.
- **MUSICVERSE / SPORTVERSE**: the interaction, CF, hybrid, evaluation and DNA patterns are domain-agnostic (see "Extensibility" in docs/ARCHITECTURE.md).

## Licences and attribution

- **MovieLens**: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM TiiS 5(4): 19:1–19:19. Used for research under the GroupLens licence. **Commercial use requires permission from GroupLens**, and no endorsement by the University of Minnesota is implied. The dataset is not included in this repository.
- **TMDB**: "This product uses the TMDB API but is not endorsed or certified by TMDB." Shown in the app footer. Add TMDB's official logo from their brand page before any public launch. Commercial use requires a TMDB commercial agreement.
- Fonts: Inter and Space Grotesk (SIL Open Font License) via Fontsource.

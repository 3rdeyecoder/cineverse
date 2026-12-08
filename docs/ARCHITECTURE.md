# Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline pipeline (python -m cineverse_ml.cli)"]
    ZIP[MovieLens zip] --> RAW[(data/raw<br/>read-only)]
    TMDB[TMDB API] -. enrich-tmdb .-> CACHE[(data/raw/tmdb<br/>response cache)]
    RAW --> VAL[validate + clean]
    CACHE --> VAL
    VAL --> PROC[(data/processed/&lt;dataset_version&gt;<br/>parquet + lineage.json)]
    PROC --> TRAIN[train: features, popularity, ALS,<br/>item-kNN, DNA, content index,<br/>clustering, collections]
    TRAIN --> ART[(data/artifacts/&lt;model_version&gt;<br/>bundle.joblib + model_card.json)]
    PROC --> EVAL[evaluate: temporal split,<br/>8 models incl. NCF]
    EVAL --> EXP[(data/experiments/*.json)]
  end
  subgraph Online["Online serving"]
    ART --> API[FastAPI /api/v1<br/>ModelStore in memory]
    API <--> PG[(PostgreSQL<br/>users, ratings, catalogue,<br/>model registry)]
    LOAD[scripts/load_catalog] --> PG
    ART --> LOAD
    EXP --> LOAD
    WEB[React + Vite SPA] -->|/api proxy| API
  end
```

## Principles
1. **Offline training, online scoring.** The API never fits a model. It loads one immutable bundle at start-up.
2. **One code path for serving and evaluation.** `HybridRecommender` and `SearchEngine` are the same classes the Research Lab measures.
3. **Everything versioned.** Dataset version = hash of raw files; model version = UTC timestamp + config hash. Every served recommendation list records the model version.
4. **Never invent data.** Missing metadata stays missing; estimates are labelled; synthetic data is flagged end to end.

## Request lifecycle: `GET /api/v1/recommendations`
1. `RequestContextMiddleware` assigns a request ID, adds security headers, logs latency.
2. `current_user` validates the JWT.
3. `profiles.load_profile` reads the user's ratings, likes, dislikes, favourites, watched / not-interested and watchlist from PostgreSQL and maps movie IDs to model indices.
4. `HybridRecommender.recommend` computes content, item-CF and ALS fold-in scores, blends them with cold-start weights, applies MMR and builds explanations (~100–300 ms on the 23k-film catalogue).
5. Results are serialised with movie metadata from PostgreSQL and logged to `recommendation_history`.

## Extensibility (MUSICVERSE / SPORTVERSE)
The reusable parts are domain-agnostic already:
- `models/interactions.py`, `popularity.py`, `knn.py`, `als.py`, `ncf.py`, `hybrid.py`: they only see item indices and a rating matrix.
- `evaluation/*`: any implicit or explicit interaction log.
- `features/text.py`: any text.
- The DNA idea (lexicon-grounded traits + classifier estimates + provenance) transfers to audio features or player statistics.

What is movie-specific: `data/movielens.py`, `data/tmdb.py`, `dna/lexicon.py`, the `movies*` tables and the frontend pages. A new vertical would add its own `data/` adapter, lexicon, tables (`tracks`, `players`) and pages, and reuse the rest. A shared `items` abstraction was deliberately *not* introduced yet to keep the first release concrete.

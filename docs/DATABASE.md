# Database schema (PostgreSQL 16)

Migrations: `backend/alembic/versions/`. Apply with `alembic upgrade head`. Requires the `pg_trgm` extension (created by the migration; it is a trusted extension, so the database owner can create it).

| Table | Purpose | Key constraints and indexes |
|---|---|---|
| `users` | Account, Argon2id password hash, active flag | `uq_users_email_lower` unique on `lower(email)` |
| `user_profiles` | Display name, bio, avatar hue (1:1) | PK/FK `user_id` → users ON DELETE CASCADE |
| `user_preferences` | Favourite genres (`text[]`), discovery level, onboarding flag | CHECK 0 ≤ discovery_level ≤ 1 |
| `user_sessions` | Refresh-token sessions: **SHA-256 of the token only**, family id for rotation, expiry, revocation | unique `token_hash`; index `family`, `user_id` |
| `password_reset_tokens` | Hashed single-use reset tokens with expiry | unique `token_hash` |
| `movies` | Modelled catalogue; id = MovieLens movieId; aggregates (count, mean, Bayesian rating, popularity percentile, cluster) | unique `tmdb_id`; index on `bayes_rating desc`, `year`; GIN trigram index on `search_title` |
| `genres`, `movie_genres` | Normalised genre labels and the many-to-many link | composite PK; index `genre_id` |
| `movie_metadata` | 1:1 descriptive data: overview, runtime, director, cast, keywords, community tags, genome tags, image paths, certification, TMDB votes, `metadata_source` | PK/FK `movie_id` |
| `ratings` | CINEVERSE users' star ratings | unique (`user_id`, `movie_id`); CHECK 0.5–5.0 in half steps; index (`user_id`, `created_at`), `movie_id` |
| `watchlists`, `watchlist_items` | Named lists (one default per user) and their items with notes | unique (`user_id`, `name`); unique (`watchlist_id`, `movie_id`) |
| `user_interactions` | Current state of like / dislike / watched / not_interested / favorite | unique (`user_id`, `movie_id`, `type`); CHECK on `type`; index (`user_id`, `type`) |
| `user_events` | Append-only discovery history (searches, views, saves) | index (`user_id`, `created_at`) |
| `recommendation_history` | Every served list with model version, strategy, mode, items | index (`user_id`, `created_at`) |
| `model_versions` | Registry of trained bundles (pointer to artifact path, model card JSON, active flag) | unique `version` |
| `model_experiments` | Offline evaluation records | unique `experiment_id` |

**What is deliberately not stored:** the 33.8M MovieLens research ratings (they stay in parquet for training) and model artifacts (on disk, referenced by `artifact_path`).

**Deletion.** Every user-owned table references `users.id` with `ON DELETE CASCADE`; `DELETE /api/v1/users/me` removes everything (tested in `test_account_deletion_cascades`).

## Backups
- Logical backups: `pg_dump -Fc -d cineverse > cineverse-$(date +%F).dump` nightly; restore with `pg_restore -d cineverse --clean`.
- Keep at least 7 daily and 4 weekly copies off the host; test a restore monthly.
- The catalogue tables can be rebuilt from `data/` with `scripts/load_catalog`; **user tables cannot**, so they are what the backups protect.
- Back up `data/artifacts/<active version>` and `data/processed/<version>` alongside, or keep the raw zip so they can be regenerated.

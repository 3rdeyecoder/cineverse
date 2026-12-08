# Deployment

## Local development (macOS / Linux)
Requirements: Python 3.12+, Node 20+, PostgreSQL 16 (e.g. `brew install postgresql@16`).

```bash
# 1. database
createuser cineverse --pwprompt          # use the password from backend/.env
createdb cineverse -O cineverse
# 2. backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt       # or requirements.txt if you skip NCF / tests
cp .env.example .env                       # edit JWT_SECRET; add TMDB_API_TOKEN if you have one
alembic upgrade head
# 3. data + models (≈ 1 min ingest, ≈ 5 min train on a laptop for ml-latest)
python -m cineverse_ml.cli ingest --zip ~/Downloads/ml-latest.zip
python -m cineverse_ml.cli enrich-tmdb    # optional: needs TMDB_API_TOKEN, ~20 min for 23k films, cached
python -m cineverse_ml.cli ingest --raw-dir ../data/raw/ml-latest   # re-run only if you enriched
python -m cineverse_ml.cli train
python -m cineverse_ml.cli evaluate        # optional, ~45 min with NCF; drop ",ncf" for ~10 min
python -m scripts.load_catalog
uvicorn app.main:app --reload --port 8000
# 4. frontend
cd ../frontend && npm install && npm run dev   # http://localhost:5173
```

Memory: training on `ml-latest` peaks around 4 GB; the API holds the bundle in ~1.5–2 GB per worker.

## Production (single host, Docker Compose)
```bash
cp .env.example .env    # set POSTGRES_PASSWORD, JWT_SECRET (48+ random chars), PUBLIC_URL, COOKIE_SECURE=true
mkdir -p data && cp ~/Downloads/ml-latest.zip data/
docker compose up -d db
docker compose run --rm pipeline ingest --zip /data/ml-latest.zip
docker compose run --rm pipeline train
docker compose run --rm api python -m scripts.load_catalog
docker compose up -d api web          # serves on :8080
```
Put a TLS-terminating reverse proxy (Caddy, Traefik, a cloud load balancer) in front of `web` and set `COOKIE_SECURE=true`: refresh cookies are only sent over HTTPS in production. The API refuses to start in production with a default JWT secret or insecure cookies.

### Production checklist
- Secrets only in environment variables or a secret manager; `.env` is git-ignored.
- `WEB_CONCURRENCY` = number of API workers (≈ 2 GB RAM each).
- Rate limiting is in-process; with more than one API replica, move it to Redis (or the proxy).
- Health checks: `/api/v1/health` (liveness), `/api/v1/health/ready` (DB + model).
- Logs: JSON on stdout with `request_id`; ship them to your log stack.
- Backups: see `docs/DATABASE.md`.
- Retraining: run the `pipeline` service, then `load_catalog`, then restart `api` (new bundle is picked up from `data/artifacts/CURRENT`).

### Frontend-only hosting (e.g. Vercel) + separate API
Build with `VITE_API_BASE=https://api.example.com/api/v1 npm run build`, serve `dist/`, set the API's `CORS_ORIGINS` and `FRONTEND_URL` to the site origin, and set `COOKIE_DOMAIN` so the refresh cookie is shared (both must be on the same registrable domain for SameSite=Lax cookies).

## Licensing reminders
- **MovieLens**: research use, attribution, no endorsement; **commercial use requires permission from GroupLens**.
- **TMDB**: follow the TMDB API terms, show the attribution notice (done in the footer) and add TMDB's official logo from their brand page; commercial use needs a commercial agreement.

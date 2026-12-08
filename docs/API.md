# API reference (v1)

Interactive docs: `http://localhost:8000/api/docs` (Swagger) and `/api/redoc`, generated from the code. All routes live under `/api/v1`. 🔒 = requires `Authorization: Bearer <access token>`.

| Method & path | Purpose |
|---|---|
| `GET /health`, `GET /health/ready` | Liveness; readiness (database + model loaded) |
| `GET /meta` | Model/dataset version, data mode (movielens / synthetic), metadata coverage, attribution |
| `POST /auth/register` · `POST /auth/login` | Returns `{access_token, expires_in, user}` and sets the HttpOnly `cv_refresh` cookie |
| `POST /auth/refresh` · `POST /auth/logout` | Rotate refresh token / revoke session |
| `POST /auth/password-reset/request` · `/confirm` | Reset flow (always 202 on request) |
| `POST /auth/change-password` 🔒 | |
| `GET /users/me` 🔒 · `PATCH /users/me/profile` 🔒 · `PUT /users/me/preferences` 🔒 | Account and taste preferences |
| `GET /users/me/export` 🔒 · `DELETE /users/me/history` 🔒 · `DELETE /users/me` 🔒 | Data export, history clearing, account deletion (password required) |
| `GET /movies?q&genre&decade&sort&page&page_size` | Catalogue browse and typo-tolerant title search |
| `GET /movies/genres` · `GET /movies/featured` | Genre counts; hero rotation |
| `GET /movies/{id}` | Detail incl. DNA with provenance, tags, cluster |
| `GET /movies/{id}/similar` · `GET /movies/{a}/compare/{b}` | Similar films with reasons; full pair breakdown |
| `GET /movies/{id}/why` | "Why You Might Like This Movie" (personalised when signed in) |
| `GET /movies/{id}/me` 🔒 | Your rating and interaction state |
| `PUT/DELETE /movies/{id}/rating` 🔒 | Rate in half-star steps |
| `PUT/DELETE /movies/{id}/interactions/{like|dislike|watched|not_interested|favorite}` 🔒 | |
| `GET /discover/options` · `POST /discover/search` | Natural-language discovery with refinements and interpretation |
| `GET /collections` · `GET /collections/{slug}` | Rule-based collections |
| `GET /recommendations?strategy=hybrid|content|collaborative|popular` 🔒 | Personalised recommendations with breakdown and reasons |
| `GET /recommendations/onboarding?genres=` | Well-known films across families for first ratings |
| `GET/POST /watchlist` 🔒 · `PATCH/DELETE /watchlist/{movie_id}` 🔒 | |
| `GET /dna/graph?center&genre&decade&threshold&limit&depth` | Relationship graph |
| `GET /dna/dimensions` · `GET /dna/clusters` · `GET /dna/clusters/{id}` · `GET /dna/map` | DNA model cards, families, 2-D map |
| `GET /insights/me` 🔒 | Personal analytics with data-sufficiency flags |
| `GET /research/experiments` · `GET /research/model-card` | Offline evaluation records; serving model card |

Errors are JSON: `{"detail": "...", "errors": [{"field", "message"}]}` for validation (422); 401/403/404/409/429 carry a human-readable `detail`; 500s return only a request ID.

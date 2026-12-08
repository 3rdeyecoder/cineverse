"""TMDB metadata enrichment (offline, run on a machine that can reach api.themoviedb.org).

* Auth: TMDB_API_TOKEN (v4 "API Read Access Token") from the environment, sent as a
  Bearer header.  The token never reaches the frontend.
* Rate limiting: a token bucket keeps us well under TMDB's published limits; HTTP 429
  responses honour Retry-After with exponential backoff.
* Caching: every raw API response is stored once in data/raw/tmdb/<tmdb_id>.json and
  is never re-fetched unless --refresh is passed, so re-running the pipeline is cheap
  and the raw source of truth is preserved.
* Attribution: "This product uses the TMDB API but is not endorsed or certified by TMDB."
  is shown in the app footer and README, as the TMDB terms require.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Iterable

import httpx

API_ROOT = "https://api.themoviedb.org/3"
ATTRIBUTION = "This product uses the TMDB API but is not endorsed or certified by TMDB."


class TokenBucket:
    def __init__(self, rate_per_sec: float, capacity: int):
        self.rate, self.capacity = rate_per_sec, capacity
        self.tokens, self.updated = float(capacity), time.monotonic()

    def take(self) -> None:
        while True:
            now = time.monotonic()
            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            if self.tokens >= 1:
                self.tokens -= 1
                return
            time.sleep((1 - self.tokens) / self.rate)


class TmdbClient:
    def __init__(self, token: str | None = None, cache_dir: Path | None = None, rate_per_sec: float = 20.0,
                 transport: httpx.BaseTransport | None = None):
        self.token = token or os.environ.get("TMDB_API_TOKEN")
        if not self.token:
            raise RuntimeError("TMDB_API_TOKEN is not set. Add it to backend/.env (never to frontend code).")
        self.cache_dir = cache_dir
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
        self.bucket = TokenBucket(rate_per_sec, int(rate_per_sec))
        self.http = httpx.Client(base_url=API_ROOT, timeout=20.0, transport=transport,
                                 headers={"Authorization": f"Bearer {self.token}", "Accept": "application/json"})

    def _get(self, path: str, params: dict | None = None, retries: int = 5) -> dict | None:
        delay = 1.0
        for _ in range(retries):
            self.bucket.take()
            try:
                r = self.http.get(path, params=params)
            except httpx.TransportError:
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code == 404:
                return None
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(float(r.headers.get("Retry-After", delay)))
                delay *= 2
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"TMDB request failed after {retries} attempts: {path}")

    def movie(self, tmdb_id: int, refresh: bool = False) -> dict | None:
        cache = self.cache_dir / f"{tmdb_id}.json" if self.cache_dir else None
        if cache and cache.exists() and not refresh:
            return json.loads(cache.read_text())
        data = self._get(f"/movie/{tmdb_id}", {"append_to_response": "credits,keywords,release_dates"})
        if cache and data is not None:
            cache.write_text(json.dumps(data))
        return data


def to_metadata(raw: dict) -> dict:
    """Reduce a raw TMDB movie payload to the fields CINEVERSE uses.  No invented values."""
    credits = raw.get("credits") or {}
    crew = credits.get("crew") or []
    director = next((c["name"] for c in crew if c.get("job") == "Director"), None)
    cast = [c["name"] for c in sorted(credits.get("cast") or [], key=lambda c: c.get("order", 99))[:8]]
    kw = [k["name"] for k in (raw.get("keywords") or {}).get("keywords", [])]
    cert = None
    for country in (raw.get("release_dates") or {}).get("results", []):
        if country.get("iso_3166_1") == "US":
            cert = next((d["certification"] for d in country.get("release_dates", []) if d.get("certification")), None)
    return {
        "overview": raw.get("overview") or None,
        "runtime": raw.get("runtime") or None,
        "director": director,
        "cast": cast,
        "keywords": kw,
        "poster_path": raw.get("poster_path"),
        "backdrop_path": raw.get("backdrop_path"),
        "original_language": raw.get("original_language"),
        "vote_average": raw.get("vote_average"),
        "vote_count": raw.get("vote_count"),
        "certification": cert,
        "source": "tmdb",
    }


def enrich(links: Iterable[tuple[int, int]], cache_dir: Path, refresh: bool = False,
           client: TmdbClient | None = None, progress_every: int = 250) -> dict[str, dict]:
    """links: (movieLens movie_id, tmdb_id).  Returns {movie_id: metadata}."""
    client = client or TmdbClient(cache_dir=cache_dir)
    out: dict[str, dict] = {}
    for i, (mid, tid) in enumerate(links, 1):
        raw = client.movie(int(tid), refresh=refresh)
        if raw:
            out[str(int(mid))] = to_metadata(raw)
        if progress_every and i % progress_every == 0:
            print(f"  TMDB: {i} movies processed")
    return out


def load_cached(link_pairs: Iterable[tuple[int, int]], cache_dir: Path) -> dict[str, dict]:
    """Use whatever TMDB responses are already cached (no network)."""
    out = {}
    for mid, tid in link_pairs:
        p = cache_dir / f"{int(tid)}.json"
        if p.exists():
            out[str(int(mid))] = to_metadata(json.loads(p.read_text()))
    return out

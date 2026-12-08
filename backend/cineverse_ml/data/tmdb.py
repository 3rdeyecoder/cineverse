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
import re
import time
import unicodedata
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable

import httpx

API_ROOT = "https://api.themoviedb.org/3"
ATTRIBUTION = "This product uses the TMDB API but is not endorsed or certified by TMDB."
APPEND = "credits,keywords,release_dates,translations"
RESOLVED_FILE = "resolved.json"      # MovieLens movieId -> how its TMDB record was found
RECENT_FILE = "recent.json"          # TMDB ids of recent releases (post-MovieLens) to add as content-only films

# TMDB genre names -> MovieLens genre labels (TMDB "History" and "TV Movie" have no MovieLens equivalent)
TMDB_TO_MOVIELENS_GENRE = {
    "Action": "Action", "Adventure": "Adventure", "Animation": "Animation", "Comedy": "Comedy", "Crime": "Crime",
    "Documentary": "Documentary", "Drama": "Drama", "Family": "Children", "Fantasy": "Fantasy", "Horror": "Horror",
    "Music": "Musical", "Mystery": "Mystery", "Romance": "Romance", "Science Fiction": "Sci-Fi",
    "Thriller": "Thriller", "War": "War", "Western": "Western",
}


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
        data = self._get(f"/movie/{tmdb_id}", {"append_to_response": APPEND})
        if cache and data is not None:
            cache.write_text(json.dumps(data))
        return data

    def find_by_imdb(self, imdb_id: str) -> int | None:
        imdb = str(imdb_id).strip()
        if not imdb or imdb.lower() == "nan":
            return None
        if not imdb.startswith("tt"):
            if not imdb.isdigit():
                return None
            imdb = f"tt{int(imdb):07d}"
        data = self._get(f"/find/{imdb}", {"external_source": "imdb_id"}) or {}
        res = data.get("movie_results") or []
        return int(res[0]["id"]) if res else None

    def search(self, title: str, year: int | None) -> int | None:
        """Best title match within +-1 year; ties broken by vote count.  Returns None unless the title matches."""
        params = {"query": title, "include_adult": "false"}
        if year:
            params["year"] = str(year)
        data = self._get("/search/movie", params) or {}
        want = _norm_title(title)
        best = None
        for r in data.get("results") or []:
            names = {_norm_title(r.get("title", "")), _norm_title(r.get("original_title", ""))}
            ry = int(r["release_date"][:4]) if (r.get("release_date") or "")[:4].isdigit() else None
            if want not in names or (year and ry and abs(ry - year) > 1):
                continue
            if best is None or (r.get("vote_count") or 0) > (best.get("vote_count") or 0):
                best = r
        return int(best["id"]) if best else None

    def discover_recent(self, since: date, until: date, min_votes: int, max_films: int) -> list[int]:
        """Well-known films released in [since, until], most-voted first."""
        ids: list[int] = []
        page = 1
        while len(ids) < max_films and page <= 500:
            data = self._get("/discover/movie", {
                "primary_release_date.gte": since.isoformat(), "primary_release_date.lte": until.isoformat(),
                "sort_by": "vote_count.desc", "vote_count.gte": str(min_votes), "include_adult": "false",
                "include_video": "false", "page": str(page)}) or {}
            results = data.get("results") or []
            ids += [int(r["id"]) for r in results if r.get("id")]
            if page >= int(data.get("total_pages") or 0) or not results:
                break
            page += 1
        return list(dict.fromkeys(ids))[:max_films]


def _norm_title(t: str) -> str:
    t = unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode().lower()
    t = re.sub(r"^(the|a|an) ", "", t)
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def english_overview(raw: dict) -> str | None:
    if raw.get("overview"):
        return raw["overview"]
    for tr in (raw.get("translations") or {}).get("translations", []):
        if tr.get("iso_639_1") == "en" and (tr.get("data") or {}).get("overview"):
            return tr["data"]["overview"]
    return None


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
    rd = raw.get("release_date") or ""
    return {
        "tmdb_id": raw.get("id"),
        "title": raw.get("title"),
        "year": int(rd[:4]) if rd[:4].isdigit() else None,
        "imdb_id": raw.get("imdb_id"),
        "genres": [TMDB_TO_MOVIELENS_GENRE[g["name"]] for g in raw.get("genres") or []
                   if g.get("name") in TMDB_TO_MOVIELENS_GENRE],
        "overview": english_overview(raw),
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


def enrich(rows: Iterable[dict], cache_dir: Path, refresh: bool = False, client: TmdbClient | None = None,
           progress_every: int = 250) -> dict:
    """rows: dicts with movie_id, tmdb_id, imdb_id, title, year (MovieLens).

    Resolution order per film: the MovieLens link's TMDB id -> TMDB /find by IMDb id -> TMDB title+year search.
    Results (including "not found") are recorded in resolved.json so re-runs skip settled films.
    Returns a coverage report."""
    client = client or TmdbClient(cache_dir=cache_dir)
    path = cache_dir / RESOLVED_FILE
    resolved: dict = json.loads(path.read_text()) if path.exists() else {}
    report = {"films": 0, "via_link": 0, "via_imdb": 0, "via_search": 0, "not_found": 0, "no_english_overview": 0,
              "skipped_already_resolved": 0}
    rows = list(rows)
    for i, r in enumerate(rows, 1):
        report["films"] += 1
        key = str(int(r["movie_id"]))
        prev = resolved.get(key)
        if prev and not refresh and prev.get("method") != "not_found":
            report["skipped_already_resolved"] += 1
            raw = client.movie(int(prev["tmdb_id"]))
            report[f"via_{prev['method']}"] += 1
        else:
            raw, method = None, None
            tid = r.get("tmdb_id")
            if tid is not None and str(tid) not in ("", "nan", "<NA>"):
                raw, method = client.movie(int(tid), refresh=refresh), "link"
            if raw is None:
                found = client.find_by_imdb(r.get("imdb_id")) if r.get("imdb_id") else None
                method = "imdb" if found else None
                if found is None and r.get("title"):
                    found = client.search(str(r["title"]), int(r["year"]) if r.get("year") else None)
                    method = "search" if found else None
                raw = client.movie(found, refresh=refresh) if found else None
            if raw is None:
                resolved[key] = {"tmdb_id": None, "method": "not_found",
                                 "checked": datetime.now(timezone.utc).date().isoformat()}
                report["not_found"] += 1
            else:
                resolved[key] = {"tmdb_id": int(raw["id"]), "method": method}
                report[f"via_{method}"] += 1
        if raw is not None and not english_overview(raw):
            report["no_english_overview"] += 1
        if progress_every and i % progress_every == 0:
            path.write_text(json.dumps(resolved))
            print(f"  TMDB: {i}/{len(rows)} films")
    path.write_text(json.dumps(resolved))
    return report


def fetch_recent(cache_dir: Path, since: date, until: date | None = None, min_votes: int = 150,
                 max_films: int = 3000, client: TmdbClient | None = None, refresh: bool = False) -> dict:
    """Discover and cache recent releases that MovieLens does not cover yet."""
    client = client or TmdbClient(cache_dir=cache_dir)
    until = until or datetime.now(timezone.utc).date()
    ids = client.discover_recent(since, until, min_votes, max_films)
    kept = []
    for i, tid in enumerate(ids, 1):
        if client.movie(tid, refresh=refresh) is not None:
            kept.append(tid)
        if i % 250 == 0:
            print(f"  TMDB recent releases: {i}/{len(ids)}")
    info = {"since": since.isoformat(), "until": until.isoformat(), "min_votes": min_votes,
            "fetched_at": datetime.now(timezone.utc).isoformat(), "tmdb_ids": kept}
    (cache_dir / RECENT_FILE).write_text(json.dumps(info))
    return {"recent_films": len(kept), "since": info["since"], "until": info["until"]}


def load_cached(rows: Iterable[tuple], cache_dir: Path) -> tuple[dict[str, dict], list[dict]]:
    """Offline: (MovieLens metadata by movie_id, TMDB-only recent films).  Uses resolved.json when present.
    rows: (movie_id, tmdb_id) pairs from links.csv."""
    resolved_path = cache_dir / RESOLVED_FILE
    resolved = json.loads(resolved_path.read_text()) if resolved_path.exists() else {}
    out: dict[str, dict] = {}
    for mid, tid in rows:
        key = str(int(mid))
        r = resolved.get(key)
        use = r["tmdb_id"] if r and r.get("tmdb_id") else (tid if r is None else None)
        if use is None or str(use) in ("", "nan", "<NA>"):
            continue
        p = cache_dir / f"{int(use)}.json"
        if p.exists():
            out[key] = to_metadata(json.loads(p.read_text()))
    for key, r in resolved.items():                     # films with no links.csv entry but found by IMDb/search
        if key not in out and r.get("tmdb_id") and (cache_dir / f"{int(r['tmdb_id'])}.json").exists():
            out[key] = to_metadata(json.loads((cache_dir / f"{int(r['tmdb_id'])}.json").read_text()))
    recent: list[dict] = []
    rp = cache_dir / RECENT_FILE
    if rp.exists():
        for tid in json.loads(rp.read_text()).get("tmdb_ids", []):
            p = cache_dir / f"{int(tid)}.json"
            if p.exists():
                recent.append(to_metadata(json.loads(p.read_text())))
    return out, recent

"""TMDB enrichment (mocked HTTP) and recent releases as content-only films."""
from __future__ import annotations

import json
from datetime import date

import httpx
import numpy as np
import pandas as pd
import pytest

from cineverse_ml.data import tmdb as T
from cineverse_ml.data.movielens import TMDB_ONLY_ID_OFFSET, add_recent_films


def _movie(tid, title, year, overview="A film.", genres=("Drama",), votes=500, avg=7.2, translations=None, kw=()):
    return {"id": tid, "title": title, "release_date": f"{year}-07-21", "overview": overview, "imdb_id": f"tt{tid:07d}",
            "genres": [{"name": g} for g in genres], "runtime": 120, "vote_average": avg, "vote_count": votes,
            "poster_path": f"/p{tid}.jpg", "backdrop_path": None, "original_language": "en",
            "credits": {"cast": [{"name": "Actor A", "order": 0}], "crew": [{"job": "Director", "name": "Dir D"}]},
            "keywords": {"keywords": [{"name": k} for k in kw]},
            "release_dates": {"results": []},
            "translations": {"translations": translations or []}}


MOVIES = {
    100: _movie(100, "Linked Film", 1999),
    200: _movie(200, "Found By Imdb", 2001),
    300: _movie(300, "Searchable Title", 2005),
    400: _movie(400, "No English", 2010, overview="", translations=[
        {"iso_639_1": "fr", "data": {"overview": "Un film."}}, {"iso_639_1": "en", "data": {"overview": "An English one."}}]),
    872585: _movie(872585, "Oppenheimer", 2023, genres=("Drama", "History"), votes=9000, avg=8.1,
                   kw=("atomic bomb", "based on true story")),
    900001: _movie(900001, "Brand New Comedy", 2025, genres=("Comedy", "Family"), votes=300, avg=6.4),
}


def handler(request: httpx.Request) -> httpx.Response:
    path, q = request.url.path, request.url.params
    if path.startswith("/3/movie/"):
        tid = int(path.split("/")[3])
        return httpx.Response(200, json=MOVIES[tid]) if tid in MOVIES else httpx.Response(404, json={})
    if path == "/3/find/tt0000222":
        return httpx.Response(200, json={"movie_results": [{"id": 200}]})
    if path.startswith("/3/find/"):
        return httpx.Response(200, json={"movie_results": []})
    if path == "/3/search/movie":
        if q.get("query") == "Searchable Title":
            return httpx.Response(200, json={"results": [
                {"id": 999, "title": "Searchable Title", "release_date": "1980-01-01", "vote_count": 9999},  # wrong year
                {"id": 300, "title": "Searchable Title", "release_date": "2005-03-01", "vote_count": 50}]})
        return httpx.Response(200, json={"results": []})
    if path == "/3/discover/movie":
        page = int(q.get("page"))
        data = {1: [872585, 900001], 2: [900001, 777777]}.get(page, [])     # duplicate + a 404 id
        return httpx.Response(200, json={"results": [{"id": i} for i in data], "total_pages": 2})
    return httpx.Response(500)


@pytest.fixture()
def client(tmp_path):
    return T.TmdbClient(token="test", cache_dir=tmp_path, rate_per_sec=1000, transport=httpx.MockTransport(handler))


def test_enrich_resolves_by_link_imdb_and_search(client, tmp_path):
    rows = [{"movie_id": 1, "tmdb_id": 100, "imdb_id": None, "title": "Linked Film", "year": 1999},
            {"movie_id": 2, "tmdb_id": 55555, "imdb_id": "0000222", "title": "Found By Imdb", "year": 2001},  # stale link
            {"movie_id": 3, "tmdb_id": None, "imdb_id": None, "title": "Searchable Title", "year": 2005},
            {"movie_id": 4, "tmdb_id": 400, "imdb_id": None, "title": "No English", "year": 2010},
            {"movie_id": 5, "tmdb_id": 31337, "imdb_id": "0031337", "title": "Ghost Film", "year": 1990}]
    rep = T.enrich(rows, tmp_path, client=client, progress_every=0)
    assert (rep["via_link"], rep["via_imdb"], rep["via_search"], rep["not_found"]) == (2, 1, 1, 1)
    resolved = json.loads((tmp_path / T.RESOLVED_FILE).read_text())
    assert resolved["2"] == {"tmdb_id": 200, "method": "imdb"}
    assert resolved["3"]["tmdb_id"] == 300                       # year filter rejected the 1980 namesake
    assert resolved["5"]["method"] == "not_found"
    meta, recent = T.load_cached([(1, 100), (2, 55555), (3, None), (4, 400), (5, 31337)], tmp_path)
    assert set(meta) == {"1", "2", "3", "4"} and recent == []
    assert meta["4"]["overview"] == "An English one."           # English translation used when overview is empty
    assert meta["1"]["genres"] == ["Drama"] and meta["1"]["director"] == "Dir D"


def test_rerun_skips_resolved_films(client, tmp_path):
    rows = [{"movie_id": 1, "tmdb_id": 100, "imdb_id": None, "title": "Linked Film", "year": 1999}]
    T.enrich(rows, tmp_path, client=client, progress_every=0)
    rep = T.enrich(rows, tmp_path, client=client, progress_every=0)
    assert rep["skipped_already_resolved"] == 1 and rep["via_link"] == 1


def test_recent_releases_are_deduplicated_and_cached(client, tmp_path):
    rep = T.fetch_recent(tmp_path, date(2023, 1, 1), date(2026, 12, 1), 150, 100, client=client)
    assert rep["recent_films"] == 2                               # 777777 is a 404, 900001 listed twice
    _, recent = T.load_cached([], tmp_path)
    assert {m["title"] for m in recent} == {"Oppenheimer", "Brand New Comedy"}
    opp = next(m for m in recent if m["title"] == "Oppenheimer")
    assert opp["genres"] == ["Drama"] and opp["year"] == 2023        # TMDB "History" has no MovieLens genre
    comedy = next(m for m in recent if m["title"] == "Brand New Comedy")
    assert comedy["genres"] == ["Comedy", "Children"]


def test_add_recent_films_matches_existing_and_appends_new():
    movies = pd.DataFrame({"movie_id": [1, 287699], "title": ["Old", "Oppenheimer"], "year": [1990, 2023],
                           "genres": [["Drama"], ["Drama"]], "tmdb_id": pd.array([11, 872585], dtype="Int64"),
                           "imdb_id": ["1", "2"]})
    recent = [T.to_metadata(MOVIES[872585]), T.to_metadata(MOVIES[900001])]
    out, stats = add_recent_films(movies, recent)
    assert stats == {"recent_films": 2, "matched_movielens": 1, "added_tmdb_only": 1}
    assert bool(out.loc[out["movie_id"] == 287699, "force_include"].iat[0])     # MovieLens row kept, not duplicated
    new = out[out["catalog_source"] == "tmdb"].iloc[0]
    assert new["movie_id"] == TMDB_ONLY_ID_OFFSET + 900001 and new["metadata_source"] == "tmdb"


# ------------------------------------------------------------------ end to end on the synthetic dataset
@pytest.fixture(scope="module")
def recent_bundle(cfg, tmp_path_factory):
    import os
    from cineverse_ml.data.movielens import build_processed
    from cineverse_ml.data.synthetic import generate
    from cineverse_ml.train import train
    root = tmp_path_factory.mktemp("recent")
    os.environ["CINEVERSE_DATA_DIR"], old = str(root), os.environ.get("CINEVERSE_DATA_DIR")
    try:
        raw = generate(root / "raw" / "synthetic-v1", n_movies=300, n_users=200, seed=5)
        meta = json.loads((raw / "synthetic_metadata.json").read_text())
        recent = [T.to_metadata(_movie(910000 + k, f"Quantum Heist {k}", 2024, genres=("Science Fiction", "Thriller"),
                                       overview="A crew of thieves plans a heist across time loops and parallel "
                                                "worlds in a mind-bending race.", votes=400 + 100 * k, avg=7.5 - k / 10,
                                       kw=("time travel", "heist")))
                  for k in range(3)]
        pdir = build_processed(raw, root / "processed", cfg, meta, synthetic=True, recent=recent)
        return train(pdir, cfg, out_root=root / "artifacts", save=False, verbose=False)
    finally:
        os.environ["CINEVERSE_DATA_DIR"] = old


def test_recent_films_join_the_catalogue_as_content_only(recent_bundle):
    c = recent_bundle.catalog
    new = c[c["catalog_source"] == "tmdb"]
    assert len(new) == 3 and new["content_only"].all()
    assert (new["quality_source"] == "tmdb").all()
    assert new["bayes_rating"].between(0.5, 5).all()
    assert recent_bundle.model_card["content_only_films"] == 3
    rows = new.index.to_numpy()
    assert (recent_bundle.dna.provenance[rows] != 1).all()        # no classifier estimates for content-only films
    assert (recent_bundle.clusters["cluster_of"][rows] == -1).all()
    col = next(x for x in recent_bundle.collections if x["slug"] == "recent-releases")
    assert set(col["items"]) == set(rows.tolist())


def test_recent_films_are_searchable_and_recommendable(recent_bundle):
    from cineverse_ml.models.hybrid import UserProfile
    c = recent_bundle.catalog
    rows = set(c.index[c["catalog_source"] == "tmdb"].tolist())
    res = recent_bundle.search_engine().search("a heist with time loops", k=10)
    assert rows & {r["index"] for r in res["results"]}
    # a user who loves one recent film gets the others through content similarity
    one = min(rows)
    out = recent_bundle.recommender().recommend(UserProfile(ratings={one: 5.0}), 10, "content", diversify=False)
    got = {it["index"] for it in out["items"]}
    assert (rows - {one}) <= got
    assert one not in got

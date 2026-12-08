"""API, authentication, authorisation and database tests (real PostgreSQL)."""
from __future__ import annotations

import pytest
from sqlalchemy import func, select, text

API = "/api/v1"


def _movie_ids(client, n=5):
    r = client.get(f"{API}/movies", params={"sort": "popular", "page_size": n})
    assert r.status_code == 200
    return [m["id"] for m in r.json()["items"]]


# ------------------------------------------------------------------ meta
def test_health_and_meta(client):
    assert client.get(f"{API}/health").json() == {"status": "ok"}
    ready = client.get(f"{API}/health/ready")
    assert ready.status_code == 200 and ready.json()["database"] and ready.json()["models"]
    meta = client.get(f"{API}/meta").json()
    assert meta["data_mode"] == "synthetic" and meta["catalog_size"] > 100
    assert "TMDB" in meta["attribution"]["tmdb"]


def test_security_headers_and_request_id(client):
    r = client.get(f"{API}/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert len(r.headers["x-request-id"]) >= 8


# ------------------------------------------------------------------ auth
def test_register_login_refresh_logout(client):
    r = client.post(f"{API}/auth/register", json={"email": "Flow@Example.com", "password": "Abcdefgh12",
                                                  "display_name": "Flow"})
    assert r.status_code == 201
    assert r.json()["user"]["email"] == "flow@example.com"
    assert "cv_refresh" in r.cookies or "cv_refresh" in client.cookies
    # duplicate, case-insensitive
    dup = client.post(f"{API}/auth/register", json={"email": "flow@EXAMPLE.com", "password": "Abcdefgh12",
                                                    "display_name": "x"})
    assert dup.status_code == 409
    bad = client.post(f"{API}/auth/login", json={"email": "flow@example.com", "password": "wrong-Password1"})
    assert bad.status_code == 401 and bad.json()["detail"] == "Incorrect email or password"
    nouser = client.post(f"{API}/auth/login", json={"email": "nobody@example.com", "password": "wrong-Password1"})
    assert nouser.json()["detail"] == bad.json()["detail"]          # no account enumeration
    ok = client.post(f"{API}/auth/login", json={"email": "flow@example.com", "password": "Abcdefgh12"})
    assert ok.status_code == 200
    old_cookie = client.cookies.get("cv_refresh")
    ref = client.post(f"{API}/auth/refresh")
    assert ref.status_code == 200 and ref.json()["access_token"]
    assert client.cookies.get("cv_refresh") != old_cookie            # rotated
    out = client.post(f"{API}/auth/logout")
    assert out.status_code == 204
    client.cookies.clear()
    assert client.post(f"{API}/auth/refresh").status_code == 401


def test_refresh_token_reuse_revokes_family(client):
    r = client.post(f"{API}/auth/register", json={"email": "reuse@example.com", "password": "Abcdefgh12",
                                                  "display_name": "R"})
    first = r.cookies["cv_refresh"]
    client.cookies.clear()

    def refresh(tok):
        client.cookies.clear()
        res = client.post(f"{API}/auth/refresh", headers={"cookie": f"cv_refresh={tok}"})
        client.cookies.clear()
        return res

    r1 = refresh(first)
    assert r1.status_code == 200
    # within the grace window a just-rotated token still works (browser lost the response)
    assert refresh(first).status_code == 200
    second = r1.cookies["cv_refresh"]
    from app.db.session import get_sessionmaker
    with get_sessionmaker()() as db:                                  # age the rotation past the grace window
        db.execute(text("update user_sessions set rotated_at = rotated_at - interval '5 minutes', "
                        "revoked_at = revoked_at - interval '5 minutes' where rotated_at is not null"))
        db.commit()
    assert refresh(first).status_code == 401                         # late replay of a rotated token
    assert refresh(second).status_code == 401                        # whole family revoked


@pytest.mark.parametrize("pw,ok", [("short1A", False), ("alllowercase1", False), ("NoDigitsHere", False),
                                   ("GoodPassw0rd", True)])
def test_password_policy(client, pw, ok):
    r = client.post(f"{API}/auth/register", json={"email": f"pw{abs(hash(pw))}@example.com", "password": pw,
                                                  "display_name": "P"})
    assert (r.status_code == 201) is ok
    if not ok:
        assert r.status_code == 422 and r.json()["errors"][0]["field"] == "password"


def test_passwords_are_hashed(client, database):
    client.post(f"{API}/auth/register", json={"email": "hash@example.com", "password": "Abcdefgh12",
                                              "display_name": "H"})
    from app.db.session import get_sessionmaker
    with get_sessionmaker()() as db:
        h = db.execute(text("select password_hash from users where email='hash@example.com'")).scalar()
    assert h.startswith("$argon2id$") and "Abcdefgh12" not in h


def test_password_reset_flow(client):
    client.post(f"{API}/auth/register", json={"email": "reset@example.com", "password": "Abcdefgh12",
                                              "display_name": "R"})
    r = client.post(f"{API}/auth/password-reset/request", json={"email": "reset@example.com"})
    assert r.status_code == 202
    token = r.json()["dev_reset_url"].split("token=")[1]
    unknown = client.post(f"{API}/auth/password-reset/request", json={"email": "ghost@example.com"})
    assert unknown.status_code == 202 and "dev_reset_url" not in unknown.json()
    assert client.post(f"{API}/auth/password-reset/confirm", json={"token": token, "new_password": "NewPassw0rd!"}).status_code == 204
    assert client.post(f"{API}/auth/password-reset/confirm", json={"token": token, "new_password": "NewPassw0rd!"}).status_code == 400
    assert client.post(f"{API}/auth/login", json={"email": "reset@example.com", "password": "NewPassw0rd!"}).status_code == 200


def test_protected_endpoints_require_auth(client):
    client.headers.pop("Authorization", None)
    for method, path in [("get", "/users/me"), ("get", "/recommendations"), ("get", "/watchlist"),
                         ("get", "/insights/me"), ("put", "/movies/1/rating"), ("get", "/users/me/export")]:
        r = getattr(client, method)(f"{API}{path}", **({"json": {"rating": 4}} if method == "put" else {}))
        assert r.status_code == 401, path
    client.headers["Authorization"] = "Bearer not-a-real-token"
    assert client.get(f"{API}/users/me").status_code == 401


def test_users_only_see_their_own_data(client):
    c = client
    c.post(f"{API}/auth/register", json={"email": "alice@example.com", "password": "Abcdefgh12", "display_name": "A"})
    tok_a = c.post(f"{API}/auth/login", json={"email": "alice@example.com", "password": "Abcdefgh12"}).json()["access_token"]
    c.post(f"{API}/auth/register", json={"email": "bob@example.com", "password": "Abcdefgh12", "display_name": "B"})
    tok_b = c.post(f"{API}/auth/login", json={"email": "bob@example.com", "password": "Abcdefgh12"}).json()["access_token"]
    mid = _movie_ids(c, 1)[0]
    c.put(f"{API}/movies/{mid}/rating", json={"rating": 5}, headers={"Authorization": f"Bearer {tok_a}"})
    c.post(f"{API}/watchlist", json={"movie_id": mid}, headers={"Authorization": f"Bearer {tok_a}"})
    b_state = c.get(f"{API}/movies/{mid}/me", headers={"Authorization": f"Bearer {tok_b}"}).json()
    assert b_state["rating"] is None and not b_state["in_watchlist"]
    assert c.get(f"{API}/watchlist", headers={"Authorization": f"Bearer {tok_b}"}).json()["total"] == 0
    assert c.get(f"{API}/users/me/export", headers={"Authorization": f"Bearer {tok_b}"}).json()["ratings"] == []


def test_auth_rate_limit(client):
    hdr = {"x-test-rate-limit": "1"}
    codes = [client.post(f"{API}/auth/login", json={"email": "x@example.com", "password": "Abcdefgh12"},
                         headers=hdr).status_code for _ in range(12)]
    assert 429 in codes and codes[0] == 401


# ------------------------------------------------------------------ catalogue
def test_movie_list_search_and_filters(client):
    r = client.get(f"{API}/movies", params={"page_size": 5})
    body = r.json()
    assert body["total"] > 100 and len(body["items"]) == 5
    title = body["items"][0]["title"]
    s = client.get(f"{API}/movies", params={"q": title[:-2].lower(), "sort": "relevance"}).json()
    assert s["items"][0]["title"] == title
    g = client.get(f"{API}/movies", params={"genre": "Comedy", "page_size": 20}).json()
    assert all("Comedy" in m["genres"] for m in g["items"])
    d = client.get(f"{API}/movies", params={"decade": 1990, "page_size": 20}).json()
    assert all(1990 <= m["year"] < 2000 for m in d["items"])
    assert client.get(f"{API}/movies", params={"page_size": 1000}).status_code == 422


def test_movie_detail_similar_why_and_404(client):
    mid = _movie_ids(client, 1)[0]
    d = client.get(f"{API}/movies/{mid}").json()
    assert d["id"] == mid and len(d["dna"]) == 9 and d["metadata_source"] == "synthetic"
    assert {x["provenance"] for x in d["dna"]} <= {"observed", "estimated", "none"}
    sim = client.get(f"{API}/movies/{mid}/similar").json()
    assert sim["items"] and all(0 <= s["similarity"] <= 1 for s in sim["items"])
    assert mid not in [s["id"] for s in sim["items"]]
    why = client.get(f"{API}/movies/{mid}/why").json()
    assert why["personalized"] is False and any(r["type"] == "community" for r in why["reasons"])
    assert client.get(f"{API}/movies/999999").status_code == 404


def test_featured_and_collections(client):
    assert client.get(f"{API}/movies/featured").status_code == 200
    cols = client.get(f"{API}/collections").json()
    assert {c["slug"] for c in cols} >= {"hidden-gems", "mind-bending", "community-acclaimed"}
    for c in cols:
        assert c["rule"]
    one = client.get(f"{API}/collections/community-acclaimed").json()
    ratings = [m["bayes_rating"] for m in one["items"]]
    assert ratings == sorted(ratings, reverse=True)
    assert client.get(f"{API}/collections/nope").status_code == 404


def test_natural_language_search(client):
    r = client.post(f"{API}/discover/search", json={"query": "a funny romantic comedy from the 2000s"})
    body = r.json()
    assert r.status_code == 200 and body["items"]
    assert "Comedy" in body["interpretation"]["genres"]
    assert body["interpretation"]["year_min"] == 2000
    assert all(2000 <= m["year"] <= 2009 for m in body["items"])
    assert all(m["reasons"] for m in body["items"])
    refined = client.post(f"{API}/discover/search", json={"query": "a funny romantic comedy from the 2000s",
                                                          "refinements": ["more_emotional"]}).json()
    assert refined["interpretation"]["refinements"] == ["More emotional"]
    assert client.post(f"{API}/discover/search", json={"query": "x"}).status_code == 422


def test_dna_endpoints(client):
    mid = _movie_ids(client, 1)[0]
    g = client.get(f"{API}/dna/graph", params={"center": mid, "threshold": 0.2}).json()
    ids = {n["id"] for n in g["nodes"]}
    assert mid in ids and all(e["source"] in ids and e["target"] in ids for e in g["edges"])
    assert all(e["similarity"] >= 0.2 for e in g["edges"])
    flt = client.get(f"{API}/dna/graph", params={"genre": "Horror", "limit": 30}).json()
    assert all("Horror" in n["genres"] for n in flt["nodes"])
    cl = client.get(f"{API}/dna/clusters").json()
    assert cl["clusters"] and "silhouette" in cl["metrics"]["comparison"]["kmeans"]
    assert client.get(f"{API}/dna/clusters/{cl['clusters'][0]['id']}").json()["items"]
    assert len(client.get(f"{API}/dna/dimensions").json()["dimensions"]) == 9
    assert client.get(f"{API}/dna/map", params={"points": 100}).json()["points"]


# ------------------------------------------------------------------ user journey pieces
def test_rating_validation_and_state(user):
    c, _, _ = user
    mid = _movie_ids(c, 1)[0]
    assert c.put(f"{API}/movies/{mid}/rating", json={"rating": 3.3}).status_code == 422
    assert c.put(f"{API}/movies/{mid}/rating", json={"rating": 6}).status_code == 422
    s = c.put(f"{API}/movies/{mid}/rating", json={"rating": 4.5}).json()
    assert s["rating"] == 4.5 and s["watched"]
    s = c.put(f"{API}/movies/{mid}/rating", json={"rating": 3.0}).json()
    assert s["rating"] == 3.0                                           # upsert, not duplicate
    s = c.put(f"{API}/movies/{mid}/interactions/like").json()
    assert s["liked"]
    s = c.put(f"{API}/movies/{mid}/interactions/dislike").json()
    assert s["disliked"] and not s["liked"]                             # mutually exclusive
    assert c.put(f"{API}/movies/{mid}/interactions/bogus").status_code == 422
    assert c.delete(f"{API}/movies/{mid}/rating").json()["rating"] is None


def test_watchlist_crud(user):
    c, _, _ = user
    a, b = _movie_ids(c, 2)
    assert c.post(f"{API}/watchlist", json={"movie_id": a}).status_code == 201
    assert c.post(f"{API}/watchlist", json={"movie_id": a}).status_code == 201   # idempotent
    c.post(f"{API}/watchlist", json={"movie_id": b})
    assert c.get(f"{API}/watchlist").json()["total"] == 2
    assert c.patch(f"{API}/watchlist/{a}", json={"note": "with friends"}).json()["note"] == "with friends"
    assert c.delete(f"{API}/watchlist/{a}").status_code == 204
    assert [m["id"] for m in c.get(f"{API}/watchlist").json()["items"]] == [b]
    assert c.post(f"{API}/watchlist", json={"movie_id": 99999999}).status_code == 404


def test_recommendations_cold_start_then_personalised(user):
    c, _, _ = user
    cold = c.get(f"{API}/recommendations").json()
    assert cold["mode"] == "cold_start_popular" and len(cold["items"]) == 20
    c.put(f"{API}/users/me/preferences", json={"favorite_genres": ["Horror"], "discovery_level": 0.5})
    assert c.get(f"{API}/recommendations").json()["mode"] == "cold_start_genres"
    ids = _movie_ids(c, 8)
    for i in ids:
        c.put(f"{API}/movies/{i}/rating", json={"rating": 4.5})
    rec = c.get(f"{API}/recommendations").json()
    assert rec["mode"] == "personalized"
    got = [m["id"] for m in rec["items"]]
    assert not set(got) & set(ids)
    assert all(m["reasons"] for m in rec["items"])
    for m in rec["items"]:
        for r in m["reasons"]:
            if "evidence_movie_id" in r:
                assert r["evidence_movie_id"] in ids
    nope = got[0]
    c.put(f"{API}/movies/{nope}/interactions/not_interested")
    assert nope not in [m["id"] for m in c.get(f"{API}/recommendations").json()["items"]]
    for strat in ("content", "collaborative", "popular"):
        assert c.get(f"{API}/recommendations", params={"strategy": strat}).status_code == 200
    assert c.get(f"{API}/recommendations", params={"strategy": "magic"}).status_code == 422
    why = c.get(f"{API}/movies/{got[1]}/why").json()
    assert why["personalized"]


def test_insights_require_enough_data(user):
    c, _, _ = user
    ins = c.get(f"{API}/insights/me").json()
    assert ins["n_ratings"] == 0 and not ins["summary"]["available"] and not ins["genres"]["available"]
    assert "Rate at least" in ins["genres"]["reason"]
    for i, mid in enumerate(_movie_ids(c, 10)):
        c.put(f"{API}/movies/{mid}/rating", json={"rating": [5, 4.5, 4, 3, 2][i % 5]})
    ins = c.get(f"{API}/insights/me").json()
    assert ins["summary"]["available"] and ins["genres"]["available"] and ins["timeline"]["available"]
    assert ins["summary"]["average_rating"] == pytest.approx(3.7)
    assert sum(b["count"] for b in ins["distribution"]["bins"]) == 10


def test_profile_preferences_validation(user):
    c, me, _ = user
    r = c.patch(f"{API}/users/me/profile", json={"display_name": "  New Name ", "bio": "hi"})
    assert r.json()["display_name"] == "New Name"
    assert c.put(f"{API}/users/me/preferences", json={"favorite_genres": ["Nope"]}).status_code == 422


def test_account_deletion_cascades(user, database):
    c, me, pw = user
    mid = _movie_ids(c, 1)[0]
    c.put(f"{API}/movies/{mid}/rating", json={"rating": 4})
    c.post(f"{API}/watchlist", json={"movie_id": mid})
    c.get(f"{API}/recommendations")
    assert c.request("DELETE", f"{API}/users/me", json={"password": "wrong"}).status_code == 400
    assert c.request("DELETE", f"{API}/users/me", json={"password": pw}).status_code == 204
    from app.db.session import get_sessionmaker
    from app.db.models import Rating, RecommendationHistory, UserSession, Watchlist
    with get_sessionmaker()() as db:
        for model in (Rating, Watchlist, RecommendationHistory, UserSession):
            assert db.scalar(select(func.count()).select_from(model).where(model.user_id == me["id"])) == 0
    assert c.get(f"{API}/users/me").status_code == 401


def test_database_constraints(database):
    from sqlalchemy.exc import IntegrityError
    from app.db.session import get_sessionmaker
    with get_sessionmaker()() as db:
        with pytest.raises(IntegrityError):
            db.execute(text("insert into ratings (user_id, movie_id, rating) values (-1, -1, 4)"))
        db.rollback()
        uid = db.execute(text("insert into users (email, password_hash) values ('c@x.io','h') returning id")).scalar()
        mid = db.execute(text("select id from movies limit 1")).scalar()
        with pytest.raises(IntegrityError):
            db.execute(text("insert into ratings (user_id, movie_id, rating) values (:u, :m, 4.3)"), {"u": uid, "m": mid})
        db.rollback()
        with pytest.raises(IntegrityError):
            db.execute(text("insert into users (email, password_hash) values ('dup@x.io','h'), ('DUP@x.io','h')"))
        db.rollback()


@pytest.mark.parametrize("raw,expected", [
    ("http://localhost:5173", ["http://localhost:5173"]),
    ("http://a.com, http://b.com", ["http://a.com", "http://b.com"]),
    ('["http://a.com"]', ["http://a.com"]),
])
def test_cors_origins_env_formats(monkeypatch, tmp_path, raw, expected):
    """Regression: CORS_ORIGINS copied from .env.example must parse."""
    from app.core.config import Settings
    env = tmp_path / ".env"
    env.write_text(f"CORS_ORIGINS={raw}\n")
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    assert Settings(_env_file=env).cors_origins == expected


@pytest.mark.parametrize("raw", ["postgres://u:p@h:5432/db", "postgresql://u:p@h:5432/db",
                                 "postgresql+psycopg://u:p@h:5432/db"])
def test_database_url_from_hosting_providers(raw):
    from app.core.config import Settings
    assert Settings(database_url=raw, _env_file=None).database_url == "postgresql+psycopg://u:p@h:5432/db"


def test_model_download_verifies_checksum(tmp_path, monkeypatch):
    import hashlib
    import io
    import tarfile
    import threading
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    from app.services.model_store import download_model
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as tar:
        payload = b"cv-test"
        info = tarfile.TarInfo("artifacts/CURRENT")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    (tmp_path / "srv").mkdir()
    (tmp_path / "srv" / "m.tar.gz").write_bytes(data.getvalue())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(tmp_path / "srv")))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/m.tar.gz"
    monkeypatch.setenv("CINEVERSE_DATA_DIR", str(tmp_path / "data"))
    try:
        with pytest.raises(RuntimeError, match="MODEL_SHA256"):
            download_model(url, "0" * 64)
        assert not (tmp_path / "data" / "artifacts" / "CURRENT").exists()
        download_model(url, hashlib.sha256(data.getvalue()).hexdigest())
        assert (tmp_path / "data" / "artifacts" / "CURRENT").read_text() == "cv-test"
    finally:
        srv.shutdown()


def test_onboarding_skips_rated_films(user):
    c, _, _ = user
    first = c.get(f"{API}/recommendations/onboarding", params={"limit": 12}).json()["items"]
    rated = [m["id"] for m in first[:4]]
    for mid in rated:
        c.put(f"{API}/movies/{mid}/rating", json={"rating": 4})
    again = [m["id"] for m in c.get(f"{API}/recommendations/onboarding", params={"limit": 12}).json()["items"]]
    assert not set(rated) & set(again) and len(again) == 12


def test_onboarding_skip_and_shuffle(user):
    c, _, _ = user
    url = f"{API}/recommendations/onboarding"
    base = [m["id"] for m in c.get(url, params={"limit": 12}).json()["items"]]
    skipped = base[:3]
    after = [m["id"] for m in c.get(url, params={"limit": 12, "skip": ",".join(map(str, skipped))}).json()["items"]]
    assert not set(skipped) & set(after) and len(after) == 12
    s1 = [m["id"] for m in c.get(url, params={"limit": 12, "seed": 7}).json()["items"]]
    s1b = [m["id"] for m in c.get(url, params={"limit": 12, "seed": 7}).json()["items"]]
    s2 = [m["id"] for m in c.get(url, params={"limit": 12, "seed": 8}).json()["items"]]
    assert s1 == s1b and len(s2) == 12
    assert s1 != base or s2 != base

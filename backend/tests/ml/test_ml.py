"""Machine-learning tests: data validation, features, models, explanations, serialisation, evaluation."""
from __future__ import annotations

import math

import joblib
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from cineverse_ml.data.movielens import _split_title, clean, rating_statistics, validate
from cineverse_ml.dna.lexicon import normalise_tag, tag_dimension_hits
from cineverse_ml.dna.scoring import combine, observed_dna
from cineverse_ml.evaluation import metrics as M
from cineverse_ml.models.als import ImplicitALS
from cineverse_ml.models.hybrid import UserProfile
from cineverse_ml.models.knn import ItemKNN
from cineverse_ml.models.popularity import PopularityModel


# ------------------------------------------------------------------ data validation
def _frames(**over):
    movies = pd.DataFrame({"movieId": [1, 2, 3], "title": ["Matrix, The (1999)", "Up (2009)", "Untitled"],
                           "genres": ["Action|Sci-Fi", "Animation", "(no genres listed)"]})
    ratings = pd.DataFrame({"userId": [1, 1, 2], "movieId": [1, 2, 1], "rating": [5.0, 3.5, 4.0],
                            "timestamp": [100, 200, 300]})
    f = {"movies.csv": movies, "ratings.csv": ratings}
    f.update(over)
    return f


def test_validation_passes_clean_data():
    rep = validate(_frames())
    assert rep.ok and rep.stats["n_ratings"] == 3
    assert any("no (year)" in w for w in rep.warnings)


@pytest.mark.parametrize("bad,msg", [
    (pd.DataFrame({"userId": [1], "movieId": [1], "rating": [7.0], "timestamp": [1]}), "outside"),
    (pd.DataFrame({"userId": [1], "movieId": [99], "rating": [3.0], "timestamp": [1]}), "unknown movieId"),
    (pd.DataFrame({"userId": [1], "movieId": [1], "rating": [3.0]}), "missing columns"),
])
def test_validation_rejects_bad_ratings(bad, msg):
    rep = validate(_frames(**{"ratings.csv": bad}))
    assert not rep.ok and any(msg in e for e in rep.errors)


def test_clean_parses_titles_and_missing_genres():
    assert _split_title("Matrix, The (1999)") == ("The Matrix", 1999)
    assert _split_title("Untitled") == ("Untitled", None)
    out = clean(_frames())
    m = out["movies"].set_index("movie_id")
    assert m.loc[3, "genres"] == [] and m.loc[1, "genres"] == ["Action", "Sci-Fi"]


def test_bayesian_rating_shrinks_small_samples():
    movies = pd.DataFrame({"movie_id": [1, 2, 3]})
    ratings = pd.DataFrame({"movie_id": [1] * 2 + [2] * 200 + [3] * 300,
                            "rating": [5.0] * 2 + [4.5] * 200 + [3.0] * 300})
    out, stats = rating_statistics(movies, ratings, quantile=0.5, floor=10)
    two_fives, many, _ = out.set_index("movie_id")["bayes_rating"]
    assert out.set_index("movie_id").loc[1, "rating_mean"] == 5.0
    assert two_fives < many, "two 5-star ratings must not outrank 200 consistent high ratings"


# ------------------------------------------------------------------ DNA
def test_tag_lexicon_maps_real_tags():
    assert "mind_bending" in tag_dimension_hits("Twist Ending")
    assert "emotional" in tag_dimension_hits("tearjerker")
    assert tag_dimension_hits("seen it") == []
    assert normalise_tag("  Mind-Bending!! ") == "mind-bending"


def test_dna_combines_evidence_and_estimates():
    share, ev, top = observed_dna([["twist ending", "twist ending", "funny"], []])
    assert ev.tolist() == [3, 0] and math.isnan(share[1, 0])
    est = np.full_like(share, 0.9)
    scores, prov = combine(share, est, ev)
    assert prov[0].max() == 2 and prov[1].max() == 1           # observed vs estimated provenance
    assert 0 <= scores.min() and scores.max() <= 1


# ------------------------------------------------------------------ models
def _toy_matrix():
    # users 0-2 like items 0,1 ; users 3-5 like items 2,3 ; everyone dislikes item 4
    rows, cols, vals = [], [], []
    for u in range(6):
        likes = (0, 1) if u < 3 else (2, 3)
        for i in likes:
            rows.append(u); cols.append(i); vals.append(5.0)
        rows.append(u); cols.append(4); vals.append(1.0)
    return sp.csr_matrix((vals, (rows, cols)), shape=(6, 5), dtype=np.float32)


def test_item_knn_finds_co_liked_items():
    knn = ItemKNN(neighbors=3, shrinkage=0.0, min_common_users=1).fit(_toy_matrix())
    s, evidence = knn.score_profile({0: 5.0, 4: 1.0})
    assert s[1] > s[2] and s[1] > s[3]
    assert evidence[1] == 0


def test_als_loss_decreases_and_fold_in_matches_training():
    R = _toy_matrix()
    als = ImplicitALS(factors=4, regularization=0.05, alpha=10, iterations=8).fit(R)
    assert als.loss_history[-1] < als.loss_history[0]
    folded = als.score_profile({0: 5.0, 1: 5.0, 4: 1.0})
    assert np.argsort(-folded)[0] in (0, 1)
    assert np.corrcoef(folded, als.score_user_row(0))[0, 1] > 0.95


def test_popularity_novelty_probability_sums_to_one():
    p = PopularityModel(0.5, 1).fit(_toy_matrix())
    assert p.interaction_probability().sum() == pytest.approx(1.0)


# ------------------------------------------------------------------ metrics
def test_metrics_hand_computed():
    recs, rel = [1, 2, 3, 4], {2, 4, 9}
    assert M.precision_at_k(recs, rel, 4) == 0.5
    assert M.recall_at_k(recs, rel, 4) == pytest.approx(2 / 3)
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert M.ndcg_at_k(recs, rel, 4) == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideal)
    assert M.average_precision_at_k(recs, rel, 4) == pytest.approx((1 / 2 + 2 / 4) / 3)
    assert M.catalog_coverage([[1, 2], [2, 3]], 10) == 0.3
    assert M.serendipity([1, 2], {1, 2}, [1]) == 0.5
    emb = np.eye(3)
    assert M.intra_list_diversity([0, 1, 2], emb) == pytest.approx(1.0)


# ------------------------------------------------------------------ trained bundle
def test_bundle_is_consistent(bundle):
    n = len(bundle.catalog)
    assert bundle.features.semantic.shape[0] == n == bundle.dna.scores.shape[0] == bundle.content.neighbors.shape[0]
    assert bundle.synthetic is True
    assert bundle.model_card["catalog_size"] == n
    # neighbours never include the movie itself and are sorted
    i = 0
    assert i not in bundle.content.neighbors[i]
    assert np.all(np.diff(bundle.content.neighbor_scores[i]) <= 1e-6)


def test_content_similarity_is_symmetric(bundle):
    S = bundle.content.similarity_rows(np.array([0, 1, 2]))
    S2 = bundle.content.similarity_rows(np.array([5]))
    assert S[0, 5] == pytest.approx(S2[0, 0], abs=1e-5)


def test_cold_start_modes(bundle):
    rec = bundle.recommender()
    assert rec.recommend(UserProfile(), 5)["mode"] == "cold_start_popular"
    assert rec.recommend(UserProfile(preferred_genres=["Comedy"]), 5)["mode"] == "cold_start_genres"
    assert rec.recommend(UserProfile(ratings={0: 5.0}), 5)["mode"] == "warming_up"
    out = rec.recommend(UserProfile(ratings={i: 4.5 for i in range(8)}), 5)
    assert out["mode"] == "personalized"


def test_recommendations_exclude_rated_and_explain_with_real_evidence(bundle):
    rec = bundle.recommender()
    liked = {i: 5.0 for i in range(10)}
    out = rec.recommend(UserProfile(ratings=liked, exclude={20, 21}), 15)
    got = [it["index"] for it in out["items"]]
    assert not set(got) & (set(liked) | {20, 21})
    assert len(got) == len(set(got)) == 15
    for it in out["items"]:
        for r in it["explanation"]["reasons"]:
            if "evidence_index" in r:
                assert r["evidence_index"] in liked                 # explanations cite movies the user rated
                assert bundle.titles[r["evidence_index"]] in r["text"]


def test_genre_preference_steers_cold_start(bundle):
    out = bundle.recommender().recommend(UserProfile(preferred_genres=["Horror"]), 10, diversify=False)
    horror = sum("Horror" in bundle.genre_sets[it["index"]] for it in out["items"])
    assert horror >= 7


def test_search_parser(bundle):
    se = bundle.search_engine()
    title = bundle.titles[int(np.argmax(bundle.catalog["rating_count"].to_numpy()))]
    pq = se.parse(f"something like {title} but funny, no horror, from the 1990s")
    assert title in pq.reference_phrases
    assert "Horror" in pq.excluded_genres
    assert pq.dna.get("funny") == 1.0
    assert (pq.year_min, pq.year_max) == (1990, 1999)
    neg = se.parse("a sci-fi film with minimal action")
    assert neg.dna.get("kinetic", 0) < 0


def test_search_refinements_change_ranking(bundle):
    se = bundle.search_engine()
    base = se.search("a story about family", k=10)
    emo = se.search("a story about family", ["more_emotional"], k=10)
    j = bundle.config  # noqa: F841
    from cineverse_ml.dna.lexicon import DNA_KEYS
    e = DNA_KEYS.index("emotional")
    mean = lambda r: np.mean([bundle.dna.scores[x["index"], e] for x in r["results"]])  # noqa: E731
    assert mean(emo) >= mean(base)
    assert [x["index"] for x in base["results"]] != [x["index"] for x in emo["results"]]


def test_search_respects_era_filter(bundle):
    res = bundle.search_engine().search("movies from the 1990s", k=15)
    years = [bundle.catalog["year"].iat[r["index"]] for r in res["results"]]
    assert years and all(1990 <= y <= 1999 for y in years)


def test_bundle_serialisation_roundtrip(bundle, tmp_path):
    joblib.dump(bundle, tmp_path / "b.joblib")
    b2 = joblib.load(tmp_path / "b.joblib")
    prof = UserProfile(ratings={1: 5.0, 2: 4.5, 3: 1.0})
    a = bundle.recommender().recommend(prof, 10)
    b = b2.recommender().recommend(prof, 10)
    assert [x["index"] for x in a["items"]] == [x["index"] for x in b["items"]]
    q = "a dark suspenseful thriller"
    assert [r["index"] for r in bundle.search_engine().search(q)["results"]] == \
           [r["index"] for r in b2.search_engine().search(q)["results"]]


def test_evaluation_is_reproducible(processed, cfg):
    from cineverse_ml.evaluation.runner import run_experiment
    models = ["popularity", "item_cf", "als", "hybrid"]
    r1 = run_experiment(cfg, models, tag="t1", verbose=False)
    r2 = run_experiment(cfg, models, tag="t2", verbose=False)
    for m in models:
        for k, v in r1["results"][m].items():
            if k != "ms_per_user":
                assert v == pytest.approx(r2["results"][m][k]), (m, k)
    assert r1["split"]["split"] == "global_temporal"
    assert r1["synthetic_data"] is True
    # personalised models should beat the non-personalised baseline on data with real latent structure
    assert r1["results"]["hybrid"]["ndcg@10"] > r1["results"]["popularity"]["ndcg@10"]


def test_temporal_split_has_no_leakage():
    from cineverse_ml.evaluation.runner import split_ratings
    r = pd.DataFrame({"user_id": [1] * 10, "movie_id": range(10), "rating": [4.0] * 10, "timestamp": range(10)})
    tr, te, info = split_ratings(r, "global_temporal", 0.3)
    assert tr["timestamp"].max() < te["timestamp"].min()


@pytest.mark.skipif(not __import__("cineverse_ml.models.ncf", fromlist=["available"]).available(), reason="torch missing")
def test_ncf_trains_and_checkpoints(tmp_path):
    from cineverse_ml.models.ncf import NCFRecommender
    rng = np.random.default_rng(0)
    R = sp.random(60, 40, density=0.3, random_state=1, format="csr", data_rvs=lambda n: rng.choice([1.0, 4.0, 5.0], n))
    TS = R.copy()
    TS.data = np.arange(len(TS.data), dtype=float)
    cfg = {"embedding_dim": 8, "mlp_layers": [16, 8], "dropout": 0.1, "weight_decay": 0.0, "learning_rate": 0.01,
           "batch_size": 128, "negatives_per_positive": 2, "max_epochs": 3, "early_stopping_patience": 2,
           "positive_threshold": 4.0}
    m = NCFRecommender(cfg).fit(R, TS, checkpoint_dir=tmp_path, verbose=False)
    assert (tmp_path / "ncf_best.pt").exists()
    loaded = NCFRecommender.load(tmp_path / "ncf_best.pt")
    assert np.allclose(loaded.score_user_row(3), m.score_user_row(3), atol=1e-5)


# ------------------------------------------------------------------ themes
def test_theme_evidence_is_relative_and_respects_exclusions():
    from cineverse_ml.dna.themes import THEME_KEYS, _tag_scores
    j = THEME_KEYS.index("black_cinema")
    lists = [["african american", "african american", "hood film"] + ["funny"] * 20,   # strong, focused evidence
             ["african american"] + ["classic"] * 5000,                              # one tag among thousands
             ["black comedy", "black and white", "nude black women"] * 3]             # look-alike tags excluded
    s, ev = _tag_scores(lists)
    assert s[0, j] > 0.7 and "african american" in ev[0]["black_cinema"]
    assert s[1, j] < 0.1
    assert s[2, j] == 0


def test_query_theme_matching():
    from cineverse_ml.dna.themes import match_query_themes
    keys = lambda q: {k for k, _, _ in match_query_themes(q)}  # noqa: E731
    assert "black_cinema" in keys("black film 90s old comedy")
    assert "black_cinema" in keys("black comedies from the 90s")
    assert "christmas" in keys("a christmas movie for the family")
    assert "lgbtq" not in keys("transformers movies")          # word boundaries: 'trans' != 'transformers'
    assert keys("a dark thriller") == set()


def test_search_with_themes_filters_and_explains(bundle):
    import copy
    from cineverse_ml.dna.themes import THEME_KEYS, ThemeResult
    n, T = len(bundle.catalog), len(THEME_KEYS)
    scores = np.zeros((n, T), np.float32)
    prov = np.zeros((n, T), np.int8)
    j = THEME_KEYS.index("black_cinema")
    tagged = list(range(0, 60, 6))
    scores[tagged, j], prov[tagged, j] = 0.9, 2
    ev = [{"black_cinema": ["african american"]} if i in tagged else {} for i in range(n)]
    b = copy.copy(bundle)
    b.themes, b._search = ThemeResult(THEME_KEYS, scores, prov, ev, {}), None
    res = b.search_engine().search("black film comedy", k=10)
    assert res["interpretation"]["themes"][0]["label"] == "Black cinema"
    assert {r["index"] for r in res["results"]} <= set(tagged)
    assert all('viewers tagged it "african american"' in r["explanation"][0] for r in res["results"])
    assert any("Showing only films with Black cinema evidence" in n for n in res["notices"])


def test_bundle_lookups_are_cached(bundle):
    """Regression: genre_sets/titles/index were rebuilt on every access (40 s onboarding endpoint)."""
    assert bundle.genre_sets is bundle.genre_sets
    assert bundle.titles is bundle.titles
    assert bundle.index_of() is bundle.index_of()


# ------------------------------------------------------------------ stand-up specials
def _with_standup(bundle, confirmed, likely=()):
    import copy
    b = copy.copy(bundle)
    su = np.zeros(len(b.catalog), np.float32)
    su[list(likely)] = 0.5
    su[list(confirmed)] = 1.0
    b.formats, b._recommender, b._search = {"standup": su}, None, None
    return b


def test_standup_specials_hidden_until_user_engages(bundle):
    from cineverse_ml.models.hybrid import UserProfile
    pop_top = [it["index"] for it in bundle.recommender().recommend(UserProfile(), 20, diversify=False)["items"]]
    b = _with_standup(bundle, confirmed=pop_top[:5])
    out = b.recommender().recommend(UserProfile(), 20, diversify=False)
    assert not set(pop_top[:5]) & {it["index"] for it in out["items"]}
    assert any("Stand-up" in n for n in out["notes"])
    liked = b.recommender().recommend(UserProfile(ratings={pop_top[0]: 4.5}), 20, diversify=False)
    assert liked["notes"] == []                                   # rated a special -> specials allowed again


def test_likely_standup_is_downranked_not_hidden(bundle):
    from cineverse_ml.models.hybrid import UserProfile
    base = [it["index"] for it in bundle.recommender().recommend(UserProfile(), 30, diversify=False)["items"]]
    b = _with_standup(bundle, confirmed=[], likely=[base[0]])
    out = [it["index"] for it in b.recommender().recommend(UserProfile(), 30, diversify=False)["items"]]
    assert base[0] in out and out.index(base[0]) > 0


def test_search_downranks_specials_unless_asked(bundle):
    res = bundle.search_engine().search("a funny comedy", k=5)
    top = res["results"][0]["index"]
    b = _with_standup(bundle, confirmed=[top])
    res2 = b.search_engine().search("a funny comedy", k=5)
    assert res2["results"][0]["index"] != top
    assert "standup" in {k for k, _, _ in __import__("cineverse_ml.dna.themes", fromlist=["x"]).match_query_themes(
        "some stand up comedy specials")}

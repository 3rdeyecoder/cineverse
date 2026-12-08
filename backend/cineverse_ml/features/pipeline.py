"""Movie feature engineering (LEARNING_GUIDE chapter D).

Missing values
  * genres "(no genres listed)" -> empty list -> zero genre vector, flagged unavailable.
  * no tags / no plot / no cast -> zero row + availability flag.  The similarity model
    renormalises its weights over components available for *both* movies instead of
    treating "missing" as "dissimilar".
  * runtime / year missing -> stays null; numeric features impute the median and add an
    explicit is_missing indicator column.
Categorical encoding
  * genres: multi-hot, L2-normalised (cosine == normalised overlap).
  * director + top cast: TF-IDF over person tokens (rare collaborators weigh more).
Numerical normalisation
  * year, log(1 + rating_count), runtime: z-scored with the training mean/std.
Text
  * tags/keywords: phrase-level TF-IDF (each tag is one token).
  * plot: word uni+bi-gram TF-IDF with English stop words removed, sublinear tf.
  * semantic: an embedding (LSA or sentence-transformer) of a combined document.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from cineverse_ml.dna.lexicon import MOVIELENS_GENRES
from cineverse_ml.features.text import make_embedder, phrase_tfidf, word_tfidf


def _as_list(v) -> list:
    if v is None:
        return []
    if isinstance(v, float) and np.isnan(v):
        return []
    return [x for x in list(v) if x]


@dataclass
class MovieFeatures:
    movie_ids: np.ndarray
    genre_names: list[str]
    genre: sp.csr_matrix
    tags: sp.csr_matrix
    plot: sp.csr_matrix
    people: sp.csr_matrix
    lexical: sp.csr_matrix
    semantic: np.ndarray
    numeric: np.ndarray
    numeric_names: list[str]
    available: dict[str, np.ndarray]
    tag_vectorizer: object
    plot_vectorizer: object
    lexical_vectorizer: object
    embedder: object
    tag_lists: list[list[str]] = field(default_factory=list)
    genome: np.ndarray | None = None
    genome_tag_names: list[str] = field(default_factory=list)
    genome_top: list[list[str]] = field(default_factory=list)
    numeric_stats: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.movie_ids)

    def index_of(self) -> dict[int, int]:
        return {int(m): i for i, m in enumerate(self.movie_ids)}


def movie_tag_lists(movies: pd.DataFrame, tags: pd.DataFrame) -> list[list[str]]:
    """Community tags (one entry per application, so repeated tags count more) + TMDB keywords."""
    by_movie = tags.groupby("movie_id")["tag"].apply(list).to_dict() if len(tags) else {}
    out = []
    for mid, kws in zip(movies["movie_id"], movies["keywords"]):
        out.append(list(by_movie.get(int(mid), [])) + [str(k).lower() for k in _as_list(kws)])
    return out


def semantic_document(row: pd.Series, tag_list: list[str], genome_top: list[str] | None = None) -> str:
    parts = [str(row["title"]), " ".join(_as_list(row["genres"])), " ".join(dict.fromkeys(tag_list)),
             " ".join(genome_top or [])]
    if isinstance(row.get("overview"), str):
        parts.append(row["overview"])
    return ". ".join(p for p in parts if p)


def genome_matrix(movies: pd.DataFrame, genome_scores: pd.DataFrame | None, genome_tags: pd.DataFrame | None
                  ) -> tuple[np.ndarray | None, list[str]]:
    """Pivot long genome scores to an (n_movies x n_genome_tags) float32 matrix; NaN rows = no genome."""
    if genome_scores is None or genome_tags is None or not len(genome_scores):
        return None, []
    tags_sorted = genome_tags.sort_values("tag_id")
    tid = {int(t): j for j, t in enumerate(tags_sorted["tag_id"])}
    mid = {int(m): i for i, m in enumerate(movies["movie_id"])}
    gs = genome_scores[genome_scores["movie_id"].isin(mid.keys())]
    G = np.full((len(movies), len(tid)), np.nan, dtype=np.float32)
    G[gs["movie_id"].map(mid).to_numpy(), gs["tag_id"].map(tid).to_numpy()] = gs["relevance"].to_numpy(np.float32)
    G[np.isnan(G).any(axis=1)] = np.nan          # partial rows are treated as missing
    return G, tags_sorted["tag"].astype(str).tolist()


def build_features(movies: pd.DataFrame, tags: pd.DataFrame, cfg: dict, genome_scores: pd.DataFrame | None = None,
                   genome_tags: pd.DataFrame | None = None) -> MovieFeatures:
    movies = movies.reset_index(drop=True)
    txt = cfg["text"]
    genome, genome_names = genome_matrix(movies, genome_scores, genome_tags)
    has_genome = ~np.isnan(genome[:, 0]) if genome is not None else np.zeros(len(movies), bool)
    genome_top: list[list[str]] = [[] for _ in range(len(movies))]
    genome_view = np.zeros((len(movies), 1), np.float32)
    if genome is not None:
        top = np.argsort(-np.nan_to_num(genome), axis=1)[:, :15]
        for i in np.where(has_genome)[0]:
            genome_top[i] = [genome_names[t] for t in top[i]]
        centred = np.nan_to_num(genome - np.nanmean(genome, axis=0))
        genome_view = normalize(centred).astype(np.float32)

    mlb = MultiLabelBinarizer(classes=list(MOVIELENS_GENRES))
    G = sp.csr_matrix(mlb.fit_transform(movies["genres"].map(_as_list)).astype(np.float32))
    has_genre = np.asarray(G.sum(axis=1)).ravel() > 0
    G = normalize(G)

    tag_lists = movie_tag_lists(movies, tags)
    has_tags = np.array([len(t) > 0 for t in tag_lists])
    tag_vec = phrase_tfidf(min_df=1)
    T = normalize(tag_vec.fit_transform([t if t else ["__none__"] for t in tag_lists]).tocsr())
    T = sp.csr_matrix(T.multiply(has_tags[:, None]))

    overviews = movies["overview"].map(lambda x: x if isinstance(x, str) and x.strip() else "")
    has_plot = overviews.str.len().to_numpy() > 0
    plot_vec = word_tfidf(txt["tfidf_max_features"], 1 if has_plot.sum() < 50 else txt["tfidf_min_df"], txt["tfidf_ngram_max"])
    P = normalize(plot_vec.fit_transform(overviews.where(has_plot, "placeholder"))).tocsr() if has_plot.any() \
        else sp.csr_matrix((len(movies), 1), dtype=np.float32)
    P = sp.csr_matrix(P.multiply(has_plot[:, None]))

    people_lists = []
    for d, c in zip(movies["director"], movies["cast"]):
        toks = ([f"dir::{d}"] if isinstance(d, str) and d else []) + [f"cast::{x}" for x in _as_list(c)[:6]]
        people_lists.append(toks)
    has_people = np.array([len(p) > 0 for p in people_lists])
    people_vec = phrase_tfidf(min_df=1)
    PE = normalize(people_vec.fit_transform([p if p else ["__none__"] for p in people_lists]).tocsr())
    PE = sp.csr_matrix(PE.multiply(has_people[:, None]))

    docs = [semantic_document(r, t, g) for (_, r), t, g in zip(movies.iterrows(), tag_lists, genome_top)]
    lexical_vec = word_tfidf(txt["tfidf_max_features"], 1, txt["tfidf_ngram_max"])
    L = normalize(lexical_vec.fit_transform(docs)).tocsr()
    embedder = make_embedder(cfg)
    S = embedder.fit_transform(docs)

    year = movies["year"].astype("float").to_numpy()
    runtime = pd.to_numeric(movies["runtime"], errors="coerce").to_numpy(dtype=float)
    logc = np.log1p(movies["rating_count"].to_numpy(dtype=float))
    cols, names, stats = [], [], {}
    for name, v in (("year", year), ("runtime", runtime), ("log_rating_count", logc)):
        miss = np.isnan(v)
        med = float(np.nanmedian(v)) if (~miss).any() else 0.0
        filled = np.where(miss, med, v)
        mu, sd = float(filled.mean()), float(filled.std() or 1.0)
        cols += [(filled - mu) / sd, miss.astype(float)]
        names += [name, f"{name}_missing"]
        stats[name] = {"median": med, "mean": mu, "std": sd, "missing": int(miss.sum())}
    numeric = np.column_stack(cols).astype(np.float32)

    return MovieFeatures(
        movie_ids=movies["movie_id"].to_numpy(dtype=np.int64), genre_names=list(MOVIELENS_GENRES),
        genre=G, tags=T, plot=P, people=PE, lexical=L, semantic=S, numeric=numeric, numeric_names=names,
        available={"genome": has_genome, "genre": has_genre, "tags": has_tags, "plot": has_plot, "people": has_people,
                   "semantic": np.ones(len(movies), bool), "dna": np.ones(len(movies), bool)},
        tag_vectorizer=tag_vec, plot_vectorizer=plot_vec, lexical_vectorizer=lexical_vec, embedder=embedder,
        tag_lists=tag_lists, numeric_stats=stats,
        genome=genome_view, genome_tag_names=genome_names, genome_top=genome_top,
    )

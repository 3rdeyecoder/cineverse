"""MovieLens acquisition, validation and cleaning.

Pipeline stages implemented here (see LEARNING_GUIDE chapter C and P):
  acquire  -> copy/extract the official zip into data/raw/<name>/ (never overwritten)
  validate -> schema, ranges, duplicates, referential integrity; returns a report
  clean    -> parse year from title, split genres, normalise tags
  build    -> merge optional metadata (TMDB cache or synthetic), compute rating
              statistics, write data/processed/<version>/*.parquet + lineage.json
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from cineverse_ml.dna.lexicon import normalise_tag

REQUIRED = {
    "movies.csv": ["movieId", "title", "genres"],
    "ratings.csv": ["userId", "movieId", "rating", "timestamp"],
}
OPTIONAL = {
    "tags.csv": ["userId", "movieId", "tag", "timestamp"],
    "links.csv": ["movieId", "imdbId", "tmdbId"],
}
_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


# ----------------------------------------------------------------------------- acquire
def acquire_zip(zip_path: Path, raw_root: Path) -> Path:
    """Extract an official MovieLens zip into raw/<zip-stem>/.  Refuses to overwrite."""
    zip_path = Path(zip_path)
    target = raw_root / zip_path.stem
    if target.exists():
        return target
    with zipfile.ZipFile(zip_path) as zf:
        tmp = raw_root / f".{zip_path.stem}.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        zf.extractall(tmp)
        inner = [p for p in tmp.iterdir() if p.is_dir()]
        src = inner[0] if len(inner) == 1 and not (tmp / "movies.csv").exists() else tmp
        shutil.move(str(src), str(target))
        if tmp.exists():
            shutil.rmtree(tmp)
    for p in target.rglob("*"):
        if p.is_file():
            p.chmod(0o444)  # raw files are read-only by design
    return target


# ----------------------------------------------------------------------------- validate
@dataclass
class ValidationReport:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def error(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)


_TYPED = {
    "ratings.csv": {"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"},
    "genome-scores.csv": {"movieId": "int32", "tagId": "int16", "relevance": "float32"},
}


def load_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Large numeric files are parsed with the pyarrow engine and explicit narrow dtypes
    (33M ratings take ~0.5 GB instead of ~2 GB with pandas defaults)."""
    frames: dict[str, pd.DataFrame] = {}
    for name in list(REQUIRED) + list(OPTIONAL) + ["genome-scores.csv", "genome-tags.csv"]:
        p = raw_dir / name
        if not p.exists():
            continue
        if name in _TYPED:
            frames[name] = pd.read_csv(p, engine="pyarrow", dtype=_TYPED[name])
        else:
            frames[name] = pd.read_csv(p, dtype={"imdbId": "string", "tmdbId": "string", "tag": "string"},
                                       keep_default_na=True)
    return frames


def validate(frames: dict[str, pd.DataFrame]) -> ValidationReport:
    rep = ValidationReport()
    for name, cols in REQUIRED.items():
        if name not in frames:
            rep.error(f"missing required file {name}")
            continue
        missing = set(cols) - set(frames[name].columns)
        if missing:
            rep.error(f"{name}: missing columns {sorted(missing)}")
    for name, cols in OPTIONAL.items():
        if name in frames and set(cols) - set(frames[name].columns):
            rep.error(f"{name}: missing columns {sorted(set(cols) - set(frames[name].columns))}")
    if not rep.ok:
        return rep

    movies, ratings = frames["movies.csv"], frames["ratings.csv"]
    if movies["movieId"].duplicated().any():
        rep.error(f"movies.csv: {int(movies['movieId'].duplicated().sum())} duplicate movieId values")
    bad_r = ~ratings["rating"].between(0.5, 5.0)
    if bad_r.any():
        rep.error(f"ratings.csv: {int(bad_r.sum())} ratings outside [0.5, 5.0]")
    halfstep = ((ratings["rating"] * 2) % 1 != 0)
    if halfstep.any():
        rep.warnings.append(f"ratings.csv: {int(halfstep.sum())} ratings not on half-star steps")
    dup = pd.Series(pd.MultiIndex.from_arrays([ratings["userId"], ratings["movieId"]]).duplicated())
    if dup.any():
        rep.warnings.append(f"ratings.csv: {int(dup.sum())} duplicate (userId, movieId) pairs; latest kept")
    orphan = ~ratings["movieId"].isin(movies["movieId"])
    if orphan.any():
        rep.error(f"ratings.csv: {int(orphan.sum())} ratings reference unknown movieId")
    if (ratings["timestamp"] <= 0).any():
        rep.error("ratings.csv: non-positive timestamps")
    no_year = ~movies["title"].astype(str).str.contains(r"\(\d{4}\)\s*$")
    if no_year.any():
        rep.warnings.append(f"movies.csv: {int(no_year.sum())} titles have no (year); year set to null")
    if "links.csv" in frames:
        tm = pd.to_numeric(frames["links.csv"]["tmdbId"], errors="coerce").dropna()
        if tm.duplicated().any():
            rep.warnings.append(f"links.csv: {int(tm.duplicated().sum())} TMDB ids are shared by more than one movieId")
    if "tags.csv" in frames:
        t_orphan = ~frames["tags.csv"]["movieId"].isin(movies["movieId"])
        if t_orphan.any():
            rep.warnings.append(f"tags.csv: {int(t_orphan.sum())} tags on unknown movies dropped")
    rep.stats = {
        "n_movies": int(len(movies)),
        "n_ratings": int(len(ratings)),
        "n_users": int(ratings["userId"].nunique()),
        "density": float(len(ratings) / (ratings["userId"].nunique() * max(1, ratings["movieId"].nunique()))),
        "rating_min_ts": int(ratings["timestamp"].min()),
        "rating_max_ts": int(ratings["timestamp"].max()),
        "n_tags": int(len(frames["tags.csv"])) if "tags.csv" in frames else 0,
        "has_tag_genome": "genome-scores.csv" in frames,
    }
    return rep


# ----------------------------------------------------------------------------- clean
def _split_title(raw: str) -> tuple[str, int | None]:
    raw = str(raw).strip()
    m = _YEAR_RE.search(raw)
    year = int(m.group(1)) if m else None
    title = _YEAR_RE.sub("", raw).strip() if m else raw
    # MovieLens stores "Matrix, The" -> "The Matrix"
    # MovieLens stores "Matrix, The" and "Vertical Ray of the Sun, The (Mua he chieu thang dung)"
    m2 = re.match(r"^(.*?), (The|A|An|Les|La|Le|L'|Il|Das|Der|Die|El|Los|Las|Det|Den)( \(.*\))?$", title)
    if m2:
        sep = "" if m2.group(2).endswith("'") else " "
        title = f"{m2.group(2)}{sep}{m2.group(1)}{m2.group(3) or ''}"
    return title, year


def clean(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    movies = frames["movies.csv"].copy()
    parts = movies["title"].map(_split_title)
    movies["title"] = parts.map(lambda x: x[0])
    movies["year"] = parts.map(lambda x: x[1]).astype("Int64")
    movies["genres"] = movies["genres"].fillna("").map(
        lambda g: [] if g in ("", "(no genres listed)") else [x for x in g.split("|") if x])
    movies = movies.rename(columns={"movieId": "movie_id"})

    ratings = frames["ratings.csv"].rename(columns={"userId": "user_id", "movieId": "movie_id"})
    ratings = ratings[ratings["movie_id"].isin(movies["movie_id"])]
    if ratings.duplicated(["user_id", "movie_id"]).any():
        ratings = ratings.sort_values("timestamp").drop_duplicates(["user_id", "movie_id"], keep="last")
    ratings = ratings.astype({"user_id": "int32", "movie_id": "int32", "rating": "float32", "timestamp": "int64"})

    if "tags.csv" in frames:
        tags = frames["tags.csv"].rename(columns={"userId": "user_id", "movieId": "movie_id"})
        tags = tags[tags["movie_id"].isin(movies["movie_id"])].copy()
        tags["tag"] = tags["tag"].fillna("").map(normalise_tag)
        tags = tags[tags["tag"].str.len() > 1]
    else:
        tags = pd.DataFrame(columns=["user_id", "movie_id", "tag", "timestamp"])

    if "links.csv" in frames:
        links = frames["links.csv"].rename(columns={"movieId": "movie_id", "imdbId": "imdb_id", "tmdbId": "tmdb_id"})
        links["tmdb_id"] = pd.to_numeric(links["tmdb_id"], errors="coerce").astype("Int64")
        movies = movies.merge(links[["movie_id", "imdb_id", "tmdb_id"]], on="movie_id", how="left")
    else:
        movies["imdb_id"], movies["tmdb_id"] = pd.NA, pd.NA
    out = {"movies": movies, "ratings": ratings, "tags": tags}
    if "genome-scores.csv" in frames and "genome-tags.csv" in frames:
        gs = frames["genome-scores.csv"].rename(columns={"movieId": "movie_id", "tagId": "tag_id"})
        out["genome_scores"] = gs[gs["movie_id"].isin(movies["movie_id"])].reset_index(drop=True)
        out["genome_tags"] = frames["genome-tags.csv"].rename(columns={"tagId": "tag_id"})
    return out


# ----------------------------------------------------------------------------- build
TMDB_ONLY_ID_OFFSET = 9_000_000   # catalogue id for films that exist only in TMDB = offset + tmdb_id

METADATA_COLUMNS = ["overview", "runtime", "director", "cast", "keywords", "poster_path", "backdrop_path",
                    "original_language", "metadata_source", "tmdb_vote_average", "tmdb_vote_count",
                    "certification"]


def merge_metadata(movies: pd.DataFrame, metadata: dict[str, dict] | None) -> pd.DataFrame:
    """Attach optional per-movie metadata (TMDB cache or synthetic).  Missing stays missing."""
    movies = movies.copy()
    for c in METADATA_COLUMNS:
        movies[c] = None
    if not metadata:
        movies["metadata_source"] = "movielens"
        return movies
    rows = []
    for mid in movies["movie_id"]:
        m = metadata.get(str(int(mid))) or {}
        rows.append({
            "overview": m.get("overview") or None,
            "runtime": int(m["runtime"]) if m.get("runtime") else None,
            "director": m.get("director") or None,
            "cast": list(m.get("cast") or []),
            "keywords": list(m.get("keywords") or []),
            "poster_path": m.get("poster_path"),
            "backdrop_path": m.get("backdrop_path"),
            "original_language": m.get("original_language"),
            "metadata_source": m.get("source", "tmdb") if m else "movielens",
            "tmdb_vote_average": m.get("vote_average"),
            "tmdb_vote_count": m.get("vote_count"),
            "certification": m.get("certification"),
        })
    meta_df = pd.DataFrame(rows, index=movies.index)
    for c in METADATA_COLUMNS:
        movies[c] = meta_df[c]
    return movies


def rating_statistics(movies: pd.DataFrame, ratings: pd.DataFrame, quantile: float, floor: int) -> tuple[pd.DataFrame, dict]:
    """Bayesian weighted rating (IMDb-style).  LEARNING_GUIDE chapter B.

    WR_i = v_i/(v_i+m) * R_i + m/(v_i+m) * C
      v_i = number of ratings, R_i = mean rating, C = global mean, m = prior strength.
    A movie with 2 five-star ratings is pulled strongly toward C; one with 2,000 barely moves.
    """
    agg = ratings.groupby("movie_id")["rating"].agg(rating_count="count", rating_mean="mean",
                                                    rating_std="std").reset_index()
    C = float(ratings["rating"].mean())
    m = float(max(floor, agg["rating_count"].quantile(quantile)))
    movies = movies.merge(agg, on="movie_id", how="left")
    movies["rating_count"] = movies["rating_count"].fillna(0).astype(int)
    v, R = movies["rating_count"].astype(float), movies["rating_mean"].fillna(C)
    movies["bayes_rating"] = (v / (v + m)) * R + (m / (v + m)) * C
    movies["popularity_pct"] = movies["rating_count"].rank(pct=True)
    return movies, {"global_mean": C, "prior_votes_m": m}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def add_recent_films(movies: pd.DataFrame, recent: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Recent releases from TMDB.  A film MovieLens already has (same TMDB id) is flagged `force_include`
    so it enters the catalogue despite few ratings; any other film is appended as a TMDB-only row."""
    movies = movies.copy()
    movies["force_include"] = False
    movies["catalog_source"] = "movielens"
    if not recent:
        return movies, {"recent_films": 0}
    by_tmdb = {int(t): i for i, t in movies["tmdb_id"].dropna().items()}
    new_rows, matched = [], 0
    for m in recent:
        tid = m.get("tmdb_id")
        if tid is None:
            continue
        if int(tid) in by_tmdb:
            movies.loc[by_tmdb[int(tid)], "force_include"] = True
            matched += 1
            continue
        new_rows.append({
            "movie_id": TMDB_ONLY_ID_OFFSET + int(tid), "title": m.get("title") or f"TMDB {tid}",
            "year": m.get("year"), "genres": list(m.get("genres") or []),
            "imdb_id": (m.get("imdb_id") or "").removeprefix("tt") or None, "tmdb_id": int(tid),
            "overview": m.get("overview"), "runtime": m.get("runtime"), "director": m.get("director"),
            "cast": list(m.get("cast") or []), "keywords": list(m.get("keywords") or []),
            "poster_path": m.get("poster_path"), "backdrop_path": m.get("backdrop_path"),
            "original_language": m.get("original_language"), "metadata_source": "tmdb",
            "tmdb_vote_average": m.get("vote_average"), "tmdb_vote_count": m.get("vote_count"),
            "certification": m.get("certification"), "force_include": True, "catalog_source": "tmdb",
        })
    if new_rows:
        extra = pd.DataFrame(new_rows)
        extra["year"] = extra["year"].astype("Int64")
        extra["tmdb_id"] = extra["tmdb_id"].astype("Int64")
        movies = pd.concat([movies, extra], ignore_index=True)
    return movies, {"recent_films": len(recent), "matched_movielens": matched, "added_tmdb_only": len(new_rows)}


def build_processed(raw_dir: Path, processed_root: Path, cfg: dict, metadata: dict | None = None,
                    synthetic: bool = False, metadata_source_note: str = "",
                    recent: list[dict] | None = None) -> Path:
    frames = load_raw(raw_dir)
    report = validate(frames)
    if not report.ok:
        raise ValueError("Validation failed:\n  " + "\n  ".join(report.errors))
    cleaned = clean(frames)
    movies = merge_metadata(cleaned["movies"], metadata)
    movies, recent_stats = add_recent_films(movies, recent or [])
    pop = cfg["popularity"]
    movies, stats = rating_statistics(movies, cleaned["ratings"], pop["min_votes_quantile"], pop["min_votes_floor"])

    source_hashes = {p.name: file_sha256(p) for p in sorted(raw_dir.glob("*.csv"))}
    version = f"{raw_dir.name}-{hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()[:8]}"
    if recent:
        version += f"-recent{len(recent)}"
    if metadata:
        version += f"-meta{hashlib.sha256(json.dumps(metadata, sort_keys=True, default=str).encode()).hexdigest()[:6]}"
    out = processed_root / version
    out.mkdir(parents=True, exist_ok=True)
    movies.to_parquet(out / "movies.parquet", index=False)
    cleaned["ratings"].to_parquet(out / "ratings.parquet", index=False)
    cleaned["tags"].to_parquet(out / "tags.parquet", index=False)
    if "genome_scores" in cleaned:
        cleaned["genome_scores"].to_parquet(out / "genome_scores.parquet", index=False)
        cleaned["genome_tags"].to_parquet(out / "genome_tags.parquet", index=False)
    lineage = {
        "dataset_version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(raw_dir),
        "source_files_sha256": source_hashes,
        "synthetic": synthetic,
        "metadata_source": metadata_source_note or ("none" if not metadata else "provided"),
        "validation": asdict(report),
        "rating_stats": stats,
        "recent_releases": recent_stats,
        "steps": ["validate", "parse_year_from_title", "split_genres", "dedupe_ratings_keep_latest",
                  "normalise_tags", "merge_metadata", "bayesian_rating"],
    }
    (out / "lineage.json").write_text(json.dumps(lineage, indent=2, default=str))
    (processed_root / "CURRENT").write_text(version)
    return out


def current_processed(processed_root: Path) -> Path:
    marker = processed_root / "CURRENT"
    if not marker.exists():
        raise FileNotFoundError("No processed dataset. Run: python -m cineverse_ml.cli ingest ...")
    return processed_root / marker.read_text().strip()


def load_processed(path: Path) -> dict[str, pd.DataFrame]:
    return {
        "movies": pd.read_parquet(path / "movies.parquet"),
        "ratings": pd.read_parquet(path / "ratings.parquet"),
        "tags": pd.read_parquet(path / "tags.parquet"),
        "genome_scores": pd.read_parquet(path / "genome_scores.parquet") if (path / "genome_scores.parquet").exists() else None,
        "genome_tags": pd.read_parquet(path / "genome_tags.parquet") if (path / "genome_tags.parquet").exists() else None,
        "lineage": json.loads((path / "lineage.json").read_text()),
    }


def _np_default(o):  # pragma: no cover - json helper
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError

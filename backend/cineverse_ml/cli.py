"""Command-line entry point for the offline pipeline.

  python -m cineverse_ml.cli ingest --zip ~/Downloads/ml-latest.zip      # acquire + validate + clean
  python -m cineverse_ml.cli enrich-tmdb                                  # needs TMDB_API_TOKEN, then re-ingest
  python -m cineverse_ml.cli synthetic                                    # dev/test dataset (clearly labelled)
  python -m cineverse_ml.cli train                                        # -> data/artifacts/<version>
  python -m cineverse_ml.cli evaluate --models popularity,content,item_cf,user_cf,als,hybrid,ncf
  python -m cineverse_ml.cli validate                                     # re-run validation report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cineverse_ml.config import get_paths, load_model_config


def _metadata_for(raw_dir: Path, paths) -> tuple[dict | None, str, list]:
    syn = raw_dir / "synthetic_metadata.json"
    if syn.exists():
        return json.loads(syn.read_text()), "synthetic (invented)", []
    links = raw_dir / "links.csv"
    tmdb_cache = paths.raw / "tmdb"
    if links.exists() and tmdb_cache.exists():
        import pandas as pd
        from cineverse_ml.data.tmdb import load_cached
        lk = pd.read_csv(links, dtype={"tmdbId": "string"})
        pairs = [(m, int(t) if pd.notna(t) else None) for m, t in zip(lk["movieId"], lk["tmdbId"])]
        meta, recent = load_cached(pairs, tmdb_cache)
        if meta or recent:
            return meta, f"TMDB API cache ({len(meta)} MovieLens films, {len(recent)} recent releases)", recent
    return None, "none", []


def load_dotenv(path: Path | None = None) -> None:
    """Read KEY=VALUE lines from backend/.env into the environment (real env vars win)."""
    import os
    path = path or Path(__file__).resolve().parents[1] / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(prog="cineverse_ml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("--zip", type=Path)
    p_ing.add_argument("--raw-dir", type=Path)
    p_syn = sub.add_parser("synthetic")
    p_syn.add_argument("--movies", type=int, default=1400)
    p_syn.add_argument("--users", type=int, default=650)
    p_tm = sub.add_parser("enrich-tmdb")
    p_tm.add_argument("--raw-dir", type=Path)
    p_tm.add_argument("--min-ratings", type=int, default=20, help="only fetch movies in the modelled catalogue")
    p_tm.add_argument("--refresh", action="store_true")
    p_tm.add_argument("--recent-since", help="YYYY-MM-DD; default: Jan 1 of the year the MovieLens data ends")
    p_tm.add_argument("--recent-min-votes", type=int, default=150)
    p_tm.add_argument("--recent-max", type=int, default=3000)
    p_tm.add_argument("--no-recent", action="store_true")
    sub.add_parser("train")
    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--models", default="popularity,content,item_cf,user_cf,als,hybrid")
    p_ev.add_argument("--k", type=int)
    p_ev.add_argument("--max-users", type=int)
    p_ev.add_argument("--split", choices=["global_temporal", "per_user_temporal"])
    p_ev.add_argument("--tag", default="")
    sub.add_parser("validate")
    args = ap.parse_args(argv)
    paths = get_paths()
    cfg = load_model_config()

    if args.cmd in ("ingest", "synthetic"):
        from cineverse_ml.data.movielens import acquire_zip, build_processed
        if args.cmd == "synthetic":
            from cineverse_ml.data.synthetic import generate
            raw = paths.raw / "synthetic-v1"
            if not raw.exists():
                generate(raw, args.movies, args.users)
            syn = True
        else:
            raw = acquire_zip(args.zip, paths.raw) if args.zip else args.raw_dir
            if raw is None:
                ap.error("ingest needs --zip or --raw-dir")
            syn = False
        meta, note, recent = _metadata_for(raw, paths)
        out = build_processed(raw, paths.processed, cfg, meta, synthetic=syn, metadata_source_note=note,
                              recent=recent)
        lineage = json.loads((out / "lineage.json").read_text())
        print(json.dumps({"processed": str(out), "metadata": note, **lineage["validation"]}, indent=2))
    elif args.cmd == "enrich-tmdb":
        from datetime import date, datetime, timezone
        import pandas as pd
        from cineverse_ml.data.movielens import current_processed
        from cineverse_ml.data.tmdb import enrich, fetch_recent
        pdir = current_processed(paths.processed)
        movies = pd.read_parquet(pdir / "movies.parquet")
        movies = movies[movies.get("catalog_source", pd.Series("movielens", index=movies.index)) == "movielens"]
        sel = movies[movies["rating_count"] >= args.min_ratings]
        rows = [{"movie_id": int(r.movie_id), "tmdb_id": None if pd.isna(r.tmdb_id) else int(r.tmdb_id),
                 "imdb_id": None if pd.isna(r.imdb_id) else str(r.imdb_id), "title": r.title,
                 "year": None if pd.isna(r.year) else int(r.year)} for r in sel.itertuples()]
        cache = paths.raw / "tmdb"
        cache.mkdir(parents=True, exist_ok=True)
        print(f"Step 1/2: TMDB metadata for {len(rows)} catalogue films (cached responses are reused)...")
        report = enrich(rows, cache, refresh=args.refresh)
        if not args.no_recent:
            lineage = json.loads((pdir / "lineage.json").read_text())
            last = lineage["validation"]["stats"].get("rating_max_ts")
            since = date.fromisoformat(args.recent_since) if args.recent_since else \
                date(datetime.fromtimestamp(last, timezone.utc).year, 1, 1) if last else date(2023, 1, 1)
            print(f"Step 2/2: recent releases since {since} with >= {args.recent_min_votes} TMDB votes...")
            report.update(fetch_recent(cache, since, None, args.recent_min_votes, args.recent_max,
                                       refresh=args.refresh))
        print(json.dumps(report, indent=2))
        print("Coverage: {:.1%} of catalogue films matched on TMDB; {} without an English synopsis.".format(
            1 - report["not_found"] / max(1, report["films"]), report["no_english_overview"]))
        print("Next: `ingest --raw-dir <raw dir>`, then `train`, then `python -m scripts.load_catalog`.")
    elif args.cmd == "train":
        from cineverse_ml.train import train
        train(cfg=cfg)
    elif args.cmd == "evaluate":
        from cineverse_ml.evaluation.runner import run_experiment
        ev = dict(cfg["evaluation"])
        if args.k:
            ev["k"] = args.k
        if args.max_users:
            ev["max_eval_users"] = args.max_users
        if args.split:
            ev["split"] = args.split
        cfg["evaluation"] = ev
        rec = run_experiment(cfg, [m.strip() for m in args.models.split(",") if m.strip()], tag=args.tag)
        print(json.dumps(rec["results"], indent=2))
    elif args.cmd == "validate":
        from cineverse_ml.data.movielens import current_processed
        print((current_processed(paths.processed) / "lineage.json").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())

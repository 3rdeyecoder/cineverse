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


def _metadata_for(raw_dir: Path, paths) -> tuple[dict | None, str]:
    syn = raw_dir / "synthetic_metadata.json"
    if syn.exists():
        return json.loads(syn.read_text()), "synthetic (invented)"
    links = raw_dir / "links.csv"
    tmdb_cache = paths.raw / "tmdb"
    if links.exists() and tmdb_cache.exists():
        import pandas as pd
        from cineverse_ml.data.tmdb import load_cached
        lk = pd.read_csv(links, dtype={"tmdbId": "string"}).dropna(subset=["tmdbId"])
        meta = load_cached(zip(lk["movieId"], lk["tmdbId"].astype(int)), tmdb_cache)
        if meta:
            return meta, f"TMDB API cache ({len(meta)} movies)"
    return None, "none"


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
        meta, note = _metadata_for(raw, paths)
        out = build_processed(raw, paths.processed, cfg, meta, synthetic=syn, metadata_source_note=note)
        lineage = json.loads((out / "lineage.json").read_text())
        print(json.dumps({"processed": str(out), "metadata": note, **lineage["validation"]}, indent=2))
    elif args.cmd == "enrich-tmdb":
        import pandas as pd
        from cineverse_ml.data.movielens import current_processed
        from cineverse_ml.data.tmdb import enrich
        movies = pd.read_parquet(current_processed(paths.processed) / "movies.parquet")
        sel = movies[(movies["rating_count"] >= args.min_ratings) & movies["tmdb_id"].notna()]
        print(f"Fetching TMDB metadata for {len(sel)} movies (cached responses are reused)...")
        enrich(zip(sel["movie_id"], sel["tmdb_id"].astype(int)), paths.raw / "tmdb", refresh=args.refresh)
        print("Done. Now re-run `ingest --raw-dir <raw dir>` and `train` to use the metadata.")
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

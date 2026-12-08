"""Package the active model for a hosted deployment.

    python -m scripts.package_model
    -> data/release/cineverse-model-<version>.tar.gz  (+ prints its SHA-256)

Upload it somewhere the server can download (e.g. a GitHub release) and set MODEL_URL and
MODEL_SHA256 on the server.  Contents: data/artifacts/<version>/, data/artifacts/CURRENT,
data/experiments/*.json and the MovieLens licence notice.
"""
from __future__ import annotations

import hashlib
import io
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cineverse_ml.config import get_paths  # noqa: E402

NOTICE = b"""This archive contains model artifacts derived from the MovieLens dataset
(F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
ACM TiiS 5(4)). It is redistributed under the same licence conditions: research and
non-commercial use only, with attribution, and without implying endorsement by the University
of Minnesota or GroupLens. Commercial use requires permission from GroupLens.
Metadata from TMDB: This product uses the TMDB API but is not endorsed or certified by TMDB.
"""


def main() -> None:
    paths = get_paths()
    version = (paths.artifacts / "CURRENT").read_text().strip()
    out_dir = paths.root / "release"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"cineverse-model-{version}.tar.gz"
    with tarfile.open(out, "w:gz") as tar:
        tar.add(paths.artifacts / version, arcname=f"artifacts/{version}")
        tar.add(paths.artifacts / "CURRENT", arcname="artifacts/CURRENT")
        for f in sorted(paths.experiments.glob("exp-*.json")):
            tar.add(f, arcname=f"experiments/{f.name}")
        info = tarfile.TarInfo("artifacts/DATA_LICENSE_NOTICE.txt")
        info.size = len(NOTICE)
        tar.addfile(info, io.BytesIO(NOTICE))
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"{out}\n{out.stat().st_size / 1e6:.0f} MB\nMODEL_SHA256={digest}")


if __name__ == "__main__":
    main()

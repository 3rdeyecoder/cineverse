"""Holds the active model bundle in memory (loaded once at startup, read-only afterwards)."""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from cineverse_ml.config import load_model_config
from cineverse_ml.dna.lexicon import DNA_DIMENSIONS, DNA_KEYS
from cineverse_ml.train import ModelBundle, apply_online_config, load_bundle

log = logging.getLogger("cineverse.models")
PROVENANCE = {2: "observed", 1: "estimated", 0: "none"}


class ModelStore:
    def __init__(self):
        self._bundle: ModelBundle | None = None
        self._lock = threading.Lock()
        self.error: str | None = None
        self.index: dict[int, int] = {}

    def load(self, path: str | None = None) -> None:
        with self._lock:
            try:
                b = load_bundle(Path(path) if path else None)
                apply_online_config(b, load_model_config())
                self.index = b.index_of()
                self._bundle = b
                b.recommender()
                b.search_engine()
                self.error = None
                log.info(f"model {b.version} loaded ({len(self.index)} movies)")
            except FileNotFoundError as exc:
                self.error = str(exc)
                log.warning(f"no model loaded: {exc}")

    @property
    def ready(self) -> bool:
        return self._bundle is not None

    @property
    def bundle(self) -> ModelBundle:
        if self._bundle is None:
            raise RuntimeError(self.error or "model not loaded")
        return self._bundle

    def set_bundle(self, b: ModelBundle) -> None:   # tests
        apply_online_config(b, b.config)
        self._bundle, self.index = b, b.index_of()

    # helpers ---------------------------------------------------------------
    def idx(self, movie_id: int) -> int | None:
        return self.index.get(int(movie_id))

    def movie_id(self, i: int) -> int:
        return int(self.bundle.catalog["movie_id"].iat[i])

    def dna(self, i: int) -> list[dict]:
        b = self.bundle
        return [{"key": d.key, "label": d.label, "score": round(float(b.dna.scores[i, j]), 3),
                 "provenance": PROVENANCE[int(b.dna.provenance[i, j])]} for j, d in enumerate(DNA_DIMENSIONS)]

    def dna_scores(self, i: int) -> dict[str, float]:
        """Compact {dimension: score} for the DNA spectrum on movie cards (0 when there is no evidence)."""
        b = self.bundle
        return {k: (round(float(b.dna.scores[i, j]), 2) if b.dna.provenance[i, j] > 0 else 0.0)
                for j, k in enumerate(DNA_KEYS)}

    def top_traits(self, i: int, n: int = 2, threshold: float = 0.6) -> list[str]:
        b = self.bundle
        s = b.dna.scores[i]
        order = np.argsort(-s)
        return [DNA_DIMENSIONS[j].label for j in order[:n] if s[j] >= threshold and b.dna.provenance[i, j] > 0]

    def cluster_of(self, i: int) -> dict | None:
        c = int(self.bundle.clusters["cluster_of"][i])
        if c < 0:
            return None
        d = next((x for x in self.bundle.cluster_descriptions if x["id"] == c), None)
        return {"id": c, "label": d["label"] if d else f"Group {c + 1}"}

    @staticmethod
    def dna_keys() -> tuple[str, ...]:
        return DNA_KEYS


store = ModelStore()


def download_model(url: str, sha256: str | None = None) -> None:
    """Fetch a packaged model (tar.gz of data/artifacts/<version> + experiments) into the data directory."""
    import hashlib
    import tarfile
    import tempfile
    import httpx
    from cineverse_ml.config import get_paths
    paths = get_paths()
    log.info(f"downloading model from {url}")
    h = hashlib.sha256()
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        with httpx.stream("GET", url, follow_redirects=True, timeout=300) as r:
            r.raise_for_status()
            for chunk in r.iter_bytes(1 << 20):
                tmp.write(chunk)
                h.update(chunk)
        tmp_path = tmp.name
    if sha256 and h.hexdigest() != sha256.lower():
        raise RuntimeError("downloaded model does not match MODEL_SHA256")
    with tarfile.open(tmp_path) as tar:
        tar.extractall(paths.root, filter="data")      # 'data' filter blocks path traversal
    Path(tmp_path).unlink(missing_ok=True)
    log.info("model downloaded")


def ensure_catalog_loaded() -> None:
    """Upsert the catalogue if the database has not registered the active model version yet."""
    from sqlalchemy import select
    from app.db.models import ModelVersion
    from app.db.session import get_sessionmaker
    with get_sessionmaker()() as db:
        active = db.scalar(select(ModelVersion).where(ModelVersion.version == store.bundle.version,
                                                      ModelVersion.is_active.is_(True)))
    if active is None:
        from scripts.load_catalog import load
        log.info("loading catalogue into the database (first start for this model version)")
        load(bundle=store.bundle)


def init_models() -> None:
    s = get_settings()
    if not s.load_model_on_startup:
        return
    from cineverse_ml.config import get_paths
    if s.model_url and not (get_paths().artifacts / "CURRENT").exists():
        download_model(s.model_url, s.model_sha256)
    store.load(s.model_dir)
    if store.ready and s.auto_load_catalog:
        ensure_catalog_loaded()

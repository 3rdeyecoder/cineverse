"""Paths and model configuration shared by every offline pipeline stage.

The data directory layout (never overwrite anything under raw/):

    data/
      raw/<dataset_name>/...          untouched source files (MovieLens zip contents, TMDB JSON cache)
      processed/<dataset_version>/... cleaned, validated parquet tables
      artifacts/<model_version>/...   trained model bundles consumed by the API
      experiments/*.json              offline evaluation records
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent


def _data_dir() -> Path:
    return Path(os.environ.get("CINEVERSE_DATA_DIR", PROJECT_DIR / "data")).resolve()


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def processed(self) -> Path:
        return self.root / "processed"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def experiments(self) -> Path:
        return self.root / "experiments"

    def ensure(self) -> "Paths":
        for p in (self.raw, self.processed, self.artifacts, self.experiments):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths() -> Paths:
    return Paths(_data_dir()).ensure()


CONFIG_PATH = Path(os.environ.get("CINEVERSE_MODEL_CONFIG", BACKEND_DIR / "config" / "model_config.json"))


def load_model_config(path: Path | None = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def config_hash(cfg: dict[str, Any]) -> str:
    """Stable short hash so experiments can record exactly which configuration produced them."""
    payload = json.dumps(cfg, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:10]

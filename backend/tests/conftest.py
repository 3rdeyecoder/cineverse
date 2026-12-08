"""Shared fixtures.

The suite runs against a real PostgreSQL database (`cineverse_test` by default, override
with TEST_DATABASE_URL) and a model bundle trained on the synthetic MovieLens-format
dataset in a temporary data directory, so tests never touch real data or artifacts.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="cineverse-test-"))
os.environ["ENVIRONMENT"] = "test"
os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://cineverse:cineverse_dev@localhost:5432/cineverse_test")
os.environ["CINEVERSE_DATA_DIR"] = str(_TMP / "data")
os.environ["LOAD_MODEL_ON_STARTUP"] = "false"
os.environ["JWT_SECRET"] = "test-secret-" + "x" * 40

BACKEND = Path(__file__).resolve().parents[1]


def test_config() -> dict:
    cfg = json.loads((BACKEND / "config" / "model_config.json").read_text())
    cfg["catalog"]["min_ratings"] = 5
    cfg["training"]["max_users"] = None
    cfg["als"]["iterations"] = 6
    cfg["clustering"].update({"k_min": 4, "k_max": 6})
    cfg["evaluation"].update({"population_users": 400, "max_eval_users": 120})
    cfg["ncf"].update({"max_epochs": 2, "batch_size": 512})
    return cfg


@pytest.fixture(scope="session")
def cfg() -> dict:
    return test_config()


@pytest.fixture(scope="session")
def processed(cfg):
    from cineverse_ml.config import get_paths
    from cineverse_ml.data.movielens import build_processed
    from cineverse_ml.data.synthetic import generate
    paths = get_paths()
    raw = generate(paths.raw / "synthetic-v1", n_movies=500, n_users=400, seed=11)
    meta = json.loads((raw / "synthetic_metadata.json").read_text())
    return build_processed(raw, paths.processed, cfg, meta, synthetic=True, metadata_source_note="synthetic")


@pytest.fixture(scope="session")
def bundle(processed, cfg):
    from cineverse_ml.train import train
    return train(processed, cfg, verbose=False)


@pytest.fixture(scope="session")
def database(bundle):
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import text
    from app.db.session import get_engine
    with get_engine().begin() as c:
        c.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public;"))
    acfg = Config(str(BACKEND / "alembic.ini"))
    acfg.set_main_option("script_location", str(BACKEND / "alembic"))
    command.upgrade(acfg, "head")
    from scripts.load_catalog import load
    load()
    return True


@pytest.fixture(scope="session")
def app(database, bundle):
    from app.main import create_app
    from app.services.model_store import store
    store.set_bundle(bundle)
    return create_app()


@pytest.fixture()
def client(app):
    from fastapi.testclient import TestClient
    from app.core.observability import limiter
    limiter.reset()
    with TestClient(app) as c:
        yield c


_counter = iter(range(10_000))


@pytest.fixture()
def user(client):
    """Registers a fresh user; returns (client with auth header, user json, password)."""
    n = next(_counter)
    pw = "Sup3rSecretPass"
    r = client.post("/api/v1/auth/register", json={"email": f"user{n}_{os.getpid()}@example.com", "password": pw,
                                                  "display_name": f"Tester {n}"})
    assert r.status_code == 201, r.text
    body = r.json()
    client.headers["Authorization"] = f"Bearer {body['access_token']}"
    return client, body["user"], pw

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DB_DIR = ROOT_DIR / "db"
DB_PATH = DB_DIR / "alpha_store.sqlite3"


def _ensure_db() -> None:
    DB_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS generated_alphas (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_path TEXT NOT NULL,
                alpha_hash TEXT NOT NULL UNIQUE,
                alpha_json TEXT NOT NULL,
                stage TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS submission_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_path TEXT,
                batch_hash TEXT NOT NULL UNIQUE,
                batch_json TEXT NOT NULL,
                response_status INTEGER,
                response_body TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.commit()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def record_generated_alpha(source_path: str, alpha: dict, stage: str) -> None:
    _ensure_db()
    alpha_json = json.dumps(alpha, ensure_ascii=False, sort_keys=True)
    alpha_hash = _stable_hash({"source_path": source_path, "stage": stage, "alpha": alpha})

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO generated_alphas (
                source_path, alpha_hash, alpha_json, stage, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (source_path, alpha_hash, alpha_json, stage, _utc_now()),
        )
        connection.commit()


def record_submission_result(source_path: str | None, payload: list[dict], response_status: int | None, response_body: str | None) -> None:
    _ensure_db()
    batch_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    batch_hash = _stable_hash({"source_path": source_path, "payload": payload, "status": response_status, "response": response_body})

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO submission_results (
                source_path, batch_hash, batch_json, response_status, response_body, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (source_path, batch_hash, batch_json, response_status, response_body, _utc_now()),
        )
        connection.commit()
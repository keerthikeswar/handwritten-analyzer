import sqlite3
from pathlib import Path

import pandas as pd


DB_PATH = Path("database/predictions.db")


def init_db(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                character TEXT NOT NULL,
                confidence REAL NOT NULL,
                source TEXT NOT NULL,
                model_name TEXT NOT NULL
            )
            """
        )


def add_prediction(
    character: str,
    confidence: float,
    source: str,
    model_name: str,
    created_at: str,
    db_path: Path = DB_PATH,
) -> None:
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO predictions (created_at, character, confidence, source, model_name)
            VALUES (?, ?, ?, ?, ?)
            """,
            (created_at, character, confidence, source, model_name),
        )


def fetch_predictions(db_path: Path = DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT
                created_at AS Date,
                character AS Character,
                confidence AS Confidence,
                source AS Source,
                model_name AS Model
            FROM predictions
            ORDER BY id DESC
            """,
            conn,
        )

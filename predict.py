"""Batch prediction: read input_data -> run model -> write to predictions."""
import sqlite3
from datetime import datetime
from pathlib import Path

import joblib

BASE = Path(__file__).parent
DB_PATH = BASE / "database.db"
MODEL_PATH = BASE / "model.pkl"


def run():
    # 1. Connect to the database
    conn = sqlite3.connect(DB_PATH)

    # 2. Read input data
    rows = conn.execute(
        "SELECT id, sepal_length, sepal_width, petal_length, petal_width FROM input_data"
    ).fetchall()
    ids = [row[0] for row in rows]
    features = [row[1:] for row in rows]

    # 3. Load the trained model
    model = joblib.load(MODEL_PATH)

    # 4. Generate predictions
    preds = model.predict(features)

    # 5. Write results into the predictions table
    now = datetime.now().isoformat(sep=" ", timespec="seconds")
    conn.executemany(
        "INSERT OR REPLACE INTO predictions (id, prediction, prediction_timestamp) "
        "VALUES (?, ?, ?)",
        [(i, str(p), now) for i, p in zip(ids, preds)],
    )
    conn.commit()
    conn.close()

    print(f"[{now}] Saved {len(ids)} predictions")


if __name__ == "__main__":
    run()

"""Create the SQLite database and fill input_data with the Iris dataset."""
import sqlite3
from pathlib import Path

from sklearn.datasets import load_iris

DB_PATH = Path(__file__).parent / "database.db"

X = load_iris().data

conn = sqlite3.connect(DB_PATH)

conn.execute("""
CREATE TABLE IF NOT EXISTS input_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sepal_length REAL,
    sepal_width REAL,
    petal_length REAL,
    petal_width REAL
)
""")

conn.execute("""
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY,
    prediction TEXT,
    prediction_timestamp TEXT
)
""")

conn.execute("DELETE FROM input_data")
conn.executemany(
    "INSERT INTO input_data (sepal_length, sepal_width, petal_length, petal_width) "
    "VALUES (?, ?, ?, ?)",
    X.tolist(),
)
conn.commit()
conn.close()

print(f"Database ready: {len(X)} rows in input_data")

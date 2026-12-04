# Practical Task 7: Batch Prediction Pipeline

A simple batch prediction system:

1. Reads input data from a SQLite database
2. Runs a trained ML model (Random Forest on the Iris dataset)
3. Stores predictions back in the database
4. Runs automatically every 5 minutes

## Project structure

| File | What it does |
|---|---|
| `setup_db.py` | Creates `database.db` with `input_data` and `predictions` tables and loads the Iris features into `input_data` |
| `train.py` | Trains the model and saves it to `model.pkl` |
| `predict.py` | Batch prediction script: connects to the DB, reads input, loads the model, predicts and writes to `predictions` |
| `scheduler.py` | Runs `predict.py` every 5 minutes (Python scheduler) |

## Database

**input_data**

| id | sepal_length | sepal_width | petal_length | petal_width |
|---|---|---|---|---|

**predictions**

| id | prediction | prediction_timestamp |
|---|---|---|

`predictions.id` matches `input_data.id`. Each run refreshes the prediction and its timestamp.

## How to run

```bash
pip install -r requirements.txt

python setup_db.py    # 1. create DB and load data
python train.py       # 2. train and save the model
python predict.py     # 3. run one batch prediction (optional test)
python scheduler.py   # 4. run automatically every 5 minutes
```

## Alternative: cron (Linux / macOS)

Instead of `scheduler.py`, add this line with `crontab -e`:

```
*/5 * * * * cd /path/to/batch-prediction-pipeline && python3 predict.py >> cron.log 2>&1
```

## Check the results

```bash
python -c "import sqlite3; print(*sqlite3.connect('database.db').execute('SELECT * FROM predictions LIMIT 5'), sep='\n')"
```

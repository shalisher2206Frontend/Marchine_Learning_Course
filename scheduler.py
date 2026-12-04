"""Run the batch prediction every 5 minutes."""
import time

import schedule

from predict import run

schedule.every(5).minutes.do(run)

print("Scheduler started: predictions run every 5 minutes (Ctrl+C to stop)")
run()  # run once right away

while True:
    schedule.run_pending()
    time.sleep(1)

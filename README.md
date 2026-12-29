# Appointment No-Show Risk and Capacity Planning

Estimate aggregate attendance and the size of an optional reminder queue from scheduling information. No personal health history enters the model.

**On 26,451 held-out appointments the calibrated forest reached 0.278 average precision, 0.141 Brier loss, 28.1% precision and 66.7% recall. It flagged 3,254 misses and 8,343 attended visits.**

![Running dashboard](dashboard.png)

## What the analysis supports

Miss rates rose from 4.65% for same-day bookings to 32.98% for waits of at least 22 days. A flag has low precision. Budget for optional outreach and evaluate it separately before acting.

## Pipeline

```mermaid
flowchart LR
  N0["Calendar records"] --> N1["Date validation"] --> N2["Temporal partitions"] --> N3["Isotonic calibration"] --> N4["Capacity and API"]
```

Use log waiting days, a same-day flag, booking hour in UTC and visit weekday indicators. Split by visit date in 2016. Train through May 16, fit monotone isotonic calibration on May 17–23, compare calibrated models by Brier loss and maximize F1 on May 24–31, then evaluate June 1–8. Logistic, forest and XGBoost validation losses were 0.14340, 0.14299 and 0.14310. Calibration helped the forest slightly and worsened the others. Comparisons are among calibrated models. The expected number attending is the sum of one minus each estimated probability.

**Stack** — Python, SQLite, pandas, scikit-learn, XGBoost, FastAPI, Plotly, isotonic regression, precision–recall analysis, joblib.

## Data and attribution

Joni Hoppen · Medical Appointment No Shows · Kaggle CC BY-NC-SA 4.0

[Joni Hoppen, Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments) covers Brazilian bookings in 2016. The 110,527 rows and 14 columns had no blanks. Five impossible negative waits were dropped, leaving 110,522 visits and 22,314 absences. Only appointment key, scheduling and visit timestamps, recorded gender and outcome are read. The key checks duplicates and gender supports auditing. Missing dates or labels are excluded. The downloaded ZIP is temporary and no rows are published. Derived results are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

The MIT license applies to original code. Source data, model weights and applicable derivatives retain their own terms. Only use files generated in your own trusted environment.

## Run locally

From a clean checkout in Windows PowerShell, use Python 3.12 and run these commands in order.

```powershell
uv venv --python 3.12 --seed
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python pipeline.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m uvicorn app:app --port 8000
```

Install uv first or use `python -m venv .venv` with Python 3.12 instead of line one. On Linux use `python3.12 -m venv .venv` and `.venv/bin/python`. Open [the dashboard](http://127.0.0.1:8000) and [interactive API docs](http://127.0.0.1:8000/docs). Stop with Ctrl+C. The report is included for quick viewing. Run the pipeline before testing all features. Rebuild from the repository root. Restart the server after rebuilding. Only load artifacts generated locally. A Dockerfile is supplied for optional container builds. The image downloads and trains at startup. The container runs as an unprivileged user with write access to the cache and report. On a fresh start it needs network access to download and verify the training data. For a local build use the commands below. The first launch downloads the source and writes artifacts inside the disposable container.

GitHub Actions runs `python pipeline.py` before pytest. The pipeline downloads the checksum-pinned dataset and trains the model from scratch. The job checks the generated files and fails if any test skips or if `test_batch` is missing. To exercise individual and batch appointment scoring locally, run the pipeline first with network access. The files under `.cache/` stay on the runner.

```powershell
docker build -t clinic-demo .
docker run --rm -p 127.0.0.1:8000:8000 clinic-demo
```

From a second terminal run `python smoke.py` in the repository root. It waits up to ten minutes for the dashboard and report. It verifies the holdout counts, scores two synthetic slots individually and in a batch, and checks invalid input handling. The pipeline removes the downloaded appointment archive after training. GitHub Actions also checks the generated artifacts and runs pytest inside the running image.

Choose a date, then score an invented slot. POST /predict takes lead_days, weekday (Monday 0) and booking_hour (UTC). POST /batch accepts 1–500 such records. Effects are probability differences after replacing one field with its training reference. Do not supply patient information.

## Validation and scope

Local pytest run — 5 passed with warnings treated as errors. Edge was used to exercise the local interface. Hosted checks run separately. Portfolio prototype without clinical validation. Never deny care or overbook from these estimates. Full-day comparisons include bookings added during that day. They are retrospective, not forecasts made before opening. Repeated patients and a short period limit independence. False positive rates were 39.6% for F and 36.9% for M. Binary recorded groups and omitted access barriers limit the audit.

**Next experiment** — Test a capacity-constrained reminder policy on a new period using randomized outreach and include an uncalibrated challenger.

## Repository map

- `source.py` prepares a reproducible input for the pipeline.
- `pipeline.py` builds [report.json](report.json). patterns.sql aggregates waiting bands. app.py applies a fitted calibration curve.
- `app.py` serves the report and local Plotly bundle. `index.html` handles interaction and chart updates.
- `test_*.py` contains automated checks. GitHub Actions runs pytest without downloading raw data.

[Learning path](LEARNING_GUIDE.md) · [Interview practice](INTERVIEW_GUIDE.md) · [Résumé notes](RESUME_GUIDE.md)

[Karan Sampat Bise](https://github.com/Karanaldo-07) · [MIT code license](LICENSE)

**Machine Learning Project** · Personal portfolio work. AI tools supported development and documentation.

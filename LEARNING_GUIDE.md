# Learning guide · Appointment No-Show Risk and Capacity Planning

Start with Python functions, DataFrame indexing, HTTP and basic probability. Review isotonic regression, precision–recall analysis, joblib. Keep a copy of the baseline report before experimenting.

## 1. Understand the observation

[Joni Hoppen, Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments) covers Brazilian bookings in 2016. The 110,527 rows and 14 columns had no blanks. Five impossible negative waits were dropped, leaving 110,522 visits and 22,314 absences. Only appointment key, scheduling and visit timestamps, recorded gender and outcome are read. The key checks duplicates and gender supports auditing. Missing dates or labels are excluded. The downloaded ZIP is temporary and no rows are published. Derived results are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## 2. Trace the code in execution order

- `source.py` prepares a reproducible input for the pipeline.
- `pipeline.py` builds [report.json](report.json). patterns.sql aggregates waiting bands. app.py applies a fitted calibration curve.
- `app.py` serves the report and local Plotly bundle. `index.html` handles interaction and chart updates.
- `test_*.py` contains automated checks. GitHub Actions runs pytest without downloading raw data.

## 3. Work through the reasoning

Use log waiting days, a same-day flag, booking hour in UTC and visit weekday indicators. Split by visit date in 2016. Train through May 16, fit monotone isotonic calibration on May 17–23, compare calibrated models by Brier loss and maximize F1 on May 24–31, then evaluate June 1–8. Logistic, forest and XGBoost validation losses were 0.14340, 0.14299 and 0.14310. Calibration helped the forest slightly and worsened the others. Comparisons are among calibrated models. The expected number attending is the sum of one minus each estimated probability.

**7. Why omit SMS received?**

Messages can be sent after scheduling and reflect prior outreach decisions.

**8. Why avoid patient history?**

The demo can run without storing identifiers and building a patient timeline.

**9. Why exclude negative lead days?**

They invert the order of booking and attendance. A zero-day wait remains valid.

**10. What does log1p preserve?**

Zero maps to zero while large waiting times are compressed.



## 4. Run your own copy

From a clean checkout in Windows PowerShell, use Python 3.12 and run these commands in order.

```powershell
uv venv --python 3.12 --seed
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python pipeline.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m uvicorn app:app --port 8000
```

Install uv first or use `python -m venv .venv` with Python 3.12 instead of line one. On Linux use `python3.12 -m venv .venv` and `.venv/bin/python`. Open [the dashboard](http://127.0.0.1:8000) and [interactive API docs](http://127.0.0.1:8000/docs). Stop with Ctrl+C. The report is included for quick viewing. Run the pipeline before testing all features. Rebuild from the repository root. Restart the server after rebuilding. Only load artifacts generated locally. A Dockerfile is supplied for optional container builds. The image downloads and trains at startup. The container workflow starts from an empty cache and checks the trained service over HTTP. See the README for the smoke test.

Choose a date, then score an invented slot. POST /predict takes lead_days, weekday (Monday 0) and booking_hour (UTC). POST /batch accepts 1–500 such records. Effects are probability differences after replacing one field with its training reference. Do not supply patient information.

## 5. Exercises

1. Check the reported precision from the counts.
2. Compare one same-day booking and one with 30 days of lead time.
3. Replace the F1 criterion with a maximum daily queue size.
4. Test a capacity-constrained reminder policy on a new period using randomized outreach and include an uncalibrated challenger.

## Self-check

- [ ] I can sketch Calendar records → Date validation → Temporal partitions → Isotonic calibration → Capacity and API from memory.
- [ ] I can explain the denominator behind this result — On 26,451 held-out appointments the calibrated forest reached 0.278 average precision, 0.141 Brier loss, 28.1% precision and 66.7% recall. It flagged 3,254 misses and 8,343 attended visits.
- [ ] I can change one input, predict the direction of the change and test it.
- [ ] I can explain the main caveat in my own words — Portfolio prototype without clinical validation. Never deny care or overbook from these estimates. Full-day comparisons include bookings added during that day. They are retrospective, not forecasts made before opening. Repeated patients and a short period limit independence. False positive rates were 39.6% for F and 36.9% for M. Binary recorded groups and omitted access barriers limit the audit.

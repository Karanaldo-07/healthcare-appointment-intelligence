# Interview guide · Appointment No-Show Risk and Capacity Planning

## 30 seconds

Estimate aggregate attendance and the size of an optional reminder queue from scheduling information. No personal health history enters the model. On 26,451 held-out appointments the calibrated forest reached 0.278 average precision, 0.141 Brier loss, 28.1% precision and 66.7% recall. It flagged 3,254 misses and 8,343 attended visits. Miss rates rose from 4.65% for same-day bookings to 32.98% for waits of at least 22 days. A flag has low precision. Budget for optional outreach and evaluate it separately before acting.

## Two-minute walkthrough

Estimate missed appointments from scheduling signals and explore outreach workload. [Joni Hoppen, Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments) covers Brazilian bookings in 2016. The 110,527 rows and 14 columns had no blanks. Five impossible negative waits were dropped, leaving 110,522 visits and 22,314 absences. Only appointment key, scheduling and visit timestamps, recorded gender and outcome are read. The key checks duplicates and gender supports auditing. Missing dates or labels are excluded. The downloaded ZIP is temporary and no rows are published. Derived results are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Use log waiting days, a same-day flag, booking hour in UTC and visit weekday indicators. Split by visit date in 2016. Train through May 16, fit monotone isotonic calibration on May 17–23, compare calibrated models by Brier loss and maximize F1 on May 24–31, then evaluate June 1–8. Logistic, forest and XGBoost validation losses were 0.14340, 0.14299 and 0.14310. Calibration helped the forest slightly and worsened the others. Comparisons are among calibrated models. The expected number attending is the sum of one minus each estimated probability.

On 26,451 held-out appointments the calibrated forest reached 0.278 average precision, 0.141 Brier loss, 28.1% precision and 66.7% recall. It flagged 3,254 misses and 8,343 attended visits. Miss rates rose from 4.65% for same-day bookings to 32.98% for waits of at least 22 days. A flag has low precision. Budget for optional outreach and evaluate it separately before acting. Portfolio prototype without clinical validation. Never deny care or overbook from these estimates. Full-day comparisons include bookings added during that day. They are retrospective, not forecasts made before opening. Repeated patients and a short period limit independence. False positive rates were 39.6% for F and 36.9% for M. Binary recorded groups and omitted access barriers limit the audit.

I would open the application and demonstrate the following workflow. Choose a date, then score an invented slot. POST /predict takes lead_days, weekday (Monday 0) and booking_hour (UTC). POST /batch accepts 1–500 such records. Effects are probability differences after replacing one field with its training reference. Do not supply patient information.

## Trace the implementation

Calendar records → Date validation → Temporal partitions → Isotonic calibration → Capacity and API

- `source.py` prepares a reproducible input for the pipeline.
- `pipeline.py` builds [report.json](report.json). patterns.sql aggregates waiting bands. app.py applies a fitted calibration curve.
- `app.py` serves the report and local Plotly bundle. `index.html` handles interaction and chart updates.
- `test_*.py` contains automated checks. GitHub Actions runs pytest without downloading raw data.

## Questions to answer at the keyboard

**1. What decision does the application support?**

Estimate missed appointments from scheduling signals and explore outreach workload.

**2. Where does the evidence come from?**

[Joni Hoppen, Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments) covers Brazilian bookings in 2016. The 110,527 rows and 14 columns had no blanks. Five impossible negative waits were dropped, leaving 110,522 visits and 22,314 absences. Only appointment key, scheduling and visit timestamps, recorded gender and outcome are read. The key checks duplicates and gender supports auditing. Missing dates or labels are excluded. The downloaded ZIP is temporary and no rows are published. Derived results are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

**3. How does a raw observation reach the screen?**

Calendar records → Date validation → Temporal partitions → Isotonic calibration → Capacity and API. The UI reads the generated report through /report.

**4. Why use a separate pipeline?**

A dashboard interaction should not trigger a new download or change the benchmark. The saved report gives everyone the same starting point.

**5. How can you detect an upstream change?**

Compare the input provenance, schema, row counts and release identifiers before re-running. Review changes to report.json before accepting them.

**6. Why use FastAPI and Plotly together?**

FastAPI provides a typed HTTP boundary and a local JavaScript bundle. Plotly lets the reader inspect points without rerunning Python.

**7. Why omit SMS received?**

Messages can be sent after scheduling and reflect prior outreach decisions.

**8. Why avoid patient history?**

The demo can run without storing identifiers and building a patient timeline.

**9. Why exclude negative lead days?**

They invert the order of booking and attendance. A zero-day wait remains valid.

**10. What does log1p preserve?**

Zero maps to zero while large waiting times are compressed.

**11. Why encode weekday separately?**

Monday through Sunday have no natural linear risk ordering.

**12. What does an isotonic fit learn?**

A nondecreasing mapping from raw scores to observed event proportions on separate data.

**13. How do you calculate Brier loss?**

Average the squared difference between probability and binary outcome. Smaller is better.

**14. What is average precision?**

A summary of precision across recall gains as the cutoff drops.

**15. What does maximizing F1 ignore?**

Staff availability and the different consequences of false alerts and missed opportunities.

**16. Why sum probabilities?**

Expected counts add even when individual outcomes are dependent. A confidence interval would require more assumptions.

**17. How does the explanation work?**

Replace each input separately and compare scores. These differences are neither additive nor causal.

**18. How would you check fairness?**

Compare group false alerts, detection rates and calibration with uncertainty and consider missing groups.

**19. What did the measured run show?**

On 26,451 held-out appointments the calibrated forest reached 0.278 average precision, 0.141 Brier loss, 28.1% precision and 66.7% recall. It flagged 3,254 misses and 8,343 attended visits.

**20. What would you tell a stakeholder?**

Miss rates rose from 4.65% for same-day bookings to 32.98% for waits of at least 22 days. A flag has low precision. Budget for optional outreach and evaluate it separately before acting.

**21. What restricts generalization?**

Portfolio prototype without clinical validation. Never deny care or overbook from these estimates. Full-day comparisons include bookings added during that day. They are retrospective, not forecasts made before opening. Repeated patients and a short period limit independence. False positive rates were 39.6% for F and 36.9% for M. Binary recorded groups and omitted access barriers limit the audit.

**22. What alternative would you try?**

Test a capacity-constrained reminder policy on a new period using randomized outreach and include an uncalibrated challenger.

**23. How do you verify a change?**

Run pytest, rebuild the report and compare both totals and denominators against the committed result. Check the reported precision from the counts.

**24. How do you know the demo is using your new result?**

Restart the process, download /report and compare it with report.json. Compare one same-day booking and one with 30 days of lead time.

## Reproduce

From a clean checkout in Windows PowerShell, use Python 3.12 and run these commands in order.

```powershell
uv venv --python 3.12 --seed
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python pipeline.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m uvicorn app:app --port 8000
```

Install uv first or use `python -m venv .venv` with Python 3.12 instead of line one. On Linux use `python3.12 -m venv .venv` and `.venv/bin/python`. Open [the dashboard](http://127.0.0.1:8000) and [interactive API docs](http://127.0.0.1:8000/docs). Stop with Ctrl+C. The report is included for quick viewing. Run the pipeline before testing all features. Rebuild from the repository root. Restart the server after rebuilding. Only load artifacts generated locally. A Dockerfile is supplied for optional container builds. The image downloads and trains at startup. The container workflow starts from an empty cache and checks the trained service over HTTP. See the README for the smoke test.

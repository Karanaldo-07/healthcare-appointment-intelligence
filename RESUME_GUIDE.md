# Healthcare appointment attendance and capacity planning

Estimate aggregate attendance and the size of an optional reminder queue from scheduling information. No personal health history enters the model.

List under personal projects. This is AI-assisted work. Use these bullets after reproducing the results and checking that you can explain the code. No employment or production deployment is implied.

- Validated 110,527 appointment records and profiled attendance by waiting interval in SQL.
- Compared logistic regression, random forest and XGBoost across four temporal partitions.
- Built batch and individual prediction endpoints and measured 66.7% recall on 26,451 later appointments.

**Skills** — Python, SQLite, pandas, scikit-learn, XGBoost, FastAPI, Plotly, isotonic regression, precision–recall analysis, joblib.

## Evidence

On 26,451 held-out appointments the calibrated forest reached 0.278 average precision, 0.141 Brier loss, 28.1% precision and 66.7% recall. It flagged 3,254 misses and 8,343 attended visits. Portfolio prototype without clinical validation. Never deny care or overbook from these estimates. Full-day comparisons include bookings added during that day. They are retrospective, not forecasts made before opening. Repeated patients and a short period limit independence. False positive rates were 39.6% for F and 36.9% for M. Binary recorded groups and omitted access barriers limit the audit.

## Tailor the emphasis

- **Data Scientist** — Explain the calibration period and changing recall.
- **ML Engineer** — Demonstrate field validation and model loading.
- **Data Analyst** — Quantify review burden and compare wait bands.

[GitHub repository](https://github.com/Karanaldo-07/healthcare-appointment-intelligence)

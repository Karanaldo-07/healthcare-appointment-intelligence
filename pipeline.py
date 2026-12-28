"""Retrospective daily estimates. Inputs are limited to calendar and scheduling data."""

import json
import logging
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
)
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from source import CACHE, acquire


def prepare(d):
    if d.AppointmentID.duplicated().any():
        raise ValueError("Duplicate appointment")
    a = pd.to_datetime(d.AppointmentDay, utc=True, errors="coerce")
    b = pd.to_datetime(d.ScheduledDay, utc=True, errors="coerce")
    slots = pd.DataFrame(
        dict(
            day=a.dt.strftime("%Y-%m-%d"),
            lead_days=(a.dt.normalize() - b.dt.normalize()).dt.days,
            weekday=a.dt.day_of_week,
            booking_hour=b.dt.hour,
            missed=d["No-show"].map({"Yes": 1, "No": 0}),
            group=d.Gender.fillna("Unknown"),
        )
    )
    return slots.dropna().query("lead_days>=0").reset_index(drop=True)


def encode(x):
    return np.column_stack(
        [
            np.log1p(x.lead_days),
            x.lead_days.eq(0),
            x.booking_hour / 24,
            *[x.weekday.eq(k) for k in range(7)],
        ]
    )


def evaluate(y, p, t):
    tn, fp, fn, tp = map(int, confusion_matrix(y, p >= t, labels=[0, 1]).ravel())
    return dict(
        n=len(y),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=tp / max(tp + fp, 1),
        recall=tp / max(tp + fn, 1),
        fpr=fp / max(fp + tn, 1),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        brier=brier_score_loss(y, p),
        ap=average_precision_score(y, p),
    )


def threshold(y, p):
    a, b, t = precision_recall_curve(y, p)
    return float(t[np.argmax(2 * a[:-1] * b[:-1] / np.maximum(a[:-1] + b[:-1], 1e-9))])


def score(bundle, frame):
    model, cal, cut, ref = bundle

    def predict(x):
        return cal.predict(model.predict_proba(encode(x))[:, 1])

    p = predict(frame)
    effects = {k: p - predict(frame.assign(**{k: v})) for k, v in ref.items()}
    return [
        dict(
            probability=float(v),
            review=bool(v >= cut),
            differences={k: float(e[i]) for k, e in effects.items()},
        )
        for i, v in enumerate(p)
    ]


def fit(df):
    train, cal, val, test = [
        df[(df.day >= l) & (df.day < r)]
        for l, r in zip(
            ["2016-04-29", "2016-05-17", "2016-05-24", "2016-06-01"],
            ["2016-05-17", "2016-05-24", "2016-06-01", "2016-06-09"],
        )
    ]
    options = {
        "Logistic": LogisticRegression(max_iter=500),
        "Forest": RandomForestClassifier(
            n_estimators=60, min_samples_leaf=60, random_state=42, n_jobs=2
        ),
        "XGBoost": XGBClassifier(
            n_estimators=70, max_depth=4, learning_rate=0.08, n_jobs=2, random_state=42
        ),
    }
    checks = {}
    bundles = {}
    for name, model in options.items():
        logging.info("Fitting %s", name)
        model.fit(encode(train), train.missed)
        scale = IsotonicRegression(out_of_bounds="clip").fit(
            model.predict_proba(encode(cal))[:, 1], cal.missed
        )
        raw = model.predict_proba(encode(val))[:, 1]
        prob = scale.predict(raw)
        t = threshold(val.missed, prob)
        checks[name] = dict(
            raw_brier=brier_score_loss(val.missed, raw),
            cut=t,
            **evaluate(val.missed, prob, t),
        )
        bundles[name] = (
            model,
            scale,
            t,
            dict(
                lead_days=int(train.lead_days.median()),
                weekday=int(train.weekday.mode()[0]),
                booking_hour=int(train.booking_hour.median()),
            ),
        )
    best = min(options, key=lambda k: checks[k]["brier"])
    m, c, t, ref = bundles[best]
    joblib.dump(bundles[best], CACHE / "model.joblib")
    p = c.predict(m.predict_proba(encode(test))[:, 1])
    groups = {
        g: evaluate(z.missed, p[test.group == g], t)
        for g, z in test.groupby("group")
        if len(z) >= 100
    }
    daily = (
        test.assign(expected=p, flags=(p >= t))
        .groupby("day")
        .agg(
            booked=("missed", "size"),
            actual=("missed", "sum"),
            expected=("expected", "sum"),
            flags=("flags", "sum"),
        )
        .reset_index()
    )
    with sqlite3.connect(":memory:") as db:
        df.to_sql("bookings", db, index=False)
        waits = pd.read_sql_query(Path("patterns.sql").read_text(), db).to_dict(
            "records"
        )
    return dict(
        n=len(df),
        missed=int(df.missed.sum()),
        sizes=list(map(len, [train, cal, val, test])),
        waits=waits,
        validation=checks,
        model=best,
        reference=ref,
        test=evaluate(test.missed, p, t),
        groups=groups,
        daily=daily.to_dict("records"),
        curve=[
            dict(cut=v, **evaluate(test.missed, p, v))
            for v in sorted(set([t] + list(np.unique(p))))
        ],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Avoid durable storage of row-level health data.
    try:
        raw = pd.read_csv(
            acquire(),
            compression="zip",
            usecols=[
                "AppointmentID",
                "AppointmentDay",
                "ScheduledDay",
                "No-show",
                "Gender",
            ],
        )
        with threadpool_limits(limits=2):
            report = fit(prepare(raw))
        Path("report.json").write_text(json.dumps(report, indent=2))
        print({k: v for k, v in report.items() if k not in ["daily", "curve"]})
    finally:
        (CACHE / "source").unlink(missing_ok=True)

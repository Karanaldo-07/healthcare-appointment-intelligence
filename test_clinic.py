import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import CACHE, app
from pipeline import encode, prepare, threshold

client = TestClient(app)
row = dict(weekday=3, booking_hour=11, lead_days=5)


def test_privacy_and_dates():
    raw = pd.DataFrame(
        dict(
            AppointmentID=[1, 2, 3],
            AppointmentDay=["2016-06-01"] * 3,
            ScheduledDay=["2016-05-29", "2016-06-02", None],
            Gender=["F", "M", "F"],
            **{"No-show": ["Yes", "No", "No"]},
        )
    )
    x = prepare(raw)
    assert x.lead_days.tolist() == [3] and x.missed.tolist() == [1]
    assert np.array_equal(encode(x), encode(x.assign(group="M", missed=0)))
    with pytest.raises(ValueError):
        prepare(pd.concat([raw, raw]))


def test_cut():
    assert threshold([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.5]) == 0.3


def test_contract():
    for x in [dict(lead_days=-1), dict(name="example"), dict(booking_hour=24)]:
        assert client.post("/predict", json=row | x).status_code == 422
    assert client.post("/batch", json=[]).status_code == 422


def test_dashboard():
    d = client.get("/report").json()
    assert (
        sum(r["booked"] for r in d["daily"])
        == d["test"]["n"]
        == sum(v["n"] for v in d["groups"].values())
    )
    assert sum(v["absent"] for v in d["waits"]) == d["missed"]
    assert d["model"] == min(d["validation"], key=lambda k: d["validation"][k]["brier"])


@pytest.mark.skipif(not (CACHE / "model.joblib").exists(), reason="train locally")
def test_batch():
    r = client.post("/predict", json=row).json()
    assert 0 <= r["probability"] <= 1 and set(r["differences"]) == set(row)
    assert client.post("/batch", json=[row] * 2).json() == [r, r]

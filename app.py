from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Attendance and capacity planning")


@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/plotly.js")
def plotly():
    return Response(get_plotlyjs(), media_type="application/javascript")


@app.get("/report")
def report():
    path = ROOT / "report.json"
    if not path.exists():
        raise HTTPException(503, "Run python pipeline.py")
    return FileResponse(path)


from functools import lru_cache

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from pipeline import CACHE, score


class Slot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    lead_days: int = Field(ge=0, le=365)
    weekday: int = Field(ge=0, le=6)
    booking_hour: int = Field(ge=0, le=23)


@lru_cache
def model():
    p = CACHE / "model.joblib"
    if not p.exists():
        raise HTTPException(503, "Run pipeline.py first")
    return joblib.load(p)


@app.post("/batch")
def batch(rows: list[Slot]):
    if not 1 <= len(rows) <= 500:
        raise HTTPException(422, "Supply 1–500 bookings")
    return score(model(), pd.DataFrame([x.model_dump() for x in rows]))


@app.post("/predict")
def predict(row: Slot):
    return batch([row])[0]

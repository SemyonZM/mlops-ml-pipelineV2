import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, FiniteFloat, NonNegativeFloat


class Listing(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    latitude: FiniteFloat
    longitude: FiniteFloat
    accommodates: NonNegativeFloat
    bathrooms: NonNegativeFloat | None = None
    bedrooms: NonNegativeFloat | None = None
    beds: NonNegativeFloat | None = None
    minimum_nights: NonNegativeFloat | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app):
    path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    with path.open("rb") as f:
        app.state.model = pickle.load(f)
    yield


app = FastAPI(title="Прогноз цены аренды", lifespan=lifespan)


@app.post("/predict")
def predict(row: Listing, request: Request):
    df = pd.DataFrame([row.model_dump()])
    pred = request.app.state.model.predict(df)
    return {"prediction": float(pred[0])}

import pickle
from io import BytesIO
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import train
from api import app
from data import read_s3_csv


@pytest.fixture
def df():
    return pd.DataFrame({
        "listing_id": [1, 1, 2, 3, 4, 5],
        "latitude": [51.51, 51.51, 51.52, 51.50, 51.49, 51.53],
        "longitude": [-0.14, -0.14, -0.12, -0.15, -0.11, -0.13],
        "accommodates": [2, 2, 4, 1, 3, 2],
        "bathrooms": [1, 1, 2, 1, 1, 1],
        "bedrooms": [1, 1, 2, None, 2, 1],
        "beds": [1, 1, 2, 1, 2, 1],
        "minimum_nights": [2, 2, 3, 1, 2, 1],
        "neighbourhood_cleansed": ["Camden", "Camden", "Brent", "Brent", "Camden", "Brent"],
        "property_type": ["Flat", "Flat", "House", "Flat", "House", "Flat"],
        "room_type": ["Entire home/apt", "Entire home/apt", "Entire home/apt",
                      "Private room", "Entire home/apt", "Private room"],
        "price": [120, 130, 210, 80, 175, 95]
    })


@pytest.fixture
def model(df):
    x = df[train.NUM_COLS + train.CAT_COLS]
    pipe = train.make_pipeline(n_estimators=5, max_depth=3)
    pipe.fit(x, df["price"])
    return pipe


def test_data(df):
    csv = df.to_csv(index=False).encode()
    with patch("data.boto3.client") as client:
        client.return_value.get_object.return_value = {"Body": BytesIO(csv)}
        data = read_s3_csv("test-bucket", "rent.csv")

    x_train, x_test, y_train, y_test = train.split_data(data)
    ids1 = data.loc[x_train.index, "listing_id"]
    ids2 = data.loc[x_test.index, "listing_id"]
    assert len(y_train) + len(y_test) == len(df)
    assert set(ids1).isdisjoint(ids2)


def test_pipeline(df, model):
    x = df[train.NUM_COLS + train.CAT_COLS]
    x2 = model.named_steps["prep"].transform(x)
    assert not np.isnan(x2).any()
    assert len(model.predict(x)) == len(x)


def test_save_model(df, model, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    monkeypatch.setattr(train, "MODEL_PATH", path)
    x = df[train.NUM_COLS + train.CAT_COLS]
    pred = model.predict(x)
    train.save_model(model)

    with path.open("rb") as f:
        model2 = pickle.load(f)

    np.testing.assert_array_equal(pred, model2.predict(x))


def test_api(df, model, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    monkeypatch.setattr(train, "MODEL_PATH", path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    train.save_model(model)

    x = df[train.NUM_COLS + train.CAT_COLS].head(1)
    with TestClient(app) as client:
        res = client.post("/predict", json=x.iloc[0].to_dict())

    assert res.status_code == 200
    assert res.json()["prediction"] == model.predict(x)[0]

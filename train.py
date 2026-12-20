import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data import S3_BUCKET, S3_KEY, read_s3_csv


MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
NUM_COLS = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CAT_COLS = ["neighbourhood_cleansed", "property_type", "room_type"]


def split_data(df):
    df = df.copy()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    for col in NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["price", "listing_id"])
    df = df[df["price"] > 0]
    x = df[NUM_COLS + CAT_COLS]
    y = df["price"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(x, y, groups=df["listing_id"]))
    return x.iloc[train_idx], x.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]


def make_prep():
    cat_prep = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_COLS),
        ("cat", cat_prep, CAT_COLS),
    ])


def make_pipeline(n_estimators=100, max_depth=12):
    model = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth, random_state=42
    )
    return Pipeline([
        ("prep", make_prep()),
        ("model", model),
    ])


def print_metrics(y_test, pred):
    print(f"MAE: {mean_absolute_error(y_test, pred):.3f}")
    print(f"RMSE: {root_mean_squared_error(y_test, pred):.3f}")


def save_model(model):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    f = NamedTemporaryFile(dir=MODEL_PATH.parent, suffix=".tmp", delete=False)
    temp_path = Path(f.name)
    try:
        with f:
            pickle.dump(model, f)
        temp_path.replace(MODEL_PATH)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Модель сохранена в {MODEL_PATH}")


def main():
    df = read_s3_csv(S3_BUCKET, S3_KEY)
    x_train, x_test, y_train, y_test = split_data(df)
    model = make_pipeline()
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    print(f"Строк: {len(df)}, train: {len(x_train)}, test: {len(x_test)}")
    print_metrics(y_test, pred)
    save_model(model)


if __name__ == "__main__":
    main()

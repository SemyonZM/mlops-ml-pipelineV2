import os
from contextlib import closing
from pathlib import Path

import boto3
import pandas as pd
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"), encoding="utf-8-sig")

S3_BUCKET = os.getenv("S3_BUCKET")
S3_KEY = os.getenv("S3_KEY")


def read_s3_csv(bucket, key):
    if not bucket or not key:
        raise ValueError("Укажите S3_BUCKET и S3_KEY в файле .env")

    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL") or "https://storage.yandexcloud.net",
        region_name=os.getenv("AWS_DEFAULT_REGION") or "ru-central1",
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    with closing(response["Body"]) as body:
        return pd.read_csv(body)

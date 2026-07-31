import pandas as pd
from pandas import DataFrame


def load_mfp(path: str = "data/mfp-diaries.parquet") -> DataFrame:
    df = pd.read_parquet(path)

    df = clean_data(df)
    return df


def clean_data(df: DataFrame) -> DataFrame:
    num_cols = df.select_dtypes(include="number").columns.tolist()
    df = df[(df[num_cols] >= 0).all(axis=1)].copy()
    df = df.reset_index(drop=True)

    return df



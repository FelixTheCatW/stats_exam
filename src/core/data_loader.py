import pandas as pd
from pandas import DataFrame

from src.core.stats import *


def load_mfp(path: str = "data/mfp-diaries.parquet") -> DataFrame:
    df = pd.read_parquet(path)    
       
    df = clean_data(df)
    
    print(df.shape)
    print(df.describe())
    
    return df

def clean_data(df: DataFrame) -> DataFrame:
    num_cols = df.select_dtypes(include="number").columns.tolist()
    df = df[(df[num_cols] >= 0).all(axis=1)].copy()    
    df = df.reset_index(drop=True)
    
    return df

def df_describe(df: DataFrame):
    cols = df.select_dtypes(include="number").columns.tolist()
    k = round(len(df) * 0.1)
    stats_results = {}
    for col in cols:        
        values = df[col].tolist()
        stats_results[col] = describe(values)        
        stats_results[col]["trimmed_mean"] = trimmed_mean(values, k)
    
    with open("reports/describe.txt", "w", encoding="utf-8") as f:
        f.write("Описательная статистика по дням\n")
        f.write("=" * 50 + "\n")

        for nut, d in stats_results.items():
            f.write(f"\n{nut.upper()}:\n")
            for k, v in d.items():
                f.write(f"  {k}: {v:.2f}\n")

    print("Статистика сохранена в reports/describe.txt")

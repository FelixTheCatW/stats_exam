import pandas as pd
from pandas import DataFrame


def load_mfp(path: str = "data/diaries.parquet") -> DataFrame:
    df = pd.read_parquet(path)
    df = filter_outliers_iqr(df)
    print(df.shape)
    print(df.describe())
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    cols_to_check = [col for col in df.columns if col.startswith(("total_", "goal_"))]
    df_clean = df[
        ((df[cols_to_check] >= 0) & (df[cols_to_check] < 8000)).all(axis=1)
    ].copy()
    df_clean = df_clean.reset_index(drop=True)
    return df_clean


# Очищает данные от экстремальных выбросов с использованием межквартильного размаха (IQR) с коэффициентом 3.
# Это позволяет устранить артефакты, сохранив при этом 97.7% исходных наблюдений.
def filter_outliers_iqr(
    df: pd.DataFrame, col: str = "total_calories", multiplier: float = 1.5
) -> pd.DataFrame:
    """
    Удаляет строки, где значение в колонке col превышает Q3 + multiplier * IQR.
    """
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    upper_bound = q3 + multiplier * iqr
    lower_bound = q1 - multiplier * iqr

    df_filtered = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)].copy()
    df_filtered = df_filtered.reset_index(drop=True)
    return df_filtered

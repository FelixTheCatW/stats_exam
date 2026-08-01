from pandas import DataFrame

_NUMBER_COLUMNS = None
from src.core.stats import *


def get_number_columns(df: DataFrame) -> list[str]:
    global _NUMBER_COLUMNS
    if _NUMBER_COLUMNS is None:
        _NUMBER_COLUMNS = df.select_dtypes(include="number").columns.tolist()
        if "user_id" in _NUMBER_COLUMNS:
            _NUMBER_COLUMNS.remove("user_id")
    return _NUMBER_COLUMNS


def df_describe(df: DataFrame):
    num_cols = get_number_columns(df)
    stats_results = {}
    for col in num_cols:
        values = df[col].tolist()
        stats_results[col] = describe(values)

    report = []
    try:
        for nut, d in stats_results.items():
            report.append(f"{nut.upper()}:")
            for k, v in d.items():
                display_val = v
                if isinstance(v, float):
                    display_val = format(v, ".2f")
                report.append(f"\t{k}: {display_val}")

    except Exception:
        print("Error", nut, d)

    with open("reports/describe.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print("Статистика сохранена в reports/describe.txt")

    return stats_results

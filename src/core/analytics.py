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


def cov_sample(x_values, y_values) -> float:

    # Проверяем, что массивы имеют одинаковую длину.
    if len(x_values) != len(y_values):
        raise ValueError("cov_sample: lengths differ")

    # TODO: посчитайте количество пар.
    n = len(x_values)

    # Для ковариации нужно минимум 2 пары.
    if n < 2:
        raise ValueError("cov_sample: need >= 2")

    # TODO: посчитайте среднее x.
    mx = mean(x_values)

    # TODO: посчитайте среднее y.
    my = mean(y_values)

    # Создаём переменную для суммы произведений отклонений.
    deviation_product_sum = 0.0

    # zip(x_values, y_values) даёт пары xi, yi.
    for xi, yi in zip(x_values, y_values):
        # TODO: посчитайте произведение отклонений и добавьте к сумме.
        deviation_product_sum += (xi - mx) * (yi - my)

    # TODO: разделите на n - 1.
    result = deviation_product_sum / (n - 1)

    # Возвращаем результат.
    return result


def corr_pearson(x_values, y_values) -> float:

    # TODO: посчитайте стандартное отклонение x.
    sx = std_sample(x_values)

    # TODO: посчитайте стандартное отклонение y.
    sy = std_sample(y_values)

    # Если одно из стандартных отклонений равно 0,
    # корреляция не определена.
    if sx == 0 or sy == 0:
        raise ValueError("corr_pearson: std is zero")

    # TODO: посчитайте ковариацию.
    covariance = cov_sample(x_values, y_values)

    # TODO: разделите ковариацию на произведение стандартных отклонений.
    result = covariance / (sx * sy)

    # Возвращаем корреляцию.
    return result

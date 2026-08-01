def trimmed_mean(values: list[float], k: int = 1) -> float:
    """Усечённое среднее: убрать k минимальных и k максимальных."""
    n = len(values)
    if n == 0:
        raise ValueError("trimmed_mean: empty list")
    if 2 * k >= n:
        raise ValueError("trimmed_mean: k too large")

    s = sorted(values)
    core = s[k : n - k]
    return mean(core)


def std_sample(values: list[float]) -> float:
    """Выборочное стандартное отклонение."""
    if len(values) <= 2:
        return 0
    return variance_sample(values) ** 0.5


def variance_sample(values: list[float]) -> float:
    """Выборочная дисперсия (деление на n-1)."""
    n = len(values)
    if n < 2:
        raise ValueError("variance_sample: need at least 2 values")

    m = mean(values)
    return sum((x - m) ** 2 for x in values) / (n - 1)


def median(values: list[float]) -> float:
    """Медиана. Требует непустой список."""
    if len(values) == 0:
        raise ValueError("median: empty list")

    sorted_values = sorted(values)
    n = len(sorted_values)
    mid = n // 2
    if n % 2 == 1:
        return float(sorted_values[mid])
    else:
        return (sorted_values[mid - 1] + sorted_values[mid]) / 2


def sem(values) -> float:
    """
    Стандартная ошибка среднего (Standard Error of the Mean).
    SEM = std_sample / sqrt(n)
    """
    n = len(values)
    if n < 2:
        raise ValueError("sem: need at least 2 values")
    s = std_sample(values)
    return s / (n**0.5)


def mean(values: list[float]) -> float:
    """Среднее арифметическое. Требует непустой список."""
    if len(values) == 0:
        raise ValueError("mean: empty list")

    return sum(values) / len(values)


def skew_direction(diff_mean_median: float) -> str:
    """Направление перекоса/асимметрии"""
    if diff_mean_median == 0:
        return "↔"  # симметричный
    return "→" if diff_mean_median > 0 else "←"  # правосторонний или левосторонний


def percentile(data, p: float) -> float:
    """
    Вычисляет p-й процентиль (0 <= p <= 100) для списка чисел.
    Использует метод линейной интерполяции (как numpy.percentile с interpolation='linear').
    """
    if not data:
        raise ValueError("percentile: empty data")
    if p < 0 or p > 100:
        raise ValueError("percentile: p must be between 0 and 100")

    sorted_data = sorted(data)
    n = len(sorted_data)

    # позиция (индекс) в отсортированном массиве
    # Формула: index = (n - 1) * p / 100
    pos = (n - 1) * p / 100.0
    i = int(pos)  # целая часть
    frac = pos - i  # дробная часть

    if i >= n - 1:
        return float(sorted_data[-1])
    elif i < 0:
        return float(sorted_data[0])
    else:
        return float(sorted_data[i] + frac * (sorted_data[i + 1] - sorted_data[i]))


def describe(values: list[float]) -> dict:
    """Короткое описание выборки (как мини-отчёт)."""
    median_val = median(values)
    mean_val = mean(values)
    std_val = std_sample(values)
    len_val = len(values)
    q1 = percentile(values, 25)
    q3 = percentile(values, 75)
    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr
    upper_bound_extreme = q3 + 3 * iqr  # экстремальная граница выбросов
    outliers = [x for x in values if x > upper_bound]  # выбросы

    within_1std = (
        sum(1 for x in values if mean_val - std_val <= x <= mean_val + std_val)
        / len(values)
        * 100
    )
    within_2std = (
        sum(1 for x in values if mean_val - 2 * std_val <= x <= mean_val + 2 * std_val)
        / len(values)
        * 100
    )
    within_3std = (
        sum(1 for x in values if mean_val - 3 * std_val <= x <= mean_val + 3 * std_val)
        / len(values)
        * 100
    )

    result = {
        "n": len_val,
        "min": min(values),
        "max": max(values),
        "mean": mean_val,
        "median": median_val,
        "std": std_val,
        "trimmed_mean": trimmed_mean(values, round(len_val * 0.1)),
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "upper_bound": upper_bound,
        "upper_bound_extreme": upper_bound_extreme,
        "n_outliers": len(outliers),
        "pct_outliers": len(outliers) / len(values) * 100,
        "diff_mean_median": mean_val - median_val,
        "skew_direction": skew_direction(mean_val - median_val),
        "within_1std": within_1std,
        "within_2std": within_2std,
        "within_3std": within_3std,
    }
    # Робастные статистики — это методы анализа данных, которые устойчивы к аномальным значениям (выбросам)
    # и ошибкам в измерениях.
    return result

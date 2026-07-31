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
        return variance_sample(values) ** 0.5
    return 0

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


def mean(values: list[float]) -> float:
    """Среднее арифметическое. Требует непустой список."""
    if len(values) == 0:
        raise ValueError("mean: empty list")

    return sum(values) / len(values)


def describe(values: list[float]) -> dict:
    """Короткое описание выборки (как мини-отчёт)."""
    return {
        "n": len(values),
        "min": min(values),
        "max": max(values),
        "mean": mean(values),
        "median": median(values),
        "std": std_sample(values),
        "trimmed_mean": trimmed_mean(values, round(len(values) * 0.1)),
    }

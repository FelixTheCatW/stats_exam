import numpy as np
import pandas as pd
from pandas import DataFrame


def count_event(df: DataFrame, col: str) -> int:
    """Считает количество единиц в бинарной колонке."""
    return df[col].sum()


def prob_event(df: DataFrame, col: str) -> float:
    """Безусловная вероятность события P(col=1)."""
    return count_event(df, col) / len(df)


def prob_conditional(df: DataFrame, event_a: str, event_b: str) -> float:
    """Условная вероятность P(A | B), где A и B — бинарные колонки."""
    count_b = count_event(df, event_b)
    if count_b == 0:
        return 0.0
    return (df[event_a] & df[event_b]).sum() / count_b


def contingency_2x2(df: DataFrame, a_key: str, b_key: str) -> dict:
    """
    Возвращает словарь с частотами для таблицы сопряжённости 2×2.
    Ключи: a0_b0, a0_b1, a1_b0, a1_b1
    """
    result = {"a0_b0": 0, "a0_b1": 0, "a1_b0": 0, "a1_b1": 0}
    for _, row in df.iterrows():
        a = int(row[a_key])
        b = int(row[b_key])
        if a == 0 and b == 0:
            result["a0_b0"] += 1
        elif a == 0 and b == 1:
            result["a0_b1"] += 1
        elif a == 1 and b == 0:
            result["a1_b0"] += 1
        else:
            result["a1_b1"] += 1
    return result


def is_independent_by_counts(
    df: DataFrame, event_a: str, event_b: str, tol: float = 0.01
) -> bool:
    """Проверяет независимость событий A и B (по колонкам)."""
    p_a = prob_event(df, event_a)
    p_b = prob_event(df, event_b)
    p_a_and_b = (df[event_a] & df[event_b]).sum() / len(df)
    return abs(p_a_and_b - p_a * p_b) <= tol



def permutation_test_conditional_probability(
    df: pd.DataFrame, event_a: str, event_b: str, n_perm: int = 1000, seed: int = 42
) -> dict:
    """
    Перестановочный тест для проверки значимости условной вероятности P(A|B).

    Возвращает словарь:
        observed: наблюдаемое P(A|B)
        mean_perm: среднее P(A|B) по перестановкам
        ci_low, ci_high: 95% доверительный интервал
        p_value: двустороннее p-value (доля перестановок, где |P(A|shuffled_B) - mean_perm| >= |observed - mean_perm|)
        n_perm: использованное число перестановок
    """
    # Наблюдаемое значение
    p_obs = (df[event_a] & df[event_b]).sum() / df[event_b].sum()

    # Подготовка массивов
    A = df[event_a].values
    B = df[event_b].values
    np.random.seed(seed)

    p_perm = []
    for _ in range(n_perm):
        shuffled_B = np.random.permutation(B)
        mask = shuffled_B == 1
        if np.sum(mask) > 0:
            p_cond = np.mean(A[mask])
        else:
            p_cond = 0.0
        p_perm.append(p_cond)

    p_perm = np.array(p_perm)
    mean_perm = np.mean(p_perm)
    ci_low = np.percentile(p_perm, 2.5)
    ci_high = np.percentile(p_perm, 97.5)

    # Двустороннее p-value: доля перестановок, где |значение - mean| >= |observed - mean|
    diff_obs = abs(p_obs - mean_perm)
    p_value = np.mean(np.abs(p_perm - mean_perm) >= diff_obs)

    return {
        "observed": p_obs,
        "mean_perm": mean_perm,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "n_perm": n_perm,
    }
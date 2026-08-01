import numpy as np

from src.core.stats import *


def permutation_test_diff_means(A, B, n_perm: int = 2000, seed: int = 0):

    # TODO: создайте генератор случайных чисел.
    rng = np.random.default_rng(100)

    # TODO: преобразуйте A в numpy-массив.
    A = np.asarray(A)

    # TODO: преобразуйте B в numpy-массив.
    B = np.asarray(B)

    # TODO: сохраните размер группы A.
    nA = len(A)

    # TODO: сохраните размер группы B.
    nB = len(B)

    # Проверяем, что группы не пустые.
    if nA == 0 or nB == 0:
        raise ValueError("permutation_test: empty group")

    # TODO: соедините группы в общий массив.
    pool = np.concatenate([A, B])

    # Создаём пустой список для случайных разниц.
    diffs = []

    # Делаем n_perm перестановок.
    for _ in range(n_perm):
        # TODO: перемешайте общий массив.
        perm = rng.permutation(pool)

        # TODO: первые nA значений идут в переставленную группу A.
        A_perm = perm[:nA]

        # TODO: остальные значения идут в переставленную группу B.
        B_perm = perm[nA:]

        # TODO: посчитайте случайную разницу средних.
        diff = mean(B_perm) - mean(A_perm)

        # TODO: добавьте её в список.
        diffs.append(diff)

    # Возвращаем список случайных разниц.
    return diffs

def p_value_two_sided(diff_obs: float, diffs_perm) -> float:

    # Преобразуем diffs_perm в список.
    diffs_perm = list(diffs_perm)

    # Если список пустой, p-value считать нельзя.
    if len(diffs_perm) == 0:
        raise ValueError("p_value_two_sided: empty diffs")

    # TODO: посчитайте, сколько случайных разниц не меньше наблюдаемой по модулю.
    # Подсказка: abs(d) >= abs(diff_obs)
    count = sum(1 for d in diffs_perm if abs(d) >= abs(diff_obs))

    # TODO: разделите количество таких случаев на общее количество перестановок.
    result = count / len(diffs_perm)

    # Возвращаем p-value.
    return result

def decision(p_value: float, alpha: float = 0.05) -> str:

    # Проверяем корректность p_value.
    if p_value < 0 or p_value > 1:
        raise ValueError("p_value must be from 0 to 1")

    # Проверяем корректность alpha.
    if alpha <= 0 or alpha >= 1:
        raise ValueError("alpha must be from 0 to 1")

    # TODO: если p-value меньше alpha, верните текст о значимости.
    if p_value < alpha:
        return "значимо: отклоняем H0"

    # Иначе мы не доказали эффект.
    return "не значимо: не отклоняем H0"


def cohens_d(A, B) -> float:

    # Преобразуем группы в списки.
    A = list(A)
    B = list(B)

    # TODO: посчитайте стандартное отклонение группы A.
    sA = std_sample(A)

    # TODO: посчитайте стандартное отклонение группы B.
    sB = std_sample(B)

    # TODO: посчитайте pooled standard deviation.
    pooled = ((sA**2 + sB**2) / 2) ** 0.5

    # Если pooled = 0, d считать нельзя.
    if pooled == 0:
        raise ValueError("cohens_d: pooled std is 0")

    # TODO: посчитайте Cohen's d.
    d = (mean(B) - mean(A)) / pooled

    # Возвращаем результат.
    return float(d)
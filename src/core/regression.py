import numpy as np


# Функция обучения простой линейной регрессии.
def fit_linear_regression_1d(x_values, y_values):

    # TODO: посчитайте дисперсию x.
    var_x = variance_population(x_values)

    # Если все x одинаковые, линию построить нельзя.
    if var_x == 0:
        raise ValueError("variance of x is zero")

    # TODO: посчитайте ковариацию x и y.
    cov_xy = cov_population(x_values, y_values)

    # TODO: посчитайте наклон линии.
    a = cov_xy / var_x

    # TODO: посчитайте свободный коэффициент.
    b = mean(y_values) - a * mean(x_values)

    # Возвращаем коэффициенты.
    return float(a), float(b)


# Функция среднего значения.
def mean(values) -> float:

    # Если данных нет, среднее посчитать нельзя.
    if len(values) == 0:
        raise ValueError("mean: empty values")

    # TODO: суммируйте значения и разделите на количество.
    return sum(values) / len(values)


# Функция дисперсии.
def variance_population(values) -> float:

    # TODO: посчитайте среднее.
    m = mean(values)

    # TODO: посчитайте средний квадрат отклонения от среднего.
    result = sum((v - m) ** 2 for v in values) / len(values)

    # Возвращаем дисперсию.
    return float(result)


# Функция ковариации.
def cov_population(x_values, y_values) -> float:

    # Проверяем, что массивы одинаковой длины.
    if len(x_values) != len(y_values):
        raise ValueError("x and y must have the same length")

    # TODO: посчитайте среднее x.
    mx = mean(x_values)

    # TODO: посчитайте среднее y.
    my = mean(y_values)

    # TODO: посчитайте среднее произведение отклонений.
    result = sum((xi - mx) * (yi - my) for xi, yi in zip(x_values, y_values)) / len(
        x_values
    )

    # Возвращаем ковариацию.
    return float(result)


def predict_linear_1d(x_values, a, b):

    # TODO: преобразуйте x_values в numpy-массив.
    x_values = np.asarray(x_values)

    # TODO: посчитайте прогноз по формуле y_hat = a*x + b.
    y_hat = a * x_values + b

    # Возвращаем прогноз.
    return y_hat

def mse(y_true, y_pred) -> float:

    # TODO: преобразуйте y_true в numpy-массив.
    y_true = np.asarray(y_true)

    # TODO: преобразуйте y_pred в numpy-массив.
    y_pred = np.asarray(y_pred)

    # Проверяем, что длины совпадают.
    if len(y_true) != len(y_pred):
        raise ValueError("mse: lengths differ")

    # TODO: посчитайте ошибки.
    errors = y_true - y_pred

    # TODO: посчитайте квадраты ошибок.
    squared_errors = errors**2

    # TODO: посчитайте среднее квадратов ошибок.
    result = np.mean(squared_errors)

    # Возвращаем MSE.
    return float(result)
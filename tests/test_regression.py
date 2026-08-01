import matplotlib.pyplot as plt

from src.core.bootstrap import *
from src.core.data_loader import load_mfp
from src.core.probability import *
from src.core.stats import *


def test_regression():

    df = load_mfp()

    x = df["total_protein"].tolist()
    y = df["total_calories"].tolist()

    # 1. Оценка коэффициентов
    a, b = fit_linear_regression_1d(x, y)

    # 2. Прогноз и MSE
    y_hat = predict_linear_1d(x, a, b)
    mse_val = mse(y, y_hat)

    # 3. График: точки + линия регрессии
    save_regression_plot(x, y, y_hat, "reports/regression.png")

    # 4. Остатки и график остатков
    residuals = np.array(y) - np.array(y_hat)
    mean_residual = np.mean(residuals)
    save_histogram(
        residuals,
        "Остатки регрессии",
        "остаток (ккал)",
        "reports/residuals.png",
        bins=30,
    )

    # 5. Сохраняем отчёт
    with open("reports/regression.txt", "w", encoding="utf-8") as f:
        f.write("ЛИНЕЙНАЯ РЕГРЕССИЯ 1D: КАЛОРИИ ~ БЕЛКИ\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Уравнение: calories = {a:.4f} * protein + {b:.2f}\n\n")
        f.write(f"Коэффициент a (наклон): {a:.4f}\n")
        f.write(
            f"  Интерпретация: каждый дополнительный грамм белка в среднем увеличивает\n"
        )
        f.write(f"  калорийность на {a:.2f} ккал.\n\n")
        f.write(f"Свободный член b: {b:.2f} ккал\n")
        f.write(
            f"  (калорийность при нулевом потреблении белка, что не имеет физического смысла,\n"
        )
        f.write(f"  но является математической константой модели).\n\n")
        f.write(f"MSE (среднеквадратичная ошибка): {mse_val:.2f}\n")
        f.write(
            f"Средний остаток: {mean_residual:.4f} (должен быть близок к 0 при корректной модели)\n\n"
        )
        f.write("ПРОВЕРКА ОСТАТКОВ:\n")
        f.write(
            "  - Если средний остаток близок к нулю, модель не имеет систематического смещения.\n"
        )
        if abs(mean_residual) < 0.1:
            f.write("  - Средний остаток близок к 0 – систематической ошибки нет.\n")
        else:
            f.write(
                f"  - Средний остаток = {mean_residual:.4f} – возможна систематическая ошибка.\n"
            )
        f.write(
            "  - График остатков позволяет визуально оценить, есть ли тренд или гетероскедастичность.\n"
        )

    print(
        "Регрессионный анализ сохранён в reports/regression.txt и reports/regression.png, остатки в reports/residuals.png"
    )

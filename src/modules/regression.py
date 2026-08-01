import matplotlib.pyplot as plt

from src.core.data_loader import load_mfp
from src.core.probability import *
from src.core.regression import *
from src.core.stats import *


def regression(df):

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

def save_regression_plot(x, y, y_hat, path):
    """
    Сохраняет scatter plot с линией регрессии.

    Параметры:
        x: список значений признака (например, белки)
        y: список фактических значений (калории)
        y_hat: список предсказанных значений (линия регрессии)
        path: путь для сохранения (строка или Path)
    """
    import matplotlib.pyplot as plt
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    plt.scatter(x, y, alpha=0.5, s=10, label="Данные")
    plt.plot(x, y_hat, color="red", linewidth=2, label="Линия регрессии")
    plt.title("Линейная регрессия: калории ~ белки")
    plt.xlabel("Белки (г)")
    plt.ylabel("Калории (ккал)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    
    
def save_histogram(
    values,
    title: str,
    xlabel: str,
    path: str | Path,
    bins: int = 20,
    xlim: tuple = None,
) -> None:
    """
    Сохраняет простую гистограмму без дополнительных линий (среднее, медиана, цель).

    Параметры:
        values: список/массив данных
        title: заголовок графика
        xlabel: подпись оси X
        path: путь для сохранения
        bins: количество столбцов гистограммы (по умолчанию 20)
        xlim: кортеж (нижняя, верхняя) для обрезки оси X (опционально)
    """
    import matplotlib.pyplot as plt
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.hist(values, bins=bins, color='skyblue', edgecolor='black', alpha=0.7)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('Количество')
    if xlim is not None:
        plt.xlim(xlim)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
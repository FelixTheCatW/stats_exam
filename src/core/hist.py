from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_histogram_with_stats(
    values,
    title: str,
    xlabel: str,
    path: str | Path,
    mean: float,
    median: float,
    goal: float,
    bins: int,
    xlim: tuple,
    use_log: bool,
    unit: str = "",
) -> None:
    if path is None:
        raise ValueError("path is required")

    # Автоматическое определение xlim через процентили
    if use_log:
        positive = [v for v in values if v > 0]
        if positive:
            upper = np.percentile(positive, 99)
            xlim = (0.1, upper)
        else:
            xlim = (0.1, np.percentile(values, 99))
    else:
        upper = np.percentile(values, 99)
        xlim = (0, upper)
    plt.xlim(xlim)
    
    # Фильтруем данные для гистограммы, чтобы не строить пустые столбцы
    if use_log:
        filtered = [v for v in values if v >= xlim[0] and v <= xlim[1] and v > 0]
    else:
        filtered = [v for v in values if xlim[0] <= v <= xlim[1]]

    if not filtered:
        filtered = values  # fallback

    # Автоматический выбор количества бинов
    if bins is None:
        n = len(filtered)
        # Правило Freedman-Diaconis: bin_width = 2 * IQR / n^(1/3)
        q75, q25 = np.percentile(filtered, [75, 25])
        iqr = q75 - q25
        if iqr > 0:
            bin_width = 2 * iqr / (n ** (1 / 3))
            bins = int((max(filtered) - min(filtered)) / bin_width)
        else:
            bins = min(50, n // 10)
        bins = max(10, bins)  # минимум 10 бинов

    plt.figure(figsize=(9, 5))

    # Гистограмма с улучшенным стилем
    plt.hist(filtered, bins=bins, color="#2E86C1", edgecolor="white", alpha=0.8)

    # Вертикальные линии
    if mean is not None:
        label = f"Среднее = {mean:.1f} {unit}".strip()
        plt.axvline(mean, color="#E74C3C", linestyle="-", linewidth=2, label=label)
    if median is not None:
        label = f"Медиана = {median:.1f} {unit}".strip()
        plt.axvline(median, color="#27AE60", linestyle="--", linewidth=2, label=label)
    if goal is not None and goal > 0:
        label = f"Цель = {goal:.1f} {unit}".strip()
        plt.axvline(goal, color="#F39C12", linestyle=":", linewidth=2, label=label)

    # Оформление
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel("Количество дней", fontsize=12)
    plt.legend(loc="upper right", fontsize=10)
    plt.grid(True, alpha=0.3)

    if use_log:
        plt.xscale("log")
        # Для логарифмической шкалы устанавливаем метки в удобных точках
        from matplotlib.ticker import LogLocator

        plt.gca().xaxis.set_major_locator(LogLocator(base=10, numticks=8))



    plt.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()

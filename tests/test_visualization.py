import numpy as np

from src.core.analytics import df_describe, get_number_columns
from src.core.data_loader import load_mfp
from src.core.hist import save_histogram_with_stats

units = {
    "calories": "ккал",
    "carbs": "г",
    "fat": "г",
    "protein": "г",
    "sodium": "мг",
    "sugar": "г",
}
use_log = {"sugar", "sodium"}


def test_hist():
    df = load_mfp()
    stats_report = df_describe(df)

    hist_comments = []
    nutrient_cols = [col for col in get_number_columns(df) if col.startswith("total_")]
    nutrients = [col.replace("total_", "") for col in nutrient_cols]

    for nut in nutrients:
        col = f"total_{nut}"
        goal_col = f"goal_{nut}"
        values = df[col].tolist()

        mean_val = stats_report[col]["mean"]
        median_val = stats_report[col]["median"]
        within_1std = stats_report[col]["within_1std"]

        goal_val = stats_report[goal_col]["mean"]

        xlim = (0, np.percentile(values, 99.5))
        use_log = {"sugar", "sudium"}

        save_histogram_with_stats(
            values,
            title=f"Распределение {nut}",
            xlabel=nut,
            path=f"reports/hist_{nut}.png",
            mean=mean_val,
            median=median_val,
            goal=goal_val if goal_val > 0 else None,
            bins=30,
            xlim=xlim,
            use_log=col in use_log,
            unit=units[nut],
        )

        skew = stats_report[col]["skew_direction"]

        comment = (
            f"{nut.upper()}:\n"
            f"  - Форма: {'правосторонняя асимметрия' if skew == '→' else 'левосторонняя асимметрия' if skew == '←' else 'симметричное'}\n"
            f"  - Среднее = {mean_val:.1f}, медиана = {median_val:.1f}, цель = {goal_val:.1f}\n"
            f"  - Доля внутри mean±std: {within_1std:.2f}% {'(близко к 68%)' if 60 <= within_1std <= 75 else '(отличается от 68%)'}\n"
            f"  - Заметные аномалии: {'есть длинный правый хвост' if skew == '→' and mean_val > median_val else 'хвосты умеренные'}\n"
        )
        hist_comments.append(comment)

    # Сохраняем комментарии
    with open("reports/histograms_comments.txt", "w", encoding="utf-8") as f:
        f.write("КОММЕНТАРИИ К ГИСТОГРАММАМ\n")
        f.write("=" * 50 + "\n\n")
        f.write("\n".join(hist_comments))
    print("Гистограммы и комментарии сохранены.")

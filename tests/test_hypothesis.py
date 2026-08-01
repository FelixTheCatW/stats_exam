
import matplotlib.pyplot as plt

from src.core.data_loader import load_mfp
from src.core.hypothesis import *
from src.core.probability import *
from src.core.stats import *


def test_hypothesis():
    df = load_mfp()

    # 1. Разделяем данные
    weekdays = df[df['weekday'] < 5]['total_calories'].tolist()
    weekends = df[df['weekday'] >= 5]['total_calories'].tolist()

    # 2. Средние и наблюдаемая разница
    mean_weekdays = mean(weekdays)
    mean_weekends = mean(weekends)
    diff_obs = mean_weekends - mean_weekdays

    # 3. Permutation test (2000 перестановок)
    diffs_perm = permutation_test_diff_means(weekdays, weekends, n_perm=2000, seed=42)

    # 4. p-value (двусторонний)
    p_val = p_value_two_sided(diff_obs, diffs_perm)

    # 5. Решение при alpha=0.05
    alpha = 0.05
    decision_str = decision(p_val, alpha)

    # 6. Размер эффекта Cohen's d
    d_cohen = cohens_d(weekdays, weekends)

    # 7. Сохраняем отчёт
    with open(REPORTS_DIR / "ab_test.txt", "w", encoding="utf-8") as f:
        f.write("A/B ТЕСТ: БУДНИ vs ВЫХОДНЫЕ\n")
        f.write("="*60 + "\n\n")
        f.write(f"Размер выборки: будни = {len(weekdays)}, выходные = {len(weekends)}\n")
        f.write("Средние калории:\n")
        f.write(f"  Будни:   {mean_weekdays:.2f} ккал\n")
        f.write(f"  Выходные: {mean_weekends:.2f} ккал\n")
        f.write(f"Наблюдаемая разница (выходные - будни): {diff_obs:.2f} ккал\n\n")
        
        f.write("ГИПОТЕЗЫ:\n")
        f.write("  H0: средние калории в будни и выходные равны\n")
        f.write("  H1: средние калории в будни и выходные различаются\n\n")
        
        f.write("РЕЗУЛЬТАТЫ ПЕРЕСТАНОВОЧНОГО ТЕСТА:\n")
        f.write("  Количество перестановок: 2000\n")
        f.write(f"  p-value (двусторонний): {p_val:.4f}\n")
        f.write(f"  Уровень значимости α = {alpha}\n")
        f.write(f"  Решение: {decision_str}\n\n")
        
        f.write("РАЗМЕР ЭФФЕКТА (Cohen's d):\n")
        f.write(f"  d = {d_cohen:.3f}\n")
        if abs(d_cohen) < 0.2:
            f.write("  Эффект очень малый (почти отсутствует).\n")
        elif abs(d_cohen) < 0.5:
            f.write("  Эффект малый.\n")
        elif abs(d_cohen) < 0.8:
            f.write("  Эффект средний.\n")
        else:
            f.write("  Эффект большой.\n")
        f.write("\nВЫВОД:\n")
        if p_val < alpha:
            f.write("  Разница статистически значима. Отвергаем H0.\n")
            if diff_obs > 0:
                f.write(f"  В выходные калорийность в среднем на {diff_obs:.2f} ккал выше, чем в будни.\n")
            else:
                f.write(f"  В будни калорийность в среднем на {abs(diff_obs):.2f} ккал выше, чем в выходные.\n")
        else:
            f.write("  Разница статистически не значима. Не отвергаем H0.\n")
            f.write("  На основе данных нельзя утверждать, что калорийность зависит от дня недели.\n")
        f.write(f"  Размер эффекта Cohen's d = {d_cohen:.3f} – { 'практически незначительный' if abs(d_cohen) < 0.2 else 'малый' if abs(d_cohen) < 0.5 else 'средний' if abs(d_cohen) < 0.8 else 'большой' }.\n")

    print("A/B-тест сохранён в reports/ab_test.txt")
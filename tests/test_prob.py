import numpy as np

from src.core.data_loader import load_mfp
from src.core.probability import *


def test_prob():
    df = load_mfp()

    # 1. Создаём бинарные признаки превышения цели
    for nut in ["calories", "fat", "sugar"]:
        df[f"exceed_{nut}"] = (df[f"total_{nut}"] > df[f"goal_{nut}"]).astype(int)

    # 2. Безусловные вероятности
    p_A = prob_event(df, "exceed_calories")
    p_B = prob_event(df, "exceed_fat")
    p_C = prob_event(df, "exceed_sugar")

    # 3. Таблица сопряжённости A и B
    contingency_AB = contingency_2x2(df, "exceed_calories", "exceed_fat")

    # 4. Условные вероятности
    p_A_given_B = prob_conditional(df, "exceed_calories", "exceed_fat")
    p_B_given_A = prob_conditional(df, "exceed_fat", "exceed_calories")
    p_A_given_C = prob_conditional(df, "exceed_calories", "exceed_sugar")
    p_C_given_A = prob_conditional(df, "exceed_sugar", "exceed_calories")

    # 5. Проверка независимости A и B
    independent = is_independent_by_counts(
        df, "exceed_calories", "exceed_fat", tol=0.01
    )

    # 6. Монте-Карло симуляция (перестановочный тест) для P(A|B)
    perm_result = permutation_test_conditional_probability(
        df, event_a="exceed_calories", event_b="exceed_fat"
    )

    # 7. Сохраняем отчёт
    with open("reports/probability.txt", "w", encoding="utf-8") as f:
        
        f.write("ВЕРОЯТНОСТНЫЙ АНАЛИЗ\n")
        f.write("=" * 60 + "\n\n")
        f.write("1. БЕЗУСЛОВНЫЕ ВЕРОЯТНОСТИ:\n")
        f.write(f"\tP(A – превышение калорий): {p_A:.4f}\n")
        f.write(f"\tP(B – превышение жиров):   {p_B:.4f}\n")
        f.write(f"\tP(C – превышение сахара):  {p_C:.4f}\n")
        f.write("\n")
        
        f.write("2. ТАБЛИЦА СОПРЯЖЁННОСТИ (A=калории, B=жиры):\n")
        f.write("\t            B=0    B=1\n")
        f.write(f"\tA=0\t{contingency_AB['a0_b0']:>6}  {contingency_AB['a0_b1']:>6}\n")
        f.write(f"\tA=1\t{contingency_AB['a1_b0']:>6}  {contingency_AB['a1_b1']:>6}\n")
        f.write("\n")
        
        
        f.write("3. УСЛОВНЫЕ ВЕРОЯТНОСТИ:\n")
        f.write(
            f"\tP(A|B) = {p_A_given_B:.4f}  (превышение калорий при превышении жиров)\n"
        )
        f.write(
            f"\tP(B|A) = {p_B_given_A:.4f}  (превышение жиров при превышении калорий)\n"
        )
        f.write(
            f"\tP(A|C) = {p_A_given_C:.4f}  (превышение калорий при превышении сахара)\n"
        )
        f.write(
            f"\tP(C|A) = {p_C_given_A:.4f}  (превышение сахара при превышении калорий)\n"
        )
        f.write("\n")
        

        f.write("4. ПРОВЕРКА НЕЗАВИСИМОСТИ A и B:\n")
        p_A_and_B = (df["exceed_calories"] & df["exceed_fat"]).sum() / len(df)
        p_A_times_p_B = p_A * p_B
        f.write(f"  P(A∩B) = {p_A_and_B:.4f}\n")
        f.write(f"  P(A)·P(B) = {p_A_times_p_B:.4f}\n")
        f.write(f"  Разность = {abs(p_A_and_B - p_A_times_p_B):.4f}\n")
        f.write(f"  Вывод: события {'НЕЗАВИСИМЫ' if independent else 'ЗАВИСИМЫ'}\n")
        f.write("\n")


        f.write("5. МОНТЕ-КАРЛО СИМУЛЯЦИЯ (перестановочный тест для P(A|B)):\n")
        f.write(f"  Наблюдаемое P(A|B) = {perm_result['observed']:.4f}\n")
        f.write(f"  Среднее по перестановкам = {perm_result['mean_perm']:.4f}\n")
        f.write(
            f"  95% доверительный интервал: [{perm_result['ci_low']:.4f}, {perm_result['ci_high']:.4f}]\n"
        )
        f.write(f"  p-value (двусторонний) = {perm_result['p_value']:.4f}\n")
        if perm_result["ci_low"] <= perm_result["observed"] <= perm_result["ci_high"]:
            f.write(
                "  Вывод: наблюдаемое значение лежит внутри диапазона случайных значений – связь НЕ доказана.\n"
            )
        else:
            f.write(
                "  Вывод: наблюдаемое значение НЕ лежит внутри диапазона случайных значений – связь статистически значима.\n"
            )

    print("Вероятности сохранены в reports/probability.txt")

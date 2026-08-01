import numpy as np

from src.core.data_loader import load_mfp
from src.core.probability import *


def test_prob():
    df = load_mfp()

    # ---- 3. Вероятности и условные вероятности ----
    print("\n--- 3. Вероятности ---")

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
    independent = is_independent_by_counts(df, "exceed_calories", "exceed_fat", tol=0.01)

    # 6. Монте-Карло симуляция (перестановочный тест) для P(A|B)
    import numpy as np

    np.random.seed(42)
    n_perm = 1000
    p_perm = []
    B_col = df["exceed_fat"].values
    A_col = df["exceed_calories"].values

    for _ in range(n_perm):
        shuffled_B = np.random.permutation(B_col)
        mask = shuffled_B == 1
        if np.sum(mask) > 0:
            p_cond = np.mean(A_col[mask])
        else:
            p_cond = 0.0
        p_perm.append(p_cond)

    ci_low = np.percentile(p_perm, 2.5)
    ci_high = np.percentile(p_perm, 97.5)
    p_A_given_B_observed = p_A_given_B

    # 7. Сохраняем отчёт
    with open(REPORTS_DIR / "probability.txt", "w", encoding="utf-8") as f:
        f.write("ВЕРОЯТНОСТНЫЙ АНАЛИЗ\n")
        f.write("=" * 60 + "\n\n")
        f.write("1. БЕЗУСЛОВНЫЕ ВЕРОЯТНОСТИ:\n")
        f.write(f"  P(A – превышение калорий): {p_A:.4f}\n")
        f.write(f"  P(B – превышение жиров):   {p_B:.4f}\n")
        f.write(f"  P(C – превышение сахара):  {p_C:.4f}\n\n")

        f.write("2. ТАБЛИЦА СОПРЯЖЁННОСТИ (A=калории, B=жиры):\n")
        f.write(f"              B=0    B=1\n")
        f.write(
            f"  A=0        {contingency_AB['a0_b0']:>6}  {contingency_AB['a0_b1']:>6}\n"
        )
        f.write(
            f"  A=1        {contingency_AB['a1_b0']:>6}  {contingency_AB['a1_b1']:>6}\n\n"
        )

        f.write("3. УСЛОВНЫЕ ВЕРОЯТНОСТИ:\n")
        f.write(
            f"  P(A|B) = {p_A_given_B:.4f}  (превышение калорий при превышении жиров)\n"
        )
        f.write(
            f"  P(B|A) = {p_B_given_A:.4f}  (превышение жиров при превышении калорий)\n"
        )
        f.write(
            f"  P(A|C) = {p_A_given_C:.4f}  (превышение калорий при превышении сахара)\n"
        )
        f.write(
            f"  P(C|A) = {p_C_given_A:.4f}  (превышение сахара при превышении калорий)\n\n"
        )

        f.write("4. ПРОВЕРКА НЕЗАВИСИМОСТИ A и B:\n")
        p_A_and_B = (df["exceed_calories"] & df["exceed_fat"]).sum() / len(df)
        p_A_times_p_B = p_A * p_B
        f.write(f"  P(A∩B) = {p_A_and_B:.4f}\n")
        f.write(f"  P(A)·P(B) = {p_A_times_p_B:.4f}\n")
        f.write(f"  Разность = {abs(p_A_and_B - p_A_times_p_B):.4f}\n")
        f.write(f"  Вывод: события {'НЕЗАВИСИМЫ' if independent else 'ЗАВИСИМЫ'}\n\n")

        f.write("5. МОНТЕ-КАРЛО СИМУЛЯЦИЯ (перестановочный тест для P(A|B)):\n")
        f.write(f"  Наблюдаемое P(A|B) = {p_A_given_B_observed:.4f}\n")
        f.write(f"  Среднее по перестановкам = {np.mean(p_perm):.4f}\n")
        f.write(f"  95% доверительный интервал: [{ci_low:.4f}, {ci_high:.4f}]\n")
        f.write(
            f"  Вывод: наблюдаемое значение {'лежит' if ci_low <= p_A_given_B_observed <= ci_high else 'НЕ лежит'} внутри CI.\n"
        )

    print("Вероятности сохранены в reports/probability.txt")
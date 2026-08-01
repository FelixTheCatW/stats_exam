from pathlib import Path

import matplotlib.pyplot as plt

from src.core.algebra import *
from src.core.data_loader import load_mfp
from src.core.probability import *


def test_matrix():
    df = load_mfp()

    # 1. Берём выборку для демонстрации (например, первые 100 дней или все)
    # Для больших данных лучше взять сэмпл, чтобы не перегружать память
    sample_df = df.sample(n=min(100, len(df)), random_state=42)

    # 2. Нормализуем: каждый день = вектор из 6 нутриентов, делённых на цель
    feature_cols = [
        "total_calories",
        "total_carbs",
        "total_fat",
        "total_protein",
        "total_sodium",
        "total_sugar",
    ]
    goal_cols = [
        "goal_calories",
        "goal_carbs",
        "goal_fat",
        "goal_protein",
        "goal_sodium",
        "goal_sugar",
    ]

    X = np.zeros((len(sample_df), 6))
    for i, (idx, row) in enumerate(sample_df.iterrows()):
        for j, (f, g) in enumerate(zip(feature_cols, goal_cols)):
            goal_val = row[g]
            if goal_val > 0:
                X[i, j] = row[f] / goal_val
            else:
                X[i, j] = 0.0

    # 3. Выбираем два дня для демонстрации (первые два)
    if len(X) >= 2:
        day0 = X[0]
        day1 = X[1]
        sim = cosine_similarity(day0, day1)
    else:
        sim = 0.0
        day0 = np.array([0, 0, 0, 0, 0, 0])
        day1 = np.array([0, 0, 0, 0, 0, 0])

    # 4. Визуализация 2D-векторов (белки и жиры) для первых двух дней
    v1 = np.array([day0[3], day0[2]])  # белки, жиры
    v2 = np.array([day1[3], day1[2]])
    save_vectors_2d(
        {"День 1": v1, "День 2": v2, "Сумма": v1 + v2}, "reports/vectors_2d.png"
    )

    # 5. Формируем матрицу X (уже есть) и задаём веса
    w = np.array(
        [-0.3, 0.1, -0.2, 0.4, -0.1, -0.3]
    )  # калории, углеводы, жиры, белки, натрий, сахар

    # 6. Вычисляем score = X @ w
    scores = matvec(X, w)

    # 7. Находим день с максимальным и минимальным скором
    best_idx = np.argmax(scores)
    worst_idx = np.argmin(scores)

    # 8. Поиск дня, наиболее похожего на эталонный (первый день) по косинусному сходству
    if len(X) > 1:
        query = X[0]  # эталон – первый день
        sims = [cosine_similarity(query, X[i]) for i in range(len(X))]
        most_similar_idx = int(np.argmax(sims[1:]) + 1)  # исключаем сам себя
    else:
        most_similar_idx = 0

    # 9. Сохраняем отчёт
    with open("reports/vectors.txt", "w", encoding="utf-8") as f:
        f.write("ВЕКТОРЫ И МАТРИЦЫ: АНАЛИЗ ПИТАНИЯ\n")
        f.write("=" * 60 + "\n\n")
        f.write("1. Представление дней как векторов:\n")
        f.write(
            "   Каждый день – вектор из 6 нормализованных нутриентов (факт / цель).\n"
        )
        f.write("   Пример (день 0): " + ", ".join([f"{x:.3f}" for x in day0]) + "\n")
        f.write("   Пример (день 1): " + ", ".join([f"{x:.3f}" for x in day1]) + "\n\n")
        f.write("2. Косинусное сходство между днём 0 и днём 1:\n")
        f.write(f"   sim = {sim:.4f}\n")
        f.write(
            "   Интерпретация: значение близкое к 1 означает очень похожие профили питания.\n\n"
        )
        f.write(
            "3. Визуализация 2D-векторов (белки, жиры) сохранена в vectors_2d.png\n\n"
        )
        f.write("4. Матрица X (первые 3 строки):\n")
        for i in range(min(3, len(X))):
            f.write(f"   {i}: " + ", ".join([f"{x:.3f}" for x in X[i]]) + "\n")
        f.write("\n5. Веса (отражают полезность):\n")
        f.write(f"   {w}\n")
        f.write(
            "   (отрицательные веса – вредные компоненты, положительные – полезные)\n\n"
        )
        f.write("6. Скоринг дней (X @ w):\n")
        f.write(
            f"   Лучший день (max score = {scores[best_idx]:.4f}): индекс {best_idx}\n"
        )
        f.write(
            f"   Худший день (min score = {scores[worst_idx]:.4f}): индекс {worst_idx}\n"
        )
        f.write(
            "   Интерпретация: более высокий score означает более здоровый день.\n\n"
        )
        f.write("7. Поиск дня, наиболее похожего на день 0 (косинусное сходство):\n")
        f.write(f"   Наиболее похожий день: индекс {most_similar_idx}\n")
        f.write(f"   Косинусное сходство: {sims[most_similar_idx]:.4f}\n")
        f.write("   Это показывает, как можно находить похожие дни для рекомендаций.\n")

    print(
        "Векторный анализ сохранён в reports/vectors.txt, график векторов в reports/vectors_2d.png"
    )


def save_vectors_2d(vectors: dict, path: str | Path) -> None:
    """
    Сохраняет рисунок 2D-векторов как стрелки из начала координат (0,0).

    Аргументы:
        vectors: словарь вида {label: [x, y]}
        path: путь для сохранения (строка или Path)
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)

    # Определяем максимальное значение для масштабирования
    max_val = 0
    for label, vec in vectors.items():
        x, y = vec[0], vec[1]
        max_val = max(max_val, abs(x), abs(y))
        ax.arrow(0, 0, x, y, head_width=0.08, head_length=0.08, fc="blue", ec="blue")
        ax.text(x * 1.1, y * 1.1, label, fontsize=12, ha="center", va="center")

    # Масштабируем оси
    limit = max_val * 1.2 if max_val > 0 else 1.0
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_title("2D-векторы (белки, жиры)")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
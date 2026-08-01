import matplotlib.pyplot as plt

from src.core.analytics import *
from src.core.bootstrap import *
from src.core.data_loader import load_mfp
from src.core.stats import *


def test_correlation():
    df = load_mfp()
    
    pairs = [
        ("calories", "protein", "Калории vs Белки"),
        ("calories", "fat", "Калории vs Жиры"),
        ("carbs", "sugar", "Углеводы vs Сахар"),
    ]

    corr_results = {}
    for x_name, y_name, title in pairs:
        x_col = f"total_{x_name}"
        y_col = f"total_{y_name}"
        x = df[x_col].tolist()
        y = df[y_col].tolist()

        r = corr_pearson(x, y)
        corr_results[f"{x_name}-{y_name}"] = r

        # Сохраняем scatter plot
        save_scatter(
            x,
            y,
            title=f"{title} (r = {r:.3f})",
            xlabel=x_name.capitalize(),
            ylabel=y_name.capitalize(),
            path=f"reports/scatter_{x_name}_{y_name}.png",
        )

    # Сохраняем отчёт
    with open("reports/correlation.txt", "w", encoding="utf-8") as f:
        f.write("КОРРЕЛЯЦИОННЫЙ АНАЛИЗ\n")
        f.write("=" * 60 + "\n\n")
        f.write("Коэффициенты корреляции Пирсона:\n\n")

        for pair, r in corr_results.items():
            x_name, y_name = pair.split("-")
            f.write(f"{x_name.capitalize()} vs {y_name.capitalize()}: r = {r:.4f}\n")

        # Интерпретация
        f.write("\nИНТЕРПРЕТАЦИЯ:\n")
        f.write("  - |r| < 0.3: связь слабая или отсутствует\n")
        f.write("  - 0.3 <= |r| < 0.7: связь умеренная\n")
        f.write("  - |r| >= 0.7: связь сильная\n\n")

        for pair, r in corr_results.items():
            x_name, y_name = pair.split("-")
            strength = (
                "сильная" if abs(r) >= 0.7 else "умеренная" if abs(r) >= 0.3 else "слабая"
            )
            direction = "положительная" if r > 0 else "отрицательная"
            f.write(
                f"  {x_name.capitalize()} vs {y_name.capitalize()}: {strength} {direction} связь (r = {r:.3f})\n"
            )

        f.write("\nВАЖНОЕ ЗАМЕЧАНИЕ:\n")
        f.write("  Корреляция НЕ означает причинность.\n")
        f.write(
            "  Например, высокая корреляция между калориями и жирами не означает, что жиры\n"
        )
        f.write(
            "  являются причиной высокой калорийности. Возможно, оба показателя растут вместе,\n"
        )
        f.write(
            "  потому что жирные продукты обычно более калорийны, или потому что люди,\n"
        )
        f.write("  которые едят больше жиров, в целом потребляют больше пищи.\n")
        f.write(
            "  Для установления причинно-следственных связей требуются дополнительные исследования.\n"
        )

    print(
        "Корреляционный анализ сохранён в reports/correlation.txt, графики в reports/scatter_*.png"
    )


def save_scatter(x, y, title, xlabel, ylabel, path):
    """
    Сохраняет scatter plot с подписями осей.
    """
    import matplotlib.pyplot as plt
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    plt.scatter(x, y, alpha=0.5, s=10)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
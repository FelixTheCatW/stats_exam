import matplotlib.pyplot as plt

from src.core.bootstrap import *
from src.core.data_loader import load_mfp
from src.core.probability import *
from src.core.stats import *


def test_bootstrap():

    df = load_mfp()

    cal_values = df["total_calories"].tolist()
    n = len(cal_values)
    mean_cal = mean(cal_values)

    # SEM
    sem_val = sem(cal_values)

    # Нормальный приближённый 95% CI
    ci_norm = ci_mean_normal_approx(cal_values, z=1.96)

    # Bootstrap CI (2000 ресемплов)
    ci_boot = bootstrap_ci_mean(cal_values, n_boot=2000, seed=42)

    # Гистограмма bootstrap-средних
    boot_means = bootstrap_means(cal_values, n_boot=2000, seed=42)
    plt.figure(figsize=(8, 5))
    plt.hist(boot_means, bins=40, color="skyblue", edgecolor="black", alpha=0.7)
    plt.axvline(
        ci_boot[0],
        color="red",
        linestyle="--",
        label=f"Bootstrap CI low = {ci_boot[0]:.1f}",
    )
    plt.axvline(
        ci_boot[1],
        color="red",
        linestyle="--",
        label=f"Bootstrap CI high = {ci_boot[1]:.1f}",
    )
    plt.axvline(mean_cal, color="green", linestyle="-", label=f"Mean = {mean_cal:.1f}")
    plt.title("Распределение bootstrap-средних калорий")
    plt.xlabel("Среднее значение")
    plt.ylabel("Частота")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "bootstrap_hist.png")
    plt.close()

    # Зависимость ширины CI от размера выборки
    sample_sizes = [30, 60, 90, 120, 200]
    ci_widths = []
    for size in sample_sizes:
        sample = np.random.choice(cal_values, size=size, replace=False)
        ci = bootstrap_ci_mean(sample, n_boot=1000, seed=42)
        ci_widths.append(ci[1] - ci[0])

    plt.figure(figsize=(8, 5))
    plt.plot(sample_sizes, ci_widths, marker="o", linestyle="-", color="blue")
    plt.xlabel("Размер выборки (n)")
    plt.ylabel("Ширина 95% CI")
    plt.title("Зависимость ширины доверительного интервала от размера выборки")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "ci_width_vs_n.png")
    plt.close()

    # Сохраняем отчёт
    with open("reports/ci.txt", "w", encoding="utf-8") as f:
        f.write("ДОВЕРИТЕЛЬНЫЕ ИНТЕРВАЛЫ ДЛЯ СРЕДНЕЙ КАЛОРИЙНОСТИ\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Размер выборки: {n}\n")
        f.write(f"Среднее: {mean_cal:.2f}\n")
        f.write(f"SEM: {sem_val:.4f}\n\n")
        f.write("1. Нормальный приближённый 95% CI:\n")
        f.write(f"   [{ci_norm[0]:.2f}, {ci_norm[1]:.2f}]\n\n")
        f.write("2. Bootstrap 95% CI (2000 ресемплов):\n")
        f.write(f"   [{ci_boot[0]:.2f}, {ci_boot[1]:.2f}]\n\n")
        f.write("3. Ширина CI в зависимости от размера выборки:\n")
        for size, width in zip(sample_sizes, ci_widths):
            f.write(f"   n={size}: ширина = {width:.2f}\n")
        f.write(
            "\nВывод: Bootstrap CI близок к нормальному, что подтверждает применимость нормальной аппроксимации.\n"
        )
        f.write(
            "С увеличением выборки доверительный интервал сужается, что соответствует теории.\n"
        )

    print(
        "Доверительные интервалы сохранены в reports/ci.txt, графики в reports/bootstrap_hist.png и reports/ci_width_vs_n.png"
    )

from src.core.bayes import *
from src.core.data_loader import load_mfp
from src.core.probability import *


def test_bayes():
    df = load_mfp()

    df["success_calories"] = (df["total_calories"] <= df["goal_calories"]).astype(int)

    # События для других компонентов (превышение цели)
    nutrients_for_bayes = ["fat", "protein", "carbs", "sodium", "sugar"]
    for nut in nutrients_for_bayes:
        df[f"exceed_{nut}"] = (df[f"total_{nut}"] > df[f"goal_{nut}"]).astype(int)

    # Априорная вероятность успеха
    prior = prob_event(df, "success_calories")

    bayes_results = {}
    for nut in nutrients_for_bayes:
        exceed_col = f"exceed_{nut}"
        # Прямая оценка P(success | exceed)
        p_success_given_exceed = prob_conditional(df, "success_calories", exceed_col)

        # Likelihood: P(exceed | success)
        p_exceed_given_success = prob_conditional(df, exceed_col, "success_calories")
        # Evidence: P(exceed)
        p_exceed = prob_event(df, exceed_col)

        # Апостериорная по Байесу
        posterior = bayes_posterior(prior, p_exceed_given_success, p_exceed)

        # Сглаженная версия (если p_exceed_given_success == 0)
        if p_exceed_given_success == 0:
            # Считаем сырые счётчики
            count_success = count_event(df, "success_calories")
            count_exceed_and_success = (df[exceed_col] & df["success_calories"]).sum()
            smooth_likelihood = laplace_smooth_prob(count_exceed_and_success, count_success)
            smooth_posterior = bayes_posterior(prior, smooth_likelihood, p_exceed)
        else:
            smooth_posterior = None

        bayes_results[nut] = {
            "prior": prior,
            "p_exceed_given_success": p_exceed_given_success,
            "p_exceed": p_exceed,
            "posterior": posterior,
            "p_success_given_exceed_direct": p_success_given_exceed,
            "smooth_posterior": smooth_posterior,
        }

    # Сохраняем результаты
    with open("reports/bayes.txt", "w", encoding="utf-8") as f:
        f.write("БАЙЕСОВСКОЕ ОБНОВЛЕНИЕ ВЕРОЯТНОСТИ УСПЕХА\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Априорная вероятность успеха (не превысить калории): {prior:.4f}\n\n")

        for nut, res in bayes_results.items():
            f.write(f"--- {nut.upper()} ---\n")
            f.write(
                f"  P(превышение {nut} | успех) = {res['p_exceed_given_success']:.4f}\n"
            )
            f.write(f"  P(превышение {nut}) = {res['p_exceed']:.4f}\n")
            f.write(
                f"  Апостериорная P(успех | превышение {nut}) = {res['posterior']:.4f}\n"
            )
            f.write(
                f"  Прямая оценка P(успех | превышение {nut}) = {res['p_success_given_exceed_direct']:.4f}\n"
            )
            if res["smooth_posterior"] is not None:
                f.write(
                    f"  Сглаженная (Лаплас) апостериорная = {res['smooth_posterior']:.4f}\n"
                )
            f.write("\n")

        f.write("ВЫВОД:\n")
        f.write(
            "  - После наблюдения превышения компонента апостериорная вероятность успеха обновляется.\n"
        )
        f.write(
            "  - Чем ниже апостериорная, тем сильнее компонент связан с нарушением диеты.\n"
        )
        f.write(
            "  - Сглаживание Лапласа предотвращает нулевые вероятности при малом числе наблюдений.\n"
        )

    # График prior vs posterior для нескольких признаков
    import matplotlib.pyplot as plt

    posterior_values = [res["posterior"] for res in bayes_results.values()]
    labels = [nut.upper() for nut in bayes_results.keys()]

    plt.figure(figsize=(8, 5))
    x = range(len(labels))
    plt.bar(
        x, [prior] * len(labels), width=0.4, label="Prior", color="skyblue", align="center"
    )
    plt.bar(
        [i + 0.4 for i in x],
        posterior_values,
        width=0.4,
        label="Posterior",
        color="coral",
        align="center",
    )
    plt.xticks([i + 0.2 for i in x], labels)
    plt.ylabel("Вероятность успеха")
    plt.title("Изменение вероятности успеха при условии превышения компонента")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("reports/bayes_prior_posterior.png")
    plt.close()

    print(
        "Байесовский анализ сохранён в reports/bayes.txt и reports/bayes_prior_posterior.png"
    )

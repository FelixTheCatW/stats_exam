def bayes_posterior(prior: float, likelihood: float, evidence: float) -> float:
    if evidence == 0:
        return 0.0
    return likelihood * prior / evidence


def laplace_smooth_prob(successes: int, trials: int, alpha: float = 1.0) -> float:
    """Сглаживание Лапласа: (successes + alpha) / (trials + 2*alpha)"""
    if trials < 0:
        raise ValueError("trials не может быть отрицательным")
    return (successes + alpha) / (trials + 2 * alpha)

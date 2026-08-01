# src/block04_bootstrap.py
import numpy as np

from src.core.stats import mean, sem, std_sample


def ci_mean_normal_approx(values, z: float = 1.96):
    m = mean(values)
    se = sem(values)
    return (m - z * se, m + z * se)


def bootstrap_means(values, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = rng.choice(values, size=n, replace=True)
        means.append(mean(sample))
    return np.array(means)


def bootstrap_ci_mean(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42):
    means = bootstrap_means(values, n_boot, seed)
    low = np.percentile(means, 100 * alpha / 2)
    high = np.percentile(means, 100 * (1 - alpha / 2))
    return (low, high)

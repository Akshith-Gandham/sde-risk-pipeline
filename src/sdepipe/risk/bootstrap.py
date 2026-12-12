import numpy as np


def circular_block_means(x, block=10, n_boot=2000, seed=0):
    x = np.asarray(x, dtype=float)
    n = len(x)
    block = max(1, min(int(block), n))
    nb = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)) % n
    return x[idx.reshape(n_boot, -1)[:, :n]].mean(axis=1)


def circular_block_ci(x, block=10, n_boot=2000, level=0.95, seed=0):
    m = circular_block_means(x, block, n_boot, seed)
    a = 100 * (1 - level) / 2
    lo, hi = np.percentile(m, [a, 100 - a])
    return float(lo), float(hi)


def paired_ci(a, b, block=10, n_boot=2000, level=0.95, seed=0):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    lo, hi = circular_block_ci(d, block, n_boot, level, seed)
    return float(d.mean()), lo, hi

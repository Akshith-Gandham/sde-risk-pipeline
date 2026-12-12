import numpy as np

from sdepipe.risk.bootstrap import circular_block_ci, circular_block_means, paired_ci


def ar1(n, rho, rng):
    e = rng.standard_normal(n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    return x


def test_block_one_matches_iid_resampling_mean():
    x = np.random.default_rng(0).standard_normal(500)
    m = circular_block_means(x, block=1, n_boot=4000, seed=1)
    assert abs(m.mean() - x.mean()) < 0.01
    assert abs(m.std() - x.std() / np.sqrt(len(x))) < 0.005


def test_wraps_around_end_of_series():
    x = np.arange(20.0)
    m = circular_block_means(x, block=7, n_boot=500, seed=2)
    assert m.min() > x.min() and m.max() < x.max()


def test_block_ci_covers_better_than_iid_on_ar1():
    rng = np.random.default_rng(3)
    hit_block = hit_iid = 0
    trials = 150
    for k in range(trials):
        x = ar1(400, 0.7, rng)
        lo, hi = circular_block_ci(x, block=20, n_boot=300, seed=k)
        hit_block += lo <= 0 <= hi
        lo, hi = circular_block_ci(x, block=1, n_boot=300, seed=k)
        hit_iid += lo <= 0 <= hi
    assert hit_block / trials > 0.88
    assert hit_iid / trials < hit_block / trials - 0.08


def test_paired_ci_brackets_known_shift():
    rng = np.random.default_rng(4)
    base = ar1(600, 0.5, rng)
    mean, lo, hi = paired_ci(base + 0.5, base, block=10, seed=5)
    assert abs(mean - 0.5) < 1e-9
    assert lo <= 0.5 <= hi

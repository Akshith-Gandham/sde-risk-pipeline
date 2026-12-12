import numpy as np


def ou_drift(x, kappa=2.0, mu=0.0):
    return kappa * (mu - x)


def zhao_drift(x, theta=0.2):
    s = x.sum(axis=-1, keepdims=True)
    z = s / theta
    phi = 2 * z * np.exp(-z**2) - 8 * z * np.exp(-2 * z**2)
    return -x + phi


def simulate(drift, sigma, x0, horizon, steps, rng):
    n, d = x0.shape
    dt = horizon / steps
    paths = np.empty((n, steps + 1, d))
    paths[:, 0] = x0
    for m in range(steps):
        x = paths[:, m]
        dw = rng.normal(scale=np.sqrt(dt), size=(n, d))
        paths[:, m + 1] = x + drift(x) * dt + sigma(x) * dw
    return paths


def make_process(name, dim):
    if name == "ou":
        return ou_drift, lambda x: np.ones_like(x) * 0.5
    if name == "zhao":
        return zhao_drift, lambda x: np.ones_like(x)
    raise ValueError(name)

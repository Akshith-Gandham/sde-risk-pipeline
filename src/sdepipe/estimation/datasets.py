import numpy as np
import torch


def increments(paths, dt):
    x = paths[:, :-1].reshape(-1, paths.shape[-1])
    dx = (paths[:, 1:] - paths[:, :-1]).reshape(-1, paths.shape[-1])
    drift_label = dx / dt
    diff_label = dx**2 / (2 * dt)
    return x, drift_label, diff_label


def split_paths(paths, frac_train=0.7, frac_val=0.15, rng=None):
    n = paths.shape[0]
    idx = (rng or np.random.default_rng()).permutation(n)
    a, b = int(n * frac_train), int(n * (frac_train + frac_val))
    return paths[idx[:a]], paths[idx[a:b]], paths[idx[b:]]


def to_tensors(*arrays):
    return [torch.as_tensor(a, dtype=torch.float32) for a in arrays]

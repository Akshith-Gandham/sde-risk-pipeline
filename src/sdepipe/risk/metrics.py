import numpy as np


def var(losses, level=0.95):
    return float(np.quantile(losses, level))


def cvar(losses, level=0.95):
    q = np.quantile(losses, level)
    return float(losses[losses >= q].mean())


def coverage(truth, mean, std, z=1.96):
    return float((np.abs(truth - mean) <= z * std).mean())


def posterior_risk(terminal_values_by_draw, level=0.95):
    losses = [-np.asarray(v) for v in terminal_values_by_draw]
    cv = np.array([cvar(l, level) for l in losses])
    return cv.mean(), cv.std(), cv


def fit_std_scale(truth, mean, std, target=0.95, eps=1e-8):
    z = np.abs(truth - mean) / np.maximum(std, eps)
    return float(np.quantile(z.ravel(), target) / 1.96)

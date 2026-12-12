import numpy as np
import torch

from sdepipe.estimation.bnn import BayesMLP
from sdepipe.estimation.datasets import increments
from sdepipe.sim.processes import make_process, simulate


def test_simulate_shape():
    rng = np.random.default_rng(0)
    drift, sigma = make_process("zhao", 3)
    p = simulate(drift, sigma, rng.normal(size=(5, 3)), 1.0, 20, rng)
    assert p.shape == (5, 21, 3)


def test_increment_labels_recover_ou_drift():
    rng = np.random.default_rng(0)
    drift, sigma = make_process("ou", 1)
    p = simulate(drift, sigma, rng.normal(size=(2000, 1)), 1.0, 100, rng)
    x, y, _ = increments(p, 0.01)
    slope = np.polyfit(x[:, 0], y[:, 0], 1)[0]
    assert abs(slope - (-2.0)) < 0.3


def test_bnn_predict_has_spread():
    m = BayesMLP(2, 2, (8,))
    out = m.predict(torch.randn(10, 2), 20)
    assert out.shape == (20, 10, 2)
    assert out.std(0).mean() > 0

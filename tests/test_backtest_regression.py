import os

import pytest

from sdepipe.control.backtest import load_policy, load_windows, make_problem, run_policy

needs = pytest.mark.skipif(not os.path.exists("data/prices.csv") or not os.path.exists("results/liq_nft.pt"), reason="needs local data and trained policies")

EXPECTED = {"nodrift": (2.3271, 1.5341), "nft": (2.3234, 1.5374), "kft": (2.3367, 1.5322), "kft2": (2.3312, 1.5339)}


@needs
@pytest.mark.parametrize("name", list(EXPECTED))
def test_matches_logged_backtest(name):
    win = load_windows()
    prob = make_problem(win["cov"])
    c, r = run_policy(load_policy(name, prob.scale), win, prob)
    obj, cost = EXPECTED[name]
    assert abs(float((c + r).mean()) - obj) < 5e-4
    assert abs(float(c.mean()) - cost) < 5e-4

import torch

from sdepipe.control.gpi_pinn import PolicyNet, ValueNet, hjb_residual


def test_hjb_residual_shape():
    v, u = ValueNet(2), PolicyNet(2, 2)
    t, x = torch.rand(16, 1), torch.randn(16, 2)
    res = hjb_residual(
        v, u, t, x,
        f=lambda t, x, u: u,
        sigma=lambda t, x, u: torch.ones_like(x),
        running_cost=lambda t, x, u: (u**2).sum(-1),
    )
    assert res.shape == (16,)


def test_lq_exact_terminal_and_control_sign():
    from sdepipe.control.lq import default_lq

    prob = default_lq()
    x = torch.randn(8, 2)
    tT = torch.full((8, 1), prob.T)
    assert torch.allclose(prob.exact_value(tT, x), prob.terminal_cost(x), atol=1e-4)
    t0 = torch.zeros(8, 1)
    u = prob.exact_control(t0, x)
    assert u.shape == (8, 2)
    assert (u * (x @ prob._tB)).sum() < 0


def test_gpi_pinn_smoke_improves():
    from sdepipe.control.lq import default_lq
    from sdepipe.control.train import evaluate, fit_gpi_pinn

    torch.manual_seed(0)
    prob = default_lq()
    v, u = ValueNet(2, width=32, depth=2), PolicyNet(2, 2, width=32, depth=2)
    before = evaluate(prob, v, u, n=500)
    hist = fit_gpi_pinn(prob, v, u, outer=2, critic_steps=60, actor_steps=30, batch=256)
    after = evaluate(prob, v, u, n=500)
    assert len(hist) == 2
    assert after[0] < before[0]


def test_liquidation_full_cov_residual_and_riccati():
    import numpy as np

    from sdepipe.control.liquidation import LiqPolicy, LiqValue, LiquidationProblem, zero_drift

    cov3 = np.array([[2.0, 1.0, 0.1], [1.0, 1.5, 0.0], [0.1, 0.0, 0.05]])
    prob = LiquidationProblem(cov3, zero_drift, alpha=1.0)
    v, u = LiqValue(prob.scale), LiqPolicy(prob.scale)
    t, x = prob.sample(8)
    res = hjb_residual(v, u, t, x, prob.f, prob.sigma, prob.running_cost)
    assert res.shape == (8,)
    assert prob.riccati_control(t, x).shape == (8, 2)

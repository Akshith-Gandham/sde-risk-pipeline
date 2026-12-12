import numpy as np
import torch
from scipy.integrate import solve_ivp


class LQProblem:
    def __init__(self, A, B, Q, R, QT, sig, horizon):
        self.A, self.B, self.Q, self.R, self.QT = (np.asarray(m, dtype=float) for m in (A, B, Q, R, QT))
        self.sig = float(sig)
        self.T = float(horizon)
        self.dim = self.A.shape[0]
        self.n_ctrl = self.B.shape[1]
        self._tA, self._tB, self._tQ, self._tR, self._tQT = (
            torch.as_tensor(m, dtype=torch.float32) for m in (self.A, self.B, self.Q, self.R, self.QT)
        )
        self._solve()

    def _solve(self):
        d = self.dim
        Rinv = np.linalg.inv(self.R)

        def rhs(tau, y):
            P = y[: d * d].reshape(d, d)
            dP = self.Q + self.A.T @ P + P @ self.A - P @ self.B @ Rinv @ self.B.T @ P
            dc = self.sig**2 * np.trace(P)
            return np.concatenate([dP.ravel(), [dc]])

        y0 = np.concatenate([self.QT.ravel(), [0.0]])
        self._sol = solve_ivp(rhs, [0.0, self.T], y0, dense_output=True, rtol=1e-10, atol=1e-12)
        self._Rinv = Rinv

    def _pc(self, t):
        y = self._sol.sol(self.T - np.asarray(t, dtype=float).ravel())
        P = y[:-1].T.reshape(-1, self.dim, self.dim)
        P = 0.5 * (P + P.transpose(0, 2, 1))
        return P, y[-1]

    def exact_value(self, t, x):
        P, c = self._pc(t.detach().numpy())
        xn = x.detach().numpy()
        v = np.einsum("ni,nij,nj->n", xn, P, xn) + c
        return torch.as_tensor(v, dtype=torch.float32)

    def exact_control(self, t, x):
        P, _ = self._pc(t.detach().numpy())
        xn = x.detach().numpy()
        u = -np.einsum("ij,kj,nkl,nl->ni", self._Rinv, self.B, P, xn)
        return torch.as_tensor(u, dtype=torch.float32)

    def f(self, t, x, u):
        return x @ self._tA.T + u @ self._tB.T

    def sigma(self, t, x, u):
        return torch.full_like(x, self.sig)

    def running_cost(self, t, x, u):
        return ((x @ self._tQ) * x).sum(-1) + ((u @ self._tR) * u).sum(-1)

    def terminal_cost(self, x):
        return ((x @ self._tQT) * x).sum(-1)


def default_lq():
    return LQProblem(
        A=[[-0.2, 0.3], [0.1, -0.4]],
        B=[[1.0, 0.0], [0.5, 1.0]],
        Q=np.eye(2),
        R=np.eye(2),
        QT=np.eye(2),
        sig=0.3,
        horizon=1.0,
    )

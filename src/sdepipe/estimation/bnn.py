import math

import torch
from torch import nn


class BayesLinear(nn.Module):
    def __init__(self, n_in, n_out, prior_std=1.0):
        super().__init__()
        self.w_mu = nn.Parameter(torch.empty(n_out, n_in).normal_(0, 1 / math.sqrt(n_in)))
        self.w_rho = nn.Parameter(torch.full((n_out, n_in), -5.0))
        self.b_mu = nn.Parameter(torch.zeros(n_out))
        self.b_rho = nn.Parameter(torch.full((n_out,), -5.0))
        self.prior_std = prior_std
        self.frozen = None

    def sample(self):
        w = self.w_mu + nn.functional.softplus(self.w_rho) * torch.randn_like(self.w_mu)
        b = self.b_mu + nn.functional.softplus(self.b_rho) * torch.randn_like(self.b_mu)
        return w, b

    def forward(self, x):
        w, b = self.frozen if self.frozen is not None else self.sample()
        return x @ w.T + b

    def kl(self):
        total = 0.0
        for mu, rho in ((self.w_mu, self.w_rho), (self.b_mu, self.b_rho)):
            sig = nn.functional.softplus(rho)
            total = total + (
                torch.log(self.prior_std / sig) + (sig**2 + mu**2) / (2 * self.prior_std**2) - 0.5
            ).sum()
        return total


class BayesMLP(nn.Module):
    def __init__(self, n_in, n_out, hidden=(32, 32), prior_std=1.0):
        super().__init__()
        dims = [n_in, *hidden, n_out]
        self.layers = nn.ModuleList(
            BayesLinear(a, b, prior_std) for a, b in zip(dims[:-1], dims[1:])
        )

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = torch.relu(layer(x))
        return self.layers[-1](x)

    def kl(self):
        return sum(layer.kl() for layer in self.layers)

    def draw(self):
        for layer in self.layers:
            layer.frozen = layer.sample()

    def release(self):
        for layer in self.layers:
            layer.frozen = None

    @torch.no_grad()
    def predict(self, x, n_samples=50):
        outs = []
        for _ in range(n_samples):
            self.draw()
            outs.append(self(x))
        self.release()
        return torch.stack(outs)

    def snapshot(self):
        self.draw()
        snap = [layer.frozen for layer in self.layers]
        self.release()
        return snap

    def run(self, snap, x):
        for i, (w, b) in enumerate(snap):
            x = x @ w.T + b
            if i < len(snap) - 1:
                x = torch.relu(x)
        return x

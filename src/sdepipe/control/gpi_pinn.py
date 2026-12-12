import torch
from torch import nn


def mlp(n_in, n_out, width=64, depth=3):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.Tanh()]
        d = width
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class ValueNet(nn.Module):
    def __init__(self, dim, scale=None, **kw):
        super().__init__()
        self.net = mlp(1 + dim, 1, **kw)
        self.register_buffer("scale", torch.ones(dim) if scale is None else torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, t, x):
        return self.net(torch.cat([t, x / self.scale], dim=-1))


class PolicyNet(nn.Module):
    def __init__(self, dim, n_ctrl, scale=None, **kw):
        super().__init__()
        self.net = mlp(1 + dim, n_ctrl, **kw)
        self.register_buffer("scale", torch.ones(dim) if scale is None else torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, t, x):
        return self.net(torch.cat([t, x / self.scale], dim=-1))


def diffusion_term(v_x, x, a):
    total = 0.0
    for i in range(x.shape[1]):
        if a.dim() == 3 and a[:, i, :].abs().max() == 0:
            continue
        h = torch.autograd.grad(v_x[:, i].sum(), x, create_graph=True)[0]
        if a.dim() == 2:
            total = total + 0.5 * a[:, i] ** 2 * h[:, i]
        else:
            total = total + 0.5 * (a[:, i, :] * h).sum(-1)
    return total


def hjb_residual(value, policy, t, x, f, sigma, running_cost):
    t = t.requires_grad_(True)
    x = x.requires_grad_(True)
    v = value(t, x)
    ones = torch.ones_like(v)
    v_t = torch.autograd.grad(v, t, ones, create_graph=True)[0]
    v_x = torch.autograd.grad(v, x, ones, create_graph=True)[0]
    u = policy(t, x)
    trace = diffusion_term(v_x, x, sigma(t, x, u))
    drift = (v_x * f(t, x, u)).sum(-1)
    return v_t.squeeze(-1) + running_cost(t, x, u) + drift + trace


def hamiltonian(value, t, x, u, f, sigma, running_cost):
    t = t.requires_grad_(True)
    x = x.requires_grad_(True)
    v = value(t, x)
    ones = torch.ones_like(v)
    v_x = torch.autograd.grad(v, x, ones, create_graph=True)[0]
    trace = diffusion_term(v_x, x, sigma(t, x, u))
    return running_cost(t, x, u) + (v_x * f(t, x, u)).sum(-1) + trace


def critic_loss(value, policy, t, x, t_T, x_T, f, sigma, running_cost, terminal_cost):
    res = hjb_residual(value, policy, t, x, f, sigma, running_cost)
    term = value(t_T, x_T).squeeze(-1) - terminal_cost(x_T)
    return (res**2).mean() + (term**2).mean()


def actor_loss(value, policy, t, x, f, sigma, running_cost):
    u = policy(t, x)
    return hamiltonian(value, t, x, u, f, sigma, running_cost).mean()

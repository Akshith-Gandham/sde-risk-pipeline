import torch

from .gpi_pinn import actor_loss, critic_loss


def sample_domain(n, horizon, dim, box):
    t = torch.rand(n, 1) * horizon
    x = (torch.rand(n, dim) * 2 - 1) * box
    return t, x


def draw(problem, n, box):
    if hasattr(problem, "sample"):
        return problem.sample(n)
    return sample_domain(n, problem.T, problem.dim, box)


def draw_terminal(problem, n, box):
    if hasattr(problem, "sample_terminal"):
        return problem.sample_terminal(n)
    return torch.full((n, 1), problem.T), (torch.rand(n, problem.dim) * 2 - 1) * box


def fit_gpi_pinn(problem, value, policy, box=2.0, outer=20, critic_steps=400, actor_steps=200,
                 batch=1024, lr_critic=1e-3, lr_actor=1e-3, tol=1e-4, log=None):
    opt_v = torch.optim.Adam(value.parameters(), lr=lr_critic)
    opt_u = torch.optim.Adam(policy.parameters(), lr=lr_actor)
    frozen = lambda t, x: policy(t, x).detach()
    history = []
    for k in range(outer):
        c_loss = float("nan")
        for _ in range(critic_steps):
            t, x = draw(problem, batch, box)
            tT, xT = draw_terminal(problem, batch, box)
            loss = critic_loss(value, frozen, t, x, tT, xT, problem.f, problem.sigma,
                               problem.running_cost, problem.terminal_cost)
            opt_v.zero_grad()
            loss.backward()
            opt_v.step()
            c_loss = loss.item()
            if c_loss < tol:
                break
        a_loss = float("nan")
        for _ in range(actor_steps):
            t, x = draw(problem, batch, box)
            loss = actor_loss(value, policy, t, x, problem.f, problem.sigma, problem.running_cost)
            opt_u.zero_grad()
            loss.backward()
            opt_u.step()
            a_loss = loss.item()
        history.append((c_loss, a_loss))
        if log:
            log(k, c_loss, a_loss)
        if c_loss < tol and k > 0:
            break
    return history


def evaluate(problem, value, policy, n=5000, box=2.0, seed=123):
    g = torch.Generator().manual_seed(seed)
    t = torch.rand(n, 1, generator=g) * problem.T
    x = (torch.rand(n, problem.dim, generator=g) * 2 - 1) * box
    with torch.no_grad():
        v = value(t, x).squeeze(-1)
        u = policy(t, x)
    v_ex = problem.exact_value(t, x)
    u_ex = problem.exact_control(t, x)
    rel_v = ((v - v_ex) ** 2).mean().sqrt() / (v_ex**2).mean().sqrt()
    rel_u = ((u - u_ex) ** 2).mean().sqrt() / (u_ex**2).mean().sqrt()
    return rel_v.item(), rel_u.item()

import torch

from .bnn import BayesMLP


def fit_bnn(x, y, x_val, y_val, hidden=(32, 32), prior_std=1.0, kappa=1e-3,
            lr=1e-3, epochs=300, batch_size=4096):
    model = BayesMLP(x.shape[1], y.shape[1], hidden, prior_std)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state = float("inf"), None
    n = x.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            err = 0.5 * ((model(x[idx]) - y[idx]) ** 2).mean()
            loss = err + kappa * model.kl() / n
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = 0.5 * ((model.predict(x_val, 10).mean(0) - y_val) ** 2).mean().item()
        if val < best:
            best = val
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def summarize(model, x, n_samples=50):
    draws = model.predict(x, n_samples)
    return draws.mean(0), draws.std(0), draws

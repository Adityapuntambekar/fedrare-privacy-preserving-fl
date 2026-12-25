"""
Trains many small federations at once.

A per-patient audit needs thousands of target models. One model is tiny (3,331
parameters), so M of them are trained together as one batched tensor
computation: every weight has a leading dimension M and models never interact.

  train_fedavg  FedRare's own protocol (hospital_node/task.py): each round,
                every hospital runs `local_epochs` epochs of Adam (fresh
                optimiser, batch 16, dropout 0.2) from the global model, and
                the global model becomes the size-weighted average.
  train_dp      one step per round: every hospital clips each patient's
                gradient to norm C, adds Gaussian noise z*C/sqrt(K) to the sum
                and sends it encrypted; the released total carries z*C. See
                audit/dp.py for the accounting. z = 0 keeps only the clipping.

Aggregation runs in plaintext. results/evaluation/encryption_fidelity.csv
shows that over 20 repeats CKKS moved no weight by more than 1.1e-5, no
probability by more than 6e-7, and changed no prediction.

Membership scores are the logit margin of the true outcome,
log p_y - log(1 - p_y) (Carlini et al. 2022), for every patient:
  final       the global model at the end        (released model)
  trajectory  mean over the global models of all rounds (what a participating
              hospital really holds: it decrypts every round)
  update      the patient's own hospital's last local model (what the server
              would see WITHOUT encryption; FedAvg only)
"""

import math

import torch
import torch.nn.functional as F

BATCH, DROPOUT = 16, 0.2     # as in hospital_node


# ---------------------------------------------------------------------------
# Batched network: params = [(W (M, in, out), b (M, 1, out)), ...]
# ---------------------------------------------------------------------------

ARCHS = {"mlp": [64, 32], "logreg": [], "wide": [256, 128]}


def layer_sizes(arch, n_features, n_classes):
    return [n_features, *ARCHS[arch], n_classes]


def init_params(M, sizes, gen, shared=False):
    """PyTorch's default Linear initialisation, U(-1/sqrt(in), 1/sqrt(in)).
    shared=True starts all M models from the same weights: the server
    broadcasts the initial model, so a participating attacker knows it."""
    m = 1 if shared else M
    params = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        lim = 1 / math.sqrt(a)
        W = (torch.rand(m, a, b, generator=gen) * 2 - 1) * lim
        c = (torch.rand(m, 1, b, generator=gen) * 2 - 1) * lim
        params.append((W.expand(M, -1, -1).clone(), c.expand(M, -1, -1).clone()))
    return params


def forward(params, x, dropout=0.0, gen=None):
    for i, (W, b) in enumerate(params):
        x = torch.baddbmm(b, x, W)
        if i < len(params) - 1:
            x = torch.relu(x)
            if dropout > 0:
                keep = (torch.rand(x.shape, generator=gen) >= dropout).to(x.dtype)
                x = x * keep / (1 - dropout)
    return x


@torch.no_grad()
def logits_all(params, X):
    M = params[0][0].shape[0]
    return forward(params, X.unsqueeze(0).expand(M, -1, -1))


def margin(logits, y):
    """Logit of the true class's probability, per model and patient."""
    yy = y.view(1, -1, 1).expand(logits.shape[0], -1, 1)
    others = logits.scatter(2, yy, float("-inf"))
    return logits.gather(2, yy).squeeze(2) - torch.logsumexp(others, 2)


# ---------------------------------------------------------------------------
# FedAvg
# ---------------------------------------------------------------------------

def _local_adam(params, X, y, fit, epochs, lr, dropout, gen):
    """`epochs` of mini-batch Adam for M models on their own patients.
    fit: (M, n) patient indices. Adam is elementwise, so one optimiser over
    the stacked weights equals M separate optimisers."""
    M, n = fit.shape
    leaves = [t.clone().requires_grad_(True) for layer in params for t in layer]
    p = list(zip(leaves[0::2], leaves[1::2]))
    opt = torch.optim.Adam(leaves, lr=lr)
    for _ in range(epochs):
        order = fit.gather(1, torch.rand(M, n, generator=gen).argsort(1))
        for s in range(0, n, BATCH):
            idx = order[:, s:s + BATCH]
            out = forward(p, X[idx], dropout, gen)
            loss = F.cross_entropy(out.flatten(0, 1), y[idx].flatten(), reduction="none")
            opt.zero_grad()
            loss.view(M, -1).mean(1).sum().backward()
            opt.step()
    return [(W.detach(), b.detach()) for W, b in p]


def train_fedavg(X, y, fits, sizes, gen, init_gen, rounds, local_epochs=3, lr=0.01,
                 dropout=DROPOUT, shared_init=False, site=None, watch=None):
    """fits: one (M, n_h) index tensor per participating hospital. Pass `site`
    (hospital of every patient) to also return membership scores. `watch(model,
    parts)` is called every round with the model before it and each hospital's
    part of the total (audit/partner.py); it must not change them."""
    M = fits[0].shape[0]
    n = sum(f.shape[1] for f in fits)
    g = init_params(M, sizes, init_gen, shared_init)
    traj, updates = 0.0, None
    for _ in range(rounds):
        updates = [_local_adam(g, X, y, f, local_epochs, lr, dropout, gen) for f in fits]
        if watch is not None:
            watch(g, [[tuple(f.shape[1] / n * (a - b) for a, b in zip(p, q)) for p, q in zip(u, g)]
                      for f, u in zip(fits, updates)])
        g = [tuple(sum(f.shape[1] / n * u[l][j] for f, u in zip(fits, updates)) for j in (0, 1))
             for l in range(len(g))]
        if site is not None:
            traj = traj + margin(logits_all(g, X), y) / rounds
    if site is None:
        return g, None
    upd = torch.empty(M, len(y))
    for k, u in enumerate(updates):
        cols = torch.where(site == k)[0]
        upd[:, cols] = margin(logits_all(u, X[cols]), y[cols])
    return g, {"final": margin(logits_all(g, X), y), "trajectory": traj, "update": upd}


# ---------------------------------------------------------------------------
# Differentially private training
# ---------------------------------------------------------------------------

def _backprop(params, x, y):
    """Backpropagation by hand: for a linear layer the gradient of one patient is
    the outer product of its input a and its error d, so its squared norm is
    |d|^2 (|a|^2 + 1) (weights and bias) and no per-patient gradient has to be
    stored. x: (M, n, features), y: (M, n). Returns (inputs, errors, norms).
    """
    acts, pre = [x], []
    for i, (W, b) in enumerate(params):
        pre.append(torch.baddbmm(b, acts[-1], W))
        if i < len(params) - 1:
            acts.append(torch.relu(pre[-1]))
    d = torch.softmax(pre[-1], 2)
    d = d - F.one_hot(y, d.shape[2]).to(d.dtype)
    errs = [d]
    for i in range(len(params) - 1, 0, -1):
        d = torch.bmm(d, params[i][0].transpose(1, 2)) * (pre[i - 1] > 0)
        errs.insert(0, d)
    return acts, errs, sum((e ** 2).sum(2) * ((a ** 2).sum(2) + 1) for e, a in zip(errs, acts)).sqrt()


@torch.no_grad()
def clipped_grad_sums(params, x, y, C):
    """Sum over patients of cross-entropy gradients, each clipped to norm C."""
    acts, errs, norms = _backprop(params, x, y)
    c = (C / norms.clamp_min(1e-12)).clamp(max=1.0).unsqueeze(2)
    return [(torch.bmm(a.transpose(1, 2), e * c), (e * c).sum(1, keepdim=True)) for a, e in zip(acts, errs)]


@torch.no_grad()
def alignment(params, X, y, targets):
    """How far each patient's own gradient points along each target, (M, patients) per target.
    The gradient is scaled to length 1, so the clipping does not matter."""
    M = params[0][0].shape[0]
    acts, errs, norms = _backprop(params, X.unsqueeze(0).expand(M, -1, -1), y.view(1, -1).expand(M, -1))
    return [sum(((torch.bmm(a, W) + b) * e).sum(2) for a, e, (W, b) in zip(acts, errs, t)) / norms.clamp_min(1e-12)
            for t in targets]


@torch.no_grad()
def train_dp(X, y, fits, sizes, gen, init_gen, steps, lr, C, z, shared_init=False, site=None, score_every=5,
             watch=None):
    """Noise is drawn per hospital, exactly as deployed. The step divides by the
    fixed, public number of training patients. (A real deployment must draw the
    noise from a cryptographic generator; this simulation uses PyTorch's.)
    `watch` as in train_fedavg; here a part is a noisy sum of clipped gradients."""
    M, K = fits[0].shape[0], len(fits)
    n = sum(f.shape[1] for f in fits)
    params = init_params(M, sizes, init_gen, shared_init)
    traj, n_scored = 0.0, 0
    for t in range(1, steps + 1):
        total, parts = None, []
        for f in fits:
            g = clipped_grad_sums(params, X[f], y[f], C)
            if z > 0:
                sd = z * C / math.sqrt(K)
                g = [tuple(v + sd * torch.randn(v.shape, generator=gen) for v in layer) for layer in g]
            total = g if total is None else [tuple(a + b for a, b in zip(p, q)) for p, q in zip(total, g)]
            if watch is not None:
                parts.append(g)
        if watch is not None:
            watch(params, parts)
        params = [tuple(w - lr / n * v for w, v in zip(p, q)) for p, q in zip(params, total)]
        if site is not None and (t % score_every == 0 or t == steps):
            traj = traj + margin(logits_all(params, X), y)
            n_scored += 1
    if site is None:
        return params, None
    return params, {"final": margin(logits_all(params, X), y), "trajectory": traj / n_scored}

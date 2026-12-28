"""
Checks for the audit code, on small made-up inputs (seconds on a CPU; the
patient data are not used).   Run: python -m pytest tests/test_audit.py -q
"""

import math
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.integrate import quad
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from audit import cohorts, dp, engine, hospitals, partner, rarity, run_audit, stats, utility  # noqa: E402
from hospital_node.model import CirrhosisMLP  # noqa: E402


# --- privacy accounting ----------------------------------------------------

@pytest.mark.parametrize("mu,eps", [(0.5, 0.3), (1.0, 1.0), (2.0, 4.0)])
def test_delta_matches_numerical_integration(mu, eps):
    """delta(eps) = integral of max(0, p - e^eps q) for N(mu, 1) against N(0, 1)."""
    f = lambda x: max(0.0, norm.pdf(x, mu) - np.exp(eps) * norm.pdf(x))  # noqa: E731
    crossing = eps / mu + mu / 2
    numeric = quad(f, crossing, mu + 12)[0]
    assert dp.delta_of_eps(mu, eps) == pytest.approx(numeric, rel=1e-6)


@pytest.mark.parametrize("eps", [1, 3, 8])
def test_calibration_round_trip(eps):
    z = dp.noise_multiplier(eps, steps=50, K=4)
    assert dp.eps_of_mu(dp.mu_total(z, 50, 4, "participant")) == pytest.approx(eps, abs=1e-6)


def test_views_are_ordered_and_match_the_closed_form():
    z = dp.noise_multiplier(3, 50, 4)
    e = {v: dp.eps_of_mu(dp.mu_total(z, 50, 4, v)) for v in ("outsider", "participant", "server_no_he")}
    assert e["outsider"] < e["participant"] < e["server_no_he"]
    assert dp.noise_share("participant", 4) == pytest.approx(np.sqrt(3 / 4))
    assert dp.noise_share("coalition", 4, m=1) == dp.noise_share("participant", 4)
    assert dp.noise_share("coalition", 4, m=3) == dp.noise_share("server_no_he", 4)


# --- statistics ------------------------------------------------------------

def test_nadeau_bengio_by_hand():
    r = stats.nadeau_bengio([1.0, 2.0, 3.0, 4.0], 0.25)      # mean 2.5, var 5/3
    assert r["t"] == pytest.approx(2.5 / np.sqrt((0.25 + 0.25) * 5 / 3))


def test_holm_and_bh():
    np.testing.assert_allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    np.testing.assert_allclose(stats.benjamini_hochberg([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])


def test_clopper_pearson_edges():
    lo, hi = stats.clopper_pearson([0, 10, 0], [10, 10, 0])
    assert lo[0] == 0 and hi[0] == pytest.approx(1 - 0.025 ** (1 / 10))
    assert hi[1] == 1 and lo[1] == pytest.approx(0.025 ** (1 / 10))
    assert (lo[2], hi[2]) == (0, 1)


def test_decomposed_fpc_recovers_a_known_variance():
    pop, rem, fa, fb = 2.0, 0.5, 0.75, 0.5
    assert stats.decomposed_fpc(fa * pop + rem, fb * pop + rem, fa, fb) == pytest.approx(pop + rem)


def test_fpc_removes_the_finite_pool_effect():
    """Means of half the pool vary less than means of fresh samples, by the factor fpc() returns."""
    rng = np.random.default_rng(0)
    pool = rng.normal(size=100)
    means = [rng.choice(pool, 50, replace=False).mean() for _ in range(20_000)]
    _, f_out = stats.fpc(50, 101)            # OUT: drawn from the other 100
    assert np.var(means) / f_out == pytest.approx(pool.var(ddof=1) / 50, rel=0.05)


def test_disparity_test_two_sided_behaviour():
    rng = np.random.default_rng(0)
    v = rng.normal(0, 0.1, (200, 3))
    assert stats.disparity_test(v, "abc")[1] > 0.01
    v[:, 1] += 0.1
    F, p, rows = stats.disparity_test(v, "abc")
    assert p < 1e-6 and rows[0]["difference"] < 0 and rows[0]["p_bh"] < 0.01


def test_permutation_ignores_differences_between_hospitals():
    strata = np.repeat([0, 1], 100)
    value = strata * 1.0                       # differs by hospital only
    group = np.r_[np.arange(100) < 5, np.arange(100) < 50]
    diff, p = stats.stratified_permutation(value, group, strata, n_perm=500)
    assert diff > 0 and p == 1.0


# --- training engine -------------------------------------------------------

def test_batched_forward_matches_the_fedrare_model():
    models = [CirrhosisMLP().eval() for _ in range(3)]
    params = [(torch.stack([m.net[i].weight.detach().T for m in models]),
               torch.stack([m.net[i].bias.detach()[None] for m in models])) for i in (0, 3, 6)]
    X = torch.randn(7, 17)
    want = torch.stack([m(X) for m in models]).detach()
    torch.testing.assert_close(engine.logits_all(params, X), want, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("arch", ["mlp", "logreg"])
def test_clipped_sums_match_per_patient_autograd(arch):
    g = torch.Generator().manual_seed(0)
    params = engine.init_params(2, engine.layer_sizes(arch, 17, 3), g)
    x, y = torch.randn(2, 9, 17, generator=g) * 3, torch.randint(0, 3, (2, 9), generator=g)
    C = 1.0
    got = engine.clipped_grad_sums(params, x, y, C)
    for m in range(2):
        total = None
        for i in range(9):
            leaves = [t[m:m + 1].clone().requires_grad_(True) for layer in params for t in layer]
            out = engine.forward(list(zip(leaves[0::2], leaves[1::2])), x[m:m + 1, i:i + 1])
            torch.nn.functional.cross_entropy(out[0], y[m, i:i + 1]).backward()
            grads = [t.grad for t in leaves]
            norm_ = torch.sqrt(sum((t ** 2).sum() for t in grads))
            grads = [t * min(1.0, C / float(norm_)) for t in grads]
            total = grads if total is None else [a + b for a, b in zip(total, grads)]
        flat = [t[m:m + 1] for layer in got for t in layer]
        for a, b in zip(flat, total):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


def test_one_patient_moves_the_sum_by_at_most_C():
    g = torch.Generator().manual_seed(1)
    params = engine.init_params(1, engine.layer_sizes("mlp", 17, 3), g)
    x, y = torch.randn(1, 6, 17, generator=g) * 10, torch.randint(0, 3, (1, 6), generator=g)
    a = engine.clipped_grad_sums(params, x, y, 0.5)
    b = engine.clipped_grad_sums(params, x[:, 1:], y[:, 1:], 0.5)
    moved = torch.sqrt(sum(((p - q) ** 2).sum() for s, t in zip(a, b) for p, q in zip(s, t)))
    assert float(moved) <= 0.5 + 1e-5


def _toy(n=40, M=6):
    g = torch.Generator().manual_seed(0)
    X = torch.randn(n, 5, generator=g)
    y = (X[:, 0] > 0).long()
    site = (torch.arange(n) >= n // 2).long()
    fits = [torch.stack([torch.where(site == k)[0][torch.randperm(n // 2, generator=g)[:10]] for _ in range(M)])
            for k in (0, 1)]
    return X, y, site, fits, engine.layer_sizes("mlp", 5, 2)


def test_training_learns_and_returns_every_view():
    X, y, site, fits, sizes = _toy()
    gens = lambda: (torch.Generator().manual_seed(1), torch.Generator().manual_seed(2))  # noqa: E731
    _, s = engine.train_fedavg(X, y, fits, sizes, *gens(), rounds=20, site=site)
    assert set(s) == {"final", "trajectory", "update"}
    assert all(v.shape == (6, 40) and torch.isfinite(v).all() for v in s.values())
    assert (s["final"] > 0).float().mean() > 0.7
    _, d = engine.train_dp(X, y, fits, sizes, *gens(), steps=60, lr=1.0, C=1.0, z=0.0, site=site)
    assert (d["final"] > 0).float().mean() > 0.7


def test_noise_scale_of_the_released_total():
    """With zero-size steps removed, the weights move only by noise of sd lr/n * z * C per step."""
    X, y, site, fits, sizes = _toy(M=200)
    a, _ = engine.train_dp(X, y, fits, sizes, torch.Generator().manual_seed(1), torch.Generator().manual_seed(2),
                           steps=1, lr=20.0, C=1e-6, z=2e6)      # gradients negligible, noise sd = 2
    b = engine.init_params(200, sizes, torch.Generator().manual_seed(2))
    assert float((a[0][0] - b[0][0]).std()) == pytest.approx(20.0 / 20 * 2.0, rel=0.05)


# --- the check beside T5 ----------------------------------------------------

def _cohort_table(rng, gap, shared, patients=60, draws=20, held=15):
    """`shared` is how much whole cohorts differ from each other."""
    rows, base = [], rng.normal(0.6, 0.02, patients)
    for level in (0.05, 0.50):
        for d in range(draws):
            who, bump = rng.choice(patients, held, replace=False), rng.normal(0, shared)
            rows.append(pd.DataFrame({"level": level, "draw": d, "patient": who, "group": "thinned",
                                      "auc": base[who] + gap * (level == 0.05) + bump + rng.normal(0, 0.01, held)}))
    return pd.concat(rows)


def test_cohort_check_agrees_with_t5_and_sees_shared_cohorts():
    rng = np.random.default_rng(0)
    long = _cohort_table(rng, gap=0.1, shared=0.05)
    per = long.groupby(["level", "group", "patient"], as_index=False).auc.mean()
    d, _ = rarity.paired(per)
    each, r = rarity.by_cohort(long, n_boot=500)
    assert r["difference"] == pytest.approx(d.mean()) and r["patients"] == len(d) and len(each) == 40
    lo, hi = stats.bootstrap_mean_ci(d)                    # patients only: blind to the shared part
    assert r["ci_high"] - r["ci_low"] > 1.5 * (hi - lo)


def test_cohort_check_covers_zero_when_rarity_does_nothing():
    rng = np.random.default_rng(1)
    hit = [r["ci_low"] <= 0 <= r["ci_high"] for r in
           (rarity.by_cohort(_cohort_table(rng, gap=0.0, shared=0.05), n_boot=200)[1] for _ in range(60))]
    assert np.mean(hit) > 0.85


# --- the second model ------------------------------------------------------

def test_each_model_uses_its_own_settings(tmp_path, monkeypatch):
    """Logistic regression must never fall back on the network's settings, or change them."""
    monkeypatch.setattr(run_audit, "SETTINGS", str(tmp_path / "dp_settings.json"))
    (tmp_path / "dp_settings.json").write_text('{"steps": 3, "lr": 0.1, "C": 1.0}')
    X, y, site, fits, sizes = _toy()
    gens = lambda: (torch.Generator().manual_seed(1), torch.Generator().manual_seed(2))  # noqa: E731
    one = engine.layer_sizes("logreg", 5, 2)
    with pytest.raises(FileNotFoundError, match="--arch logreg"):
        run_audit.train("dp_inf", X, y, fits, one, *gens(), 2, arch="logreg")
    (tmp_path / "dp_settings_logreg.json").write_text('{"steps": 7, "lr": 0.2, "C": 2.0}')
    p, _, info = run_audit.train("dp", X, y, fits, one, *gens(), 2, eps=3.0, arch="logreg")
    assert len(p) == 1 and info["steps"] == 7
    assert info["z"] == pytest.approx(dp.noise_multiplier(3.0, 7, 2))
    assert run_audit.train("dp", X, y, fits, sizes, *gens(), 2, eps=3.0)[2]["steps"] == 3


def test_both_models_are_scored_on_the_same_patients():
    c = cohorts.load("synthetic")
    fits, tests = utility.make_splits(c, 2)
    a, b = (utility.score(c, utility.arm_probs(c, "fedavg", None, fits, 1, arch=k), tests) for k in ("mlp", "logreg"))
    assert (a[["split", "outcome", "n_positive"]] == b[["split", "outcome", "n_positive"]]).all().all()
    assert not np.allclose(a.auroc, b.auroc)


# --- the stronger partner attack ------------------------------------------

@pytest.mark.parametrize("arch", ["mlp", "logreg"])
def test_alignment_matches_autograd(arch):
    g = torch.Generator().manual_seed(0)
    sizes = engine.layer_sizes(arch, 17, 3)
    params, target = engine.init_params(2, sizes, g), engine.init_params(2, sizes, g)
    X, y = torch.randn(5, 17, generator=g), torch.randint(0, 3, (5,), generator=g)
    got, = engine.alignment(params, X, y, [target])
    for m in range(2):
        for i in range(5):
            leaves = [t[m:m + 1].clone().requires_grad_(True) for layer in params for t in layer]
            out = engine.forward(list(zip(leaves[0::2], leaves[1::2])), X[None, i:i + 1])
            torch.nn.functional.cross_entropy(out[0], y[i:i + 1]).backward()
            grad = torch.cat([t.grad.flatten() for t in leaves])
            want = grad @ torch.cat([t[m].flatten() for layer in target for t in layer]) / grad.norm()
            assert float(got[m, i]) == pytest.approx(float(want), abs=1e-5)


@pytest.mark.parametrize("kind", ["fedavg", "dp"])
def test_watching_changes_nothing_and_shows_the_true_parts(kind):
    X, y, site, fits, sizes = _toy()
    seen = []

    def run(watch=None):
        gens = torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
        if kind == "fedavg":
            return engine.train_fedavg(X, y, fits, sizes, *gens, rounds=2, watch=watch)[0]
        return engine.train_dp(X, y, fits, sizes, *gens, steps=5, lr=1.0, C=1.0, z=2.0, watch=watch)[0]

    plain, watched = run(), run(lambda model, parts: seen.append((model, parts)))
    for p, q in zip(plain, watched):
        assert torch.equal(p[0], q[0]) and torch.equal(p[1], q[1])
    # the parts of the last round, added to the model before it, give the final model
    model, parts = seen[-1]
    scale = 1.0 if kind == "fedavg" else -1.0 / 20
    total = partner.others(parts + [None], len(parts))       # leave out nobody
    for before, step, after in zip(model, total, watched):
        torch.testing.assert_close(before[0] + scale * step[0], after[0], atol=1e-5, rtol=1e-4)


def test_partner_subtracts_only_its_own_part():
    part = lambda v: [(torch.full((1, 2, 2), v), torch.full((1, 1, 2), v))]  # noqa: E731
    W, b = partner.others([part(1.0), part(10.0), part(100.0)], 1)[0]
    assert (W == 101.0).all() and (b == 101.0).all()


# --- more hospitals ------------------------------------------------------

def test_who_holds_which_patient_does_not_matter():
    """Protected training adds up all patients, so only the noise can depend on the number of hospitals."""
    X, y, _, fits, sizes = _toy()
    everyone = torch.cat(fits, 1)
    order = torch.randperm(everyone.shape[1], generator=torch.Generator().manual_seed(3))
    many = list(everyone[:, order].split(3, 1))                  # the same patients, dealt out again
    assert len(many) != len(fits)
    models = [engine.train_dp(X, y, f, sizes, torch.Generator().manual_seed(1), torch.Generator().manual_seed(2),
                              steps=20, lr=0.3, C=0.5, z=0.0)[0] for f in (fits, many, [everyone])]
    for other in models[1:]:
        for p, q in zip(models[0], other):
            torch.testing.assert_close(p[0], q[0], atol=1e-5, rtol=1e-4)


def test_shares_of_noise_add_up_to_one_draw():
    """K shares of z * C / sqrt(K) have the spread of one draw of z * C, which audit/hospitals.py uses."""
    g = torch.Generator().manual_seed(0)
    z, C = 5.0, 0.5
    for K in hospitals.HOSPITALS:
        total = sum(z * C / math.sqrt(K) * torch.randn(200_000, generator=g) for _ in range(K))
        assert float(total.std()) == pytest.approx(z * C, rel=0.01)


@pytest.mark.parametrize("K", hospitals.HOSPITALS)
def test_noise_without_encryption_grows_with_the_network(K):
    with_, without = (dp.noise_multiplier(3, 100, K, view=v) for v in hospitals.VIEW.values())
    assert without / with_ == pytest.approx(math.sqrt(K - 1), rel=1e-9)
    # and both give the same guarantee to the observer they are meant for
    for z, view in ((with_, "participant"), (without, "server_no_he")):
        assert dp.eps_of_mu(dp.mu_total(z, 100, K, view)) == pytest.approx(3.0, abs=1e-6)


# --- preprocessing ---------------------------------------------------------

def test_scaling_uses_no_other_patient():
    full = cohorts.scale([1.0, 5.0, np.nan], 0.3, 20.0, log=True)
    alone = cohorts.scale([1.0], 0.3, 20.0, log=True)
    assert full[0] == alone[0] and full[2] == 0.0 and np.abs(full).max() <= cohorts.CLAMP

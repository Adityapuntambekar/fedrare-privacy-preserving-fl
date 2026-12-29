"""
Invented stroke patients, for planning only. The trial's data file was not opened.

From the trial's papers: the variables known at randomisation, 19,435 patients in 467
hospitals, 26.4% aged over 80, 67% scanned first (Sandercock et al. 2011,
10.1186/1745-6215-12-101), and how often each outcome occurred (Lancet 1997, PubMed
9174558). Everything else below, including every other frequency, the links between
variables, the risk formulas and the spread of hospital sizes, is a rough guess set by hand.
"""
import numpy as np

HOSPITALS, PATIENTS, MIN_HOSPITAL = 467, 19435, 10
# share of patients with each outcome. Published: death14, recur14, bleed14, bad6. Guessed: rare14.
RATES = {"rare14": 0.004, "bleed14": 0.008, "recur14": 0.034, "death14": 0.092, "bad6": 0.629}
# columns: age, blood pressure, delay | sex, waking, AF, CT, infarct, heparin, aspirin | 8 deficits | drowsy, unconscious | TACS, PACS, POCS, LACS
FEATURES = 24            # the 23 inputs of methods.INPUTS, then lacunar stroke (the reference, not used)


def patients(n, seed=0, curved=False):
    """X (n, 24) already scaled by fixed ranges, and the risk score of every outcome (before its intercept)."""
    g = np.random.default_rng([1997, seed])
    s = g.normal(size=n)                                                     # hidden severity
    link = lambda r: r * s + np.sqrt(1 - r * r) * g.normal(size=n)
    yes = lambda p, r=0.0: (link(r) > np.sqrt(2) * _erfinv(1 - 2 * p)).astype(float)
    age = np.clip(72 + 11.6 * (0.25 * s + np.sqrt(1 - .0625) * g.normal(size=n)), 20, 99)   # about 26% over 80
    sbp, delay = np.clip(160 + 27 * g.normal(size=n), 80, 290), np.clip(g.gamma(2.2, 9, n), 1, 48)
    c = link(0.75); coma, drowsy = (c > 2.15).astype(float), ((c > 0.75) & (c <= 2.15)).astype(float)
    t = link(0.7); kind = np.where(t > .7, 0, np.where(t > -.35, 1, np.where(g.random(n) < .32, 2, 3)))
    sub = np.eye(4)[kind]
    deficits = np.column_stack([yes(p, r) for p, r in ((.72, .5), (.86, .5), (.75, .5), (.44, .3), (.17, .5), (.17, .4), (.11, .1), (.07, 0))])
    flags = np.column_stack([yes(.47), yes(.29), yes(.17, .2), yes(.67), yes(.33, .3), yes(.02), yes(.21)])
    a, b, d = (age - 72.5) / 11.25, (sbp - 160) / 27.5, (delay - 24) / 12
    X = np.column_stack([a, b, d, flags, deficits, drowsy, coma, sub]).clip(-4, 4).astype(np.float32)
    af, infarct = flags[:, 2], flags[:, 4]
    core = .55 * a + .9 * drowsy + 2.2 * coma + .8 * sub[:, 0] - .5 * sub[:, 3] + .25 * af + .25 * infarct + .15 * deficits.sum(1)
    if curved:
        core = core + .35 * b * b - .3 + 1.2 * ((a > .6) & (drowsy + coma > 0)) - .8 * ((a < -.5) & (sub[:, 0] > 0))
    risk = {"death14": core, "bad6": .9 * core + .35 * deficits[:, 1] + .35 * deficits[:, 2],
            "recur14": .15 * a + .3 * af + .2 * b + .2 * sub[:, 0], "bleed14": .3 * af + .35 * infarct + .25 * b + .3 * sub[:, 0],
            "rare14": .3 * a + .4 * deficits[:, 2] + .3 * sub[:, 0]}
    return X, risk


def _erfinv(x):
    from scipy.special import erfinv
    return erfinv(x)


def outcome(risk, rate, seed=0):
    """0/1 outcome with this risk score, the intercept set so that `rate` of all patients have it."""
    from scipy.optimize import brentq
    k = brentq(lambda k: (1 / (1 + np.exp(-risk - k))).mean() - rate, -20, 20)
    p = 1 / (1 + np.exp(-risk - k))
    return (np.random.default_rng([7, seed]).random(len(p)) < p).astype(int), p


def hospitals(n, seed=0):
    """Hospital of every patient: average 41.6 patients, very uneven sizes, at least MIN_HOSPITAL."""
    g = np.random.default_rng([467, seed]); sizes = []
    while sum(sizes) < n:
        v = int(round(g.lognormal(np.log(41.6) - .5, 1.0)))
        if v >= MIN_HOSPITAL: sizes.append(v)
    site = np.repeat(np.arange(len(sizes)), sizes)[:n]
    if (site == site[-1]).sum() < MIN_HOSPITAL: site[site == site[-1]] = max(site[-1] - 1, 0)
    return g.permutation(site)

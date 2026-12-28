"""
Checks for the three locks, on made-up data (seconds on a CPU).
Run: python -m pytest tests/test_locks.py -q      Needs: pip install openfhe
"""

import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
pytest.importorskip("openfhe")

from cryptography.exceptions import InvalidTag  # noqa: E402

from audit import dp, engine, rarity  # noqa: E402
from locks import noise, protocol, split_key  # noqa: E402


@pytest.fixture(scope="module")
def keys():
    return split_key.ceremony(4)


# --- lock 1: split key -----------------------------------------------------

def test_all_hospitals_together_open_the_total(keys):
    cc, H = keys
    v = np.random.default_rng(0).normal(size=(4, 3332))
    total = split_key.add(cc, [h.encrypt(x) for h, x in zip(H, v)])
    pieces = [h.open_piece(total, "r1") for h in H]
    for h in H:                                   # every hospital reads the same total
        assert np.abs(h.combine(pieces, 3332, "r1") - v.sum(0)).max() < 1e-4


def raw_attempt(H, ct, who):
    """Combines the pieces of `who` only, bypassing the count check, as an attacker would.
    Returns what comes out, or None if the library refuses to decode it."""
    from openfhe import BINARY, DeserializeCiphertextString
    raw = DeserializeCiphertextString(ct, BINARY)
    parts = [(H[i].cc.MultipartyDecryptLead if n == 0 else H[i].cc.MultipartyDecryptMain)([raw], H[i].share)[0]
             for n, i in enumerate(who)]
    try:
        out = H[0].cc.MultipartyDecryptFusion(parts)
        out.SetLength(3332)
        return np.array(out.GetRealPackedValue())
    except RuntimeError:
        return None


@pytest.mark.parametrize("who", [[0], [1], [0, 1], [0, 1, 2], [1, 2, 3]])
def test_fewer_hospitals_cannot_open_an_update(keys, who):
    _, H = keys
    secret = np.random.default_rng(1).normal(size=3332)
    ct = H[next(i for i in range(4) if i not in who)].encrypt(secret)
    got = raw_attempt(H, ct, who)
    assert got is None or abs(np.corrcoef(got, secret)[0, 1]) < 0.1
    # control: the same route with all four pieces does open it
    np.testing.assert_allclose(raw_attempt(H, ct, [0, 1, 2, 3]), secret, atol=1e-4)


def test_combine_wants_every_piece(keys):
    _, H = keys
    ct = H[0].encrypt([1.0, 2.0])
    with pytest.raises(ValueError):
        H[0].combine([h.open_piece(ct, "x") for h in H[:3]], 2, "x")


def test_server_cannot_read_or_swap_the_pieces(keys):
    _, H = keys
    ct = H[0].encrypt([1.0, 2.0])
    pieces = [h.open_piece(ct, "r1") for h in H]
    with pytest.raises(InvalidTag):               # a piece replayed in another round
        H[0].combine(pieces, 2, "r2")
    with pytest.raises(InvalidTag):               # a piece altered on the way
        H[0].combine([pieces[0][:-1] + bytes([pieces[0][-1] ^ 1])] + pieces[1:], 2, "r1")


def test_values_that_would_overflow_are_refused(keys):
    _, H = keys
    for bad in ([split_key.LIMIT * 2], [float("nan")], np.zeros(split_key.SLOTS + 1)):
        with pytest.raises(ValueError):
            H[0].encrypt(bad)


def test_keys_survive_a_round_trip_to_disk(keys, tmp_path):
    split_key.save(*keys, folder=str(tmp_path))
    H = [split_key.load_hospital(i + 1, str(tmp_path)) for i in range(4)]
    total = split_key.add(split_key.load_server(str(tmp_path)), [h.encrypt([float(i), 1.0]) for i, h in enumerate(H)])
    got = H[2].combine([h.open_piece(total, 0) for h in H], 2, 0)
    np.testing.assert_allclose(got, [6.0, 4.0], atol=1e-4)
    assert sorted(os.listdir(tmp_path / "server")) == ["context.bin", "public.bin"]   # nothing secret


def test_a_key_serves_one_training_only(tmp_path):
    folder = str(tmp_path)
    cc, H = split_key.ceremony(2)
    split_key.save(cc, H, folder)
    split_key.claim(1, folder)
    with pytest.raises(RuntimeError):             # a second training with the same key
        split_key.claim(1, folder)
    split_key.claim(2, folder)                    # the other hospital has its own mark
    split_key.save(*split_key.ceremony(2), folder)
    split_key.claim(1, folder)                    # new keys can be used again
    ct = H[0].encrypt([1.0])
    H[0].openings = split_key.MAX_OPENINGS - 1
    H[0].open_piece(ct, 0)
    with pytest.raises(RuntimeError):             # too many openings in one training
        H[0].open_piece(ct, 1)


# --- locks 2 and 3: noise and scores ---------------------------------------

def test_secure_normal_is_standard_normal():
    x = noise.secure_normal(200_000)
    assert abs(x.mean()) < 0.01 and abs(x.std() - 1) < 0.01 and np.isfinite(x).all()


def _data(n=30, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 17, generator=g) * 3, torch.randint(0, 3, (n,), generator=g)


def test_one_patient_moves_the_vector_by_at_most_C_scores_included():
    X, y = _data()
    m, C = noise.start_model([17, 64, 32, 3]), 0.7
    full = noise.contribution(m, X, y, C, 0.0, 4, 1)
    moved = [np.linalg.norm(full - noise.contribution(m, X[np.arange(30) != i], y[np.arange(30) != i], C, 0.0, 4, 1))
             for i in range(30)]
    assert max(moved) <= C + 1e-5 and max(moved) > 0.9 * C


def test_noise_share_has_the_promised_size():
    X, y = _data(2)
    m = noise.start_model([17, 64, 32, 3])
    clean = noise.contribution(m, X, y, 1.0, 0.0, 4, 1)
    sd = np.std(np.concatenate([noise.contribution(m, X, y, 1.0, 6.0, 4, 1) - clean for _ in range(20)]))
    assert sd == pytest.approx(6.0 / 2, rel=0.02)


def _small_federation():
    X, y = _data(80)
    fits, sizes = [np.arange(i, 80, 4) for i in range(4)], [17, 64, 32, 3]
    C = np.sqrt(1 - noise.SCORE_SHARE ** 2)       # the score takes a small part of each patient's length
    want, _ = engine.train_dp(X, y, [torch.as_tensor(f)[None] for f in fits], sizes, torch.Generator(),
                              torch.Generator().manual_seed(0), steps=8, lr=0.5, C=C, z=0.0)
    return X, y, fits, sizes, noise.flatten(want)


def test_the_locks_do_the_same_maths_as_the_audited_simulation():
    """audit/engine.py is what the audit attacks, so the real protocol must train the same model."""
    X, y, fits, sizes, want = _small_federation()
    m = noise.start_model(sizes)
    for _ in range(8):
        total = sum(noise.contribution(m, X[f], y[f], 1.0, 0.0, 4, 80) for f in fits)
        m, _ = noise.apply_total(m, total, 0.5, 1.0)
    assert np.abs(noise.flatten(m) - want).max() < 1e-6


def test_opening_error_stays_tiny_over_many_rounds(keys):
    cc, H = keys
    v = np.random.default_rng(0).normal(size=(4, 3332))
    for r in range(30):
        total = split_key.add(cc, [h.encrypt(x) for h, x in zip(H, v)])
        assert np.abs(H[r % 4].combine([h.open_piece(total, r) for h in H], 3332, r) - v.sum(0)).max() < 5e-6


def test_encrypted_run_gives_the_same_model(keys):
    """The bound is loose on purpose. Rounding of 1e-6 can flip a ReLU unit that sits exactly at zero, which
    moves a few weights by about 1e-3, with or without encryption. The two tests above are the strict ones."""
    X, y, fits, sizes, want = _small_federation()
    H, rep = protocol.run(X.numpy(), y.numpy(), fits, sizes, steps=8, lr=0.5, C=1.0, z=0.0, key_pairs=keys)
    for h in H:
        got = noise.flatten(h.model)
        assert np.abs(got - want).max() < 5e-3 and np.median(np.abs(got - want)) < 1e-4
    assert 0 <= rep["accuracy_reported"] <= 1


def test_hidden_score_is_the_real_accuracy_plus_only_the_promised_noise():
    X, y = _data(60)
    m = noise.start_model([17, 64, 32, 3])
    true = float((engine.logits_all(m, X)[0].argmax(1) == y).float().mean())
    clean = noise.contribution(m, X, y, 1.0, 0.0, 4, 60)
    assert noise.apply_total(m, clean, 0.0, 1.0)[1] == pytest.approx(true, abs=1e-6)
    z = 5.0                                       # four hospitals' noise shares on top of the clean total
    got = [noise.apply_total(m, clean + z / 60 * noise.secure_normal(clean.size), 0.0, 1.0)[1] for _ in range(400)]
    sd = noise.score_error(1.0, z, 60, 1)
    assert abs(np.mean(got) - true) < 4 * sd / 20 and np.std(got) == pytest.approx(sd, rel=0.15)


def test_encryption_needs_less_noise_for_the_same_guarantee():
    shared, alone = (dp.noise_multiplier(3, 50, 4, view=v) for v in ("participant", "server_no_he"))
    assert alone / shared == pytest.approx(np.sqrt(3))


# --- rarity test -----------------------------------------------------------

def test_rarity_draws_have_the_right_make_up():
    rng = np.random.default_rng(0)
    site = np.repeat([0, 1, 2], [300, 200, 46])
    rare = np.r_[np.arange(300) < 140, np.arange(200) < 90, np.arange(46) < 45]   # site 2 has 1 other patient
    plan = rarity.hospitals_and_sizes(rare, site, 3)
    assert [k for k, _ in plan] == [0, 1]
    for level in rarity.LEVELS:
        idx = rarity.draw_cohort(rare, site, plan, level, rng)
        assert len(idx) == len(set(idx)) == sum(n for _, n in plan)
        assert rare[idx].mean() == pytest.approx(level, abs=0.01)

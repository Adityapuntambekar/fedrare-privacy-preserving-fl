"""
What could an honest-but-curious server learn from the hospitals' updates?

FedRare's server receives only CKKS ciphertexts and holds no secret key, so it
cannot compute anything from an update's contents: every attack below is
reduced to guessing (by the IND-CPA security of CKKS under the RLWE
assumption; the server must also never see decrypted results, which FedRare's
protocol guarantees). Plaintext FedAvg gives the server every hospital's
updated model. This script measures what that exposes, on the same data,
model and protocol as experiments/evaluate.py, over 20 repeated splits.

Attack 1  Membership inference (loss-threshold attack, Yeom et al. 2018).
          Given a candidate patient record with its outcome, decide whether
          that patient was in hospital h's training set, using h's updated
          model: score = log-probability of the true outcome. Members are h's
          training patients; non-members are h's own patients that were never
          trained on (its validation and test patients), so both come from
          the same population. Reported as AUC (0.5 = chance) per round.
          Also measured on the averaged global model, which in FedRare only
          the hospitals see (a residual risk encryption does not address).

Attack 2  Population inference. Without any auxiliary data, the server
          ranks hospitals by their mortality rate using the change in each
          update's output-layer bias for the "died" class.

Attack 3  Record reconstruction from a gradient (FedSGD reference). If a
          client sent a single-step gradient instead of a multi-epoch update,
          the first layer's gradient reveals inputs exactly: for a linear
          layer with bias, dL/dW[i] = delta_i * x and dL/db[i] = delta_i, so
          x = dL/dW[i] / dL/db[i] for any unit i that only one patient
          activates. Counted per batch size. FedRare sends multi-epoch FedAvg
          updates, which this exact attack does not apply to; it is included
          to show why update contents are sensitive at all.

Run: python experiments/attacks.py --repeats 20
Outputs: results/attacks/*.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evaluate import (P, ROOT, CirrhosisMLP, get_weights, set_weights,  # noqa: E402
                      local_train, split_fit_val, to_loader, val_loss, weighted_average)

OUT_DIR = os.path.join(ROOT, "results", "attacks")
DEATH = 2


def log_prob_true(model, df):
    model.eval()
    with torch.no_grad():
        x = torch.tensor(df[P.FEATURE_COLUMNS].values, dtype=torch.float32)
        y = torch.tensor(df[P.TARGET_COLUMN].values, dtype=torch.long)
        lp = torch.log_softmax(model(x), 1)
        return lp[torch.arange(len(y)), y].numpy()


def mia_auc(model, members, nonmembers):
    s = np.concatenate([log_prob_true(model, members), log_prob_true(model, nonmembers)])
    lab = np.r_[np.ones(len(members)), np.zeros(len(nonmembers))]
    return float(roc_auc_score(lab, s))


def reconstruct(model, xb, yb):
    """Single gradient step on a batch; recover inputs from the first layer.
    Returns how many batch members are recovered exactly by some unit."""
    model.train()
    model.zero_grad()
    torch.nn.functional.cross_entropy(model(xb), yb).backward()
    gW = model.net[0].weight.grad.numpy()  # (64, 17)
    gb = model.net[0].bias.grad.numpy()    # (64,)
    xs = xb.numpy()
    found = set()
    for i in np.where(np.abs(gb) > 1e-10)[0]:
        guess = gW[i] / gb[i]
        d = np.linalg.norm(xs - guess, axis=1) / (np.linalg.norm(xs, axis=1) + 1e-9)
        j = int(d.argmin())
        if d[j] < 1e-4:
            found.add(j)
    return len(found)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local-epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.01)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    raw, _ = P.load_raw_dataset()
    mia_rows, rank_rows, rec_rows, stop_rows = [], [], [], []

    for rep in range(args.repeats):
        seed = 1000 + rep
        fed = P.build_federation(seed, raw)
        for h in fed:
            h["fit"], h["val"] = split_fit_val(h["train"], seed)
            h["non"] = pd.concat([h["val"], h["test"]], ignore_index=True)
        death_rate = np.array([(h["fit"][P.TARGET_COLUMN] == DEATH).mean() for h in fed])
        n = np.array([len(h["fit"]) for h in fed], float)
        frac = (n / n.sum()).tolist()
        n_val = np.array([len(h["val"]) for h in fed], float)
        all_mem = pd.concat([h["fit"] for h in fed], ignore_index=True)
        all_non = pd.concat([h["non"] for h in fed], ignore_index=True)

        torch.manual_seed(rep)
        gw = get_weights(CirrhosisMLP())
        loaders = [to_loader(h["fit"], shuffle=True) for h in fed]
        best = (np.inf, 0)
        for rnd in range(1, args.rounds + 1):
            client_w = []
            for hi, (h, loader) in enumerate(zip(fed, loaders)):
                m = CirrhosisMLP(); set_weights(m, gw)
                local_train(m, loader, epochs=args.local_epochs, lr=args.lr)
                client_w.append(get_weights(m))
                mia_rows.append({"repeat": rep, "round": rnd, "hospital": hi + 1,
                                 "target": "hospital_update_plaintext",
                                 "auc": mia_auc(m, h["fit"], h["non"])})
            # attack 2: output-bias change for "died", relative to other classes
            score = np.array([(w[-1] - gw[-1])[DEATH] - (w[-1] - gw[-1]).mean() for w in client_w])
            rho = spearmanr(score, death_rate).correlation
            rank_rows.append({"repeat": rep, "round": rnd, "spearman": rho,
                              "top_hospital_correct": int(score.argmax() == death_rate.argmax())})
            gw = weighted_average(client_w, frac)
            g = CirrhosisMLP(); set_weights(g, gw)
            mia_rows.append({"repeat": rep, "round": rnd, "hospital": 0,
                             "target": "global_model", "auc": mia_auc(g, all_mem, all_non)})
            v = float(np.average([val_loss(g, h["val"]) for h in fed], weights=n_val))
            if v < best[0]:
                best = (v, rnd)
        stop_rows.append({"repeat": rep, "early_stopped_round": best[1]})

        # attack 3: single-step gradients from the initial model
        torch.manual_seed(rep)
        m0 = CirrhosisMLP()
        pool = all_mem.sample(frac=1.0, random_state=rep)
        x = torch.tensor(pool[P.FEATURE_COLUMNS].values, dtype=torch.float32)
        y = torch.tensor(pool[P.TARGET_COLUMN].values, dtype=torch.long)
        for bs in [1, 2, 4, 8, 16]:
            for b in range(10):
                sl = slice(b * bs, (b + 1) * bs)
                rec_rows.append({"repeat": rep, "batch_size": bs,
                                 "recovered": reconstruct(m0, x[sl], y[sl])})
        mid = pd.DataFrame(mia_rows)
        r = mid[(mid.repeat == rep) & (mid.target == "hospital_update_plaintext") & (mid["round"] == best[1])]
        print(f"[attacks] repeat {rep + 1}/{args.repeats}: early-stop round {best[1]}, "
              f"membership AUC there {r.auc.mean():.3f}, at round {args.rounds} "
              f"{mid[(mid.repeat == rep) & (mid.target == 'hospital_update_plaintext') & (mid['round'] == args.rounds)].auc.mean():.3f}")

    pd.DataFrame(mia_rows).to_csv(os.path.join(OUT_DIR, "membership_inference.csv"), index=False)
    pd.DataFrame(rank_rows).to_csv(os.path.join(OUT_DIR, "mortality_ranking.csv"), index=False)
    pd.DataFrame(rec_rows).to_csv(os.path.join(OUT_DIR, "gradient_reconstruction.csv"), index=False)
    pd.DataFrame(stop_rows).to_csv(os.path.join(OUT_DIR, "early_stopping.csv"), index=False)

    mia = pd.DataFrame(mia_rows); rk = pd.DataFrame(rank_rows); rec = pd.DataFrame(rec_rows)
    stop = pd.DataFrame(stop_rows)
    summ = []
    for tgt in ["hospital_update_plaintext", "global_model"]:
        d = mia[mia.target == tgt]
        at_stop = d.merge(stop, on="repeat")
        at_stop = at_stop[at_stop["round"] == at_stop.early_stopped_round]
        per_rep_stop = at_stop.groupby("repeat").auc.mean()
        per_rep_last = d[d["round"] == args.rounds].groupby("repeat").auc.mean()
        summ += [{"attack": "membership_inference", "target": tgt, "when": "early_stopped_round",
                  "mean": per_rep_stop.mean(), "sd": per_rep_stop.std(), "max_single": at_stop.auc.max()},
                 {"attack": "membership_inference", "target": tgt, "when": f"round_{args.rounds}",
                  "mean": per_rep_last.mean(), "sd": per_rep_last.std(), "max_single": d[d["round"] == args.rounds].auc.max()}]
    for rnd in [1, int(stop.early_stopped_round.median())]:
        d = rk[rk["round"] == rnd]
        summ.append({"attack": "mortality_ranking", "target": "hospital_update_plaintext",
                     "when": f"round_{rnd}", "mean": d.spearman.mean(), "sd": d.spearman.std(),
                     "max_single": d.top_hospital_correct.mean()})
    for bs, d in rec.groupby("batch_size"):
        summ.append({"attack": "gradient_reconstruction", "target": f"batch_{bs}",
                     "when": "single_step_from_init", "mean": d.recovered.mean() / bs,
                     "sd": (d.recovered / bs).std(), "max_single": d.recovered.max()})
    summ.append({"attack": "all", "target": "fedrare_server_ciphertext_only", "when": "any",
                 "mean": np.nan, "sd": np.nan, "max_single": np.nan})
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

# FedRare: Privacy-Preserving Federated Learning for Rare Diseases

FedRare is a working, end-to-end demo of federated learning across multiple
simulated hospitals, where the FL server aggregates model updates **without
ever seeing a single plaintext weight** -- every hospital encrypts its update
with TenSEAL's CKKS homomorphic encryption scheme before sending it, and the
server sums/averages the ciphertexts directly.

The clinical use case is **prognosis in Primary Biliary Cirrhosis (PBC)**, a
rare autoimmune liver disease: predicting each patient's outcome (alive,
liver transplant, or death by the end of follow-up), using the
[UCI Cirrhosis Patient Survival Prediction dataset](https://archive.ics.uci.edu/dataset/878/cirrhosis+patient+survival+prediction+dataset)
(dataset id 878). Rare diseases are exactly the scenario federated learning
is built for: no single hospital sees enough patients to train a good model
alone, but hospitals can't pool raw patient data either (privacy regulation,
competitive/legal concerns, trust). Federated learning + homomorphic
encryption lets them train one shared, better model together while each
hospital's patient records never leave its own server, even in encrypted
form during aggregation.

## Headline results

Evaluated over 20 repeated train/test splits on held-out patients from all
four hospitals (`experiments/evaluate.py`):

| Method | AUROC, predicting death | 3-class macro-F1 | Accuracy |
|---|---|---|---|
| Each hospital alone | 0.818 ± 0.033 | 0.481 ± 0.030 | 0.712 ± 0.034 |
| Centralized (all data pooled, privacy-violating) | 0.847 ± 0.031 | 0.506 ± 0.028 | 0.745 ± 0.038 |
| Federated, plaintext | 0.848 ± 0.034 | 0.510 ± 0.025 | 0.751 ± 0.036 |
| **FedRare (federated, CKKS-encrypted)** | **0.848 ± 0.034** | **0.510 ± 0.025** | **0.751 ± 0.036** |
| Mayo PBC risk score (clinical standard) | 0.852 ± 0.031 | -- | -- |

- **Federation helps:** FedRare beats training alone in all 20 splits
  (+0.029 AUROC, p < 0.001 after correcting for splits that share patients).
  The gains at single hospitals (+0.032, +0.025, -0.006, +0.053) are not
  significant on their own once corrected (`python -m audit.retest`).
- **Privacy is free in accuracy:** FedRare equals centralized training
  (+0.001, p = 0.55) without any hospital sharing data, and equals plaintext
  FedAvg -- encryption changed predicted probabilities by at most 6e-7 and
  every predicted class was identical. (p-values in this list other than the
  first are uncorrected; the corrected ones do not change the conclusion.)
- **Clinically sensible:** FedRare is level with the Mayo risk score
  (-0.005, p = 0.87) -- a score that was itself derived on this cohort -- and
  4 of its 5 most influential features (SHAP) are Mayo risk factors.
- **Affordable encryption:** packing the whole model into one CKKS ciphertext
  cuts the upload from 1,942 KB to 324 KB per hospital per round (6x) and
  encryption time from 31 ms to 6 ms.

![Main results](results/figures/fedrare_main_figure.png)

*(a) Pooled held-out AUROC for predicting death, one dot per split (n = 20),
line = median. (b) Mean AUROC at each hospital's own test patients, alone vs
FedRare (H1 = early-stage clinic ... H4 = transplant centre). (c) Encrypted
upload per hospital per round; log scale.*

## What encryption protects against

`experiments/attacks.py` measures what an honest-but-curious server could
learn if hospitals sent **unencrypted** updates, on the same data, model and
protocol, over 20 splits. FedRare's server sees only CKKS ciphertexts and holds
no secret key, so for it every one of these attacks is reduced to guessing.

| Attack on unencrypted updates | Result |
|---|---|
| Was this patient in hospital *h*'s training set? (loss-threshold membership inference on *h*'s update) | AUC 0.556 ± 0.027 at the typical stopping round, rising to 0.653 ± 0.026 after 30 rounds; worst single hospital-round 0.80 (0.5 = chance) |
| Same attack on the averaged model (which in FedRare only hospitals see) | AUC 0.514 at the stopping round, 0.610 after 30 rounds |
| Exact reconstruction of patient lab values from one gradient step (FedSGD reference) | 100% of patients for 1–2 patients per step, 99% for 4, 60% for 8, 9% for 16 |
| Ranking hospitals by mortality from the output-layer bias, no auxiliary data | Failed: rank correlation −0.11 (round 1), −0.69 (round 2), i.e. inverted |

Takeaways: individual updates leak more than the average, which is exactly
what encryption hides from the server; early stopping also limits leakage;
the averaged model still carries a small residual risk among participating
hospitals. [The three locks](locks/README.md) address it with a split key and
noise that is added inside the encryption; the audit that measures the effect is
planned in [docs/aime/PLAN.md](docs/aime/PLAN.md). The
gradient attack does not apply directly to FedRare's multi-epoch updates; it
shows why update contents are sensitive at all.

![Privacy attacks](results/figures/fedrare_privacy_attacks.png)

## How common evaluation mistakes inflate results

`experiments/pitfalls.py` adds one mistake at a time to the correct protocol
(20 splits, paired comparison):

| Protocol | Accuracy | AUROC, death |
|---|---|---|
| Correct (federated train-only preprocessing, validation-chosen round, held-out test) | 0.749 | 0.848 |
| + scaling and imputation fitted on all patients | 0.747 | 0.853 (+0.005, p = 0.004) |
| + round picked on the test set | 0.752 | 0.856 (+0.008, p < 0.001) |
| + scored on training patients | 0.807 (+0.058) | 0.920 (+0.072) |
| **First FedRare version, as reported** | **0.906 (+0.157)** | **0.978 (+0.130)** |
| First FedRare version, measured on held-out patients | 0.724 | 0.828 |

The first version's reported ~0.9 accuracy is reproduced exactly; the same
model scores 0.72 on patients it never saw. Inflated in 20 of 20 splits.

![Evaluation pitfalls](results/figures/fedrare_pitfalls.png)

```bash
python experiments/attacks.py --repeats 20    # ~2 min
python experiments/pitfalls.py --repeats 20   # ~3 min
python experiments/report_privacy.py          # both figures
```

## The FedRare app

A single-page web app for a live demo, designed as a stained liver biopsy
under a microscope. The page sits on a field of liver tissue drawn in code
(lobules, hepatocyte cords, central veins, portal triads) that pulls into
focus on load. The sections are objective magnifications, each zooming
further in. The colours follow H&E staining: eosin pink for tissue and
patient data that stays put, hematoxylin violet for encrypted traffic.

- **4× Network**: the federation drawn as an annotated atlas figure: one
  hepatic lobule with the four hospitals at its corners and the aggregator at
  the central vein. Start (or stop) real CKKS-encrypted training from here,
  choosing rounds, local epochs and whether to encrypt. Rounds stream to the
  browser as they finish (Server-Sent Events). Each one is animated as sealed
  envelopes travelling to the vein and an encrypted average travelling back;
  with encryption off they become open, readable sheets.
- **10× Rounds**: a honeycomb of rounds, shaded by the validation loss the
  hospitals share, above the validation and held-out AUROC curves. Selecting
  a round shows the bytes sent, the measured CKKS error and the server's
  blind aggregation time. It also shows the same update seen two ways: the
  ciphertext decoded as numbers, the server's best guess, next to the
  weights only the hospital can read. Finished runs on this device are
  listed for comparison.
- **20× Hospitals**: each site is a specimen in which every patient is one
  cell, coloured by outcome, with its disease-stage mix and how much it
  gained by joining.
- **40× Patient**: a prognosis report laid out like a lab printout. Results
  are flagged against reference ranges, with the federated model's outcome
  probabilities, the Mayo risk score against the 416-patient cohort, and
  each value's effect on the risk of death. It runs in the browser, and the
  summary can be copied. Research prototype, not for clinical use.
- **Label (Evidence)**: the 20-split results as a slide label and forest
  plot, the comparisons, SHAP drivers, what an unencrypted server could learn,
  how evaluation mistakes inflate results, and the limitations.

Keyboard: `1`–`5` jump between magnifications; `←`/`→` step through rounds.

Run it locally (real CKKS encryption, live training):

```bash
# after the Setup section below (requirements.txt includes fastapi + uvicorn)
python server/generate_keys.py          # once
uvicorn app.server:app --port 8000      # open http://localhost:8000
```

The server trains one encrypted federation at start-up (a few seconds), then
each run from the app takes a few seconds: 12 rounds × 4 hospitals, with
real encryption. Training is deterministic: the same settings always choose
the same model.

`python app/build_demo.py` writes `app/dist/fedrare_demo.html`, a single-file
copy that replays a real recorded encrypted run and runs the trained model in
the browser (no server needed). Its predictions match the Python server to
within 1e-7.

### Try it online

- **Demo, no install:**
  https://adityapuntambekar.github.io/fedrare-privacy-preserving-fl/
  It replays the recorded encrypted run, and the patient report and evidence
  are fully interactive. The site is published from `app/dist/fedrare_demo.html`
  by `.github/workflows/pages.yml` whenever that file changes on `master`.
- **Live app, with real training:** run it locally as above.

## Architecture

```
      Hospital 1              Hospital 2              Hospital 3              Hospital 4
   (early-stage PBC        (mixed severity)        (mixed severity)        (late-stage /
    patients, local            local data              local data           transplant
    private data)                                                          candidates)
        |                        |                        |                        |
        | 1. train locally       | 1. train locally       | 1. train locally       | 1. train locally
        | 2. ENCRYPT (CKKS)      | 2. ENCRYPT (CKKS)      | 2. ENCRYPT (CKKS)      | 2. ENCRYPT (CKKS)
        v                        v                        v                        v
   +--------------------------------------------------------------------------------------+
   |                    FL SERVER (HomomorphicFedAvg strategy)                            |
   |   - receives CIPHERTEXT weights only (public CKKS context, no secret key)            |
   |   - computes  sum_i( enc_weights_i * (n_i / n_total) )   <- homomorphic, no decrypt   |
   |   - returns aggregated ciphertext global model to every hospital                     |
   +--------------------------------------------------------------------------------------+
        |                        |                        |                        |
        | 3. DECRYPT (CKKS,      | 3. DECRYPT              | 3. DECRYPT              | 3. DECRYPT
        |    local secret key)   |                         |                         |
        v                        v                        v                        v
   updated local model      updated local model      updated local model      updated local model
   (next round starts)      (next round starts)      (next round starts)      (next round starts)
```

Each `net-hospital-N` Docker network only connects that one hospital to the
server -- hospitals cannot reach each other directly (see `docker/`).

## Zero-trust threat model

**What the server CAN see:** ciphertext byte blobs (CKKS-encrypted vectors),
`num_examples` per hospital (used as an aggregation weight), and plaintext
scalar metrics each hospital chooses to report (accuracy, loss, per-class F1
-- these are aggregate statistics, not patient data, and could be omitted or
also encrypted in a stricter deployment).

**What the server CANNOT see, ever:** any individual patient record, any
individual hospital's raw model weights, or the aggregated global model's
weights (it only ever holds the *public* CKKS context, which has no secret
key -- see `server/generate_keys.py`).

**What each hospital CAN see:** its own patients (never shared), its own
locally-trained weights, and the final decrypted *aggregated* global model
(by design -- that's the whole point of federation, everyone gets to use the
better collectively-trained model).

**What a compromised/curious server operator could still learn:** which
hospitals participated and roughly how much data each has (`num_examples`),
and the reported accuracy/loss/F1 metrics. It could also, in principle, try
to infer things from ciphertext *sizes* (all our ciphertexts are fixed-size
per layer regardless of the underlying values, so this leaks nothing about
weight values) or from long-run statistical/gradient-leakage attacks common
to all FL systems (out of scope for this demo -- see Known limitations).

## Project layout

```
fedrare/
├── data/
│   ├── raw/                  # raw UCI CSV + DATA_SOURCE.md (or synthetic fallback)
│   ├── partitions/           # non-IID hospital_1..4/{train,test}.csv
│   ├── preprocess.py         # clean, encode, scale, non-IID partition
│   ├── partition_stats.py    # prints per-hospital class balance / non-IID-ness
│   └── synthetic_fallback.py # only used if the real UCI fetch fails
├── hospital_node/
│   ├── model.py               # CirrhosisMLP (17->64->32->3) + get/set_weights
│   ├── task.py                 # data loading + local train/test loop
│   └── client_app.py            # Flower NumPyClient/ClientApp (encrypts client-side)
├── server/
│   ├── crypto_utils.py        # TenSEAL CKKS context, encrypt/decrypt helpers
│   ├── generate_keys.py       # one-time CKKS keypair generation
│   ├── strategy.py             # HomomorphicFedAvg custom Flower Strategy
│   ├── server_app.py            # standalone server process + CSV training log
│   └── flower_app.py           # ServerApp entrypoint for `flwr run .`
├── docker/
│   ├── server.Dockerfile / client.Dockerfile
│   ├── docker-compose.yml     # 1 server + 4 isolated-network hospitals
│   ├── benchmark_network.py/.sh
│   └── DOCKER_STATUS.md       # what was/wasn't verified in this sandbox
├── results/
│   ├── run_benchmark.py       # FHE vs plain FedAvg comparison + charts
│   ├── benchmark_results.csv / training_log_*.csv / bandwidth_report.csv
│   └── charts/*.png
├── app/
│   ├── engine.py              # runs the encrypted federation round by round, predictions
│   ├── server.py              # FastAPI: /api/bundle, /api/predict, /api/status,
│   │                          #   /api/federation/run, /{id}, /{id}/events (SSE), /{id}/cancel
│   ├── static/index.html      # the web app (live mode)
│   ├── build_demo.py          # bakes a recorded run into a standalone page
│   └── dist/fedrare_demo.html # standalone demo
├── locks/                 # split key, noise inside the encryption, hidden score
├── audit/                 # who is exposed, and what protection costs (AIME 2027)
├── tests/                 # python -m pytest tests -q
├── experiments/
│   ├── evaluate.py            # baselines x 20 splits, early stopping, Mayo score
│   ├── report.py              # paired statistics + main figure
│   ├── explain.py             # SHAP feature importance
│   ├── attacks.py             # what an unencrypted server could learn
│   ├── pitfalls.py            # how evaluation mistakes inflate results
│   └── report_privacy.py      # figures for the two above
├── run_simulation.py          # ** recommended ** one-command quickstart
├── requirements.txt / pyproject.toml
└── PROGRESS.md
```

## Setup

```bash
cd fedrare
python3.12 -m venv .venv          # Python 3.12 recommended (see note below)
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

> **Python version note:** this project was built and verified with
> **Python 3.12**. Very new interpreter versions (3.13/3.14) may not yet have
> prebuilt wheels for `tenseal` / `ray` on all platforms -- if `pip install`
> fails on those, switch to 3.12 or 3.11.

> **Windows note:** some files under `results/` have long paths. Clone with
> `git clone -c core.longpaths=true ...` (or run
> `git config core.longpaths true` and `git checkout -- .` in an existing
> clone), and keep the virtual environment in a short path if `venv` fails
> while installing pip.

## How to run

### (a) Data pipeline (run once)

```bash
python server/generate_keys.py    # generates keys/ckks_context_{secret,public}.bin
python data/preprocess.py         # fetches UCI data, partitions it, encrypted federated scaling
python data/partition_stats.py    # prints non-IID class balance per hospital
```

Preprocessing never pools patient data and never looks at test patients:
each hospital imputes missing values from its own training patients,
log-transforms skewed lab values, and the global mean/std used for scaling is
computed from CKKS-encrypted per-hospital sums (the server only adds
ciphertexts).

> **Keys are not in the repo.** `keys/` is git-ignored on purpose: the secret
> CKKS context can decrypt every hospital's update, so it must never be
> committed or shared publicly. Every clone generates its own fresh keys with
> the command above before running anything else.

### (b) Flower simulation quickstart (recommended, verified)

```bash
python run_simulation.py --rounds 12 --local-epochs 3           # with CKKS FHE (default)
python run_simulation.py --rounds 12 --local-epochs 3 --no-fhe  # plain FedAvg, for comparison
```

This runs all 4 hospitals + the server in one process via Flower's
`start_simulation` (Ray-backed virtual clients) and writes
`results/training_log_fhe.csv` / `training_log_plain.csv`.

A Flower-project-native `flwr run .` entrypoint is also provided
(`pyproject.toml` + `server/flower_app.py`), for Flower deployments with a
full SuperLink set up. In *this* build sandbox, `flwr run .` triggers
Flower's newer isolated-runtime installer (`uv sync` inside a fresh venv),
which was too slow/network-heavy to complete here -- `run_simulation.py`
above is the path that was actually run and verified end-to-end. See
`PROGRESS.md` for details.

### (c) Docker Compose: full multi-hospital deployment

```bash
cd docker
docker compose build
docker compose up
```

Each hospital runs in its own container, on its own isolated bridge network,
talking only to `fl-server`. See `docker/DOCKER_STATUS.md` for exactly what
was validated in this build sandbox (syntax/config validation: yes; full
build+run: not possible here because this sandbox's kernel has no
iptables/nftables support, so containers can't reach the network -- fully
documented there, with the exact commands to run it yourself).

### (d) Benchmark: FHE vs plaintext FedAvg

```bash
python results/run_benchmark.py --rounds 12 --local-epochs 3
python docker/benchmark_network.py   # reshapes results into a per-hospital bandwidth report
```

### (e) Full evaluation (the numbers in "Headline results")

```bash
python experiments/evaluate.py --repeats 20   # ~3 min on a laptop CPU
python experiments/report.py                  # statistics + main figure
python experiments/explain.py                 # SHAP feature importance
```

For each of 20 train/test splits this trains every method from the same
initial weights under the same maximum budget (36 passes over local data).
Each hospital holds back 20% of its training patients for validation, and
every method keeps the epoch/round with the lowest validation loss (for
federated methods each hospital computes it locally and shares only the
scalar). Test patients are never used for any choice. The federated loop in
`experiments/evaluate.py` runs in-process for speed but uses the same model,
training function, preprocessing and crypto code as the Flower deployment.

Outputs (`results/evaluation/`): `per_repeat_metrics.csv`, `summary.csv`,
`comparisons.csv` (paired Wilcoxon tests), `encryption_fidelity.csv`,
`encryption_overhead.csv`, `early_stopping.csv`, `shap_importance.csv`.
Ablation without the log transform: `results/evaluation_ablations/raw_scale_labs/`
(FedRare 0.836 vs alone 0.815 vs Mayo 0.852 -- same ordering).

![SHAP feature importance](results/figures/fedrare_shap_importance.png)

## Flower benchmark: encrypted vs plaintext FedAvg

12 rounds, 4 hospitals, 3 local epochs/round (`results/run_benchmark.py`,
real Flower simulation):

| Metric | HomomorphicFedAvg (CKKS) | Plain FedAvg | Overhead |
|---|---|---|---|
| Held-out test accuracy, round 12 (one split) | 0.729 | 0.718 | -- |
| Avg server aggregation time / round | 6.8 ms | 0.9 ms | 7.7x |
| Avg steady-state wall time / round | 0.22 s | 0.09 s | 2.4x |
| Payload / round, all 4 hospitals | 1,295 KB | 52 KB | 24.9x |

Before the ciphertext-packing change the payload overhead was 149x and the
aggregation overhead 35x.

> **Correction to earlier versions of this README:** they reported ~0.89-0.92
> "accuracy". That number was the hospitals' accuracy on their own *training*
> patients. The training logs now record both `train_accuracy` and
> `test_accuracy` (the aggregated global model on held-out patients), and
> only held-out numbers are reported as results.

### Non-IID partition (why federation matters here)

`python data/partition_stats.py` shows each hospital sees a different
disease-severity sub-population (partitioned by Stage, with a small
cross-hospital spillover to keep every partition non-degenerate):

| Hospital | N patients | % Status=C (alive) | % Status=D (death) | Mean scaled Stage |
|---|---|---|---|---|
| hospital_1 | 107 | 70.1% | 27.1% | -1.09 (earliest-stage patients) |
| hospital_2 | 104 | 55.8% | 39.4% | -0.14 |
| hospital_3 | 103 | 50.5% | 43.7% | +0.34 |
| hospital_4 | 104 | 45.2% | 44.2% | +0.92 (latest-stage / highest-risk patients) |

Hospital 1 looks like a community clinic that mostly sees early-stage
patients; hospital 4 looks like a tertiary/transplant center. No single
hospital's local data represents the full disease spectrum -- exactly the
situation where federated learning (pooling *knowledge*, not *data*) helps
each hospital's model generalize better than it could alone.

## Known limitations

- **Key management is simplified for this demo.** All hospitals share one
  identical CKKS secret key, generated once by `server/generate_keys.py` and
  distributed out-of-band. This is realistic for a research prototype but
  NOT how production should work: a single compromised hospital would expose
  the whole federation's decryption key. A production system should instead
  use either (a) a separate mutually-trusted key-management service that
  never runs model code, or (b) a threshold/multi-key HE scheme requiring
  cooperation from multiple hospitals to decrypt.
- **No CKKS bootstrapping.** Our coefficient modulus chain
  (`[60,40,40,60]`, 2 usable multiplicative levels) is sized for exactly what
  this project needs (plaintext-scalar multiply + ciphertext add, once per
  round) -- it does not support unlimited-depth computation. A system doing
  many more homomorphic operations per round would need CKKS bootstrapping
  (refreshing ciphertext noise budget), which TenSEAL supports but this
  project does not use.
- **Metrics (accuracy/loss/F1/num_examples) are sent in plaintext** from
  hospitals to the server for logging/weighting purposes. Only the model
  *weights* are homomorphically protected. A stricter deployment could
  encrypt or omit these too (at the cost of losing per-hospital visibility
  into training progress).
- **No secure aggregation against a malicious server** beyond confidentiality
  of weights: this design assumes an "honest-but-curious" server that
  follows the protocol but tries to learn from what it sees. It does not
  defend against a server that sends different global models to different
  hospitals, membership-inference/gradient-leakage attacks, or Byzantine
  clients sending corrupted updates -- all active research areas beyond this
  project's scope.
- **Real dataset was available in this build** (see `data/raw/DATA_SOURCE.md`)
  -- the synthetic fallback path (`data/synthetic_fallback.py`) exists and is
  automatically exercised by `data/preprocess.py` if the UCI fetch ever
  fails (e.g. offline environment), but it was **not** needed for the
  results reported here.
- **Docker was validated for config/build correctness but not run to
  completion** in this build sandbox, because the sandbox kernel lacks
  iptables/nftables support Docker needs for container networking. Full
  details and exact reproduction commands are in `docker/DOCKER_STATUS.md`.
- **The four hospitals are simulated** by splitting one cohort (the Mayo
  Clinic PBC trial and follow-up registry) by disease stage. Real multi-site
  data would add differences in lab equipment, coding and populations that
  this split does not capture.
- **The Mayo risk score was developed on this same cohort** (Dickson et al.,
  1989), so its performance here is optimistic; it is a strong reference, not
  a fair external competitor.
- **Status is a 3-class outcome at end of follow-up**, not a time-to-event
  model; follow-up length varies by patient. The transplant class (CL, 6% of
  patients) is rarely predicted, which keeps macro-F1 low for every method.
  Death prediction (AUROC) is the primary endpoint for that reason.
- Model and dataset are intentionally tiny (418 patients, ~3,300-parameter
  MLP) so the whole pipeline runs in minutes on a laptop CPU -- this is a
  learning/portfolio project, not a production clinical system.

## Citations

- Flower federated learning framework: https://flower.ai/docs/framework/
- Flower `Strategy` / `FedAvg` reference: https://flower.ai/docs/framework/ref-api/flwr.server.strategy.FedAvg.html
- Flower community "FedHomo" example (referenced for overall pattern, not copied): https://flower.ai/apps/alecatalfamo/fedhomo
- TenSEAL (CKKS homomorphic encryption library): https://github.com/OpenMined/TenSEAL
- CKKS scheme paper (Cheon, Kim, Kim, Song, 2017): https://eprint.iacr.org/2016/421.pdf
- Membership inference: Yeom S, Giacomelli I, Fredrikson M, Jha S. Privacy risk in machine learning: analyzing the connection to overfitting. IEEE CSF 2018. doi:10.1109/CSF.2018.00027
- CKKS decryption-result attacks: Li B, Micciancio D. On the security of homomorphic encryption on approximate numbers. EUROCRYPT 2021. doi:10.1007/978-3-030-77870-5_23 (why FedRare's server must never see decrypted results)
- Mayo PBC risk score: Dickson ER, Grambsch PM, Fleming TR, Fisher LD, Langworthy A. Prognosis in primary biliary cirrhosis: model for decision making. Hepatology. 1989;10(1):1-7.
- SHAP: Lundberg SM, Lee SI. A unified approach to interpreting model predictions. NeurIPS 2017.
- UCI Cirrhosis Patient Survival Prediction dataset (id 878): https://archive.ics.uci.edu/dataset/878/cirrhosis+patient+survival+prediction+dataset
- Kaggle mirrors: "cirrhosis-prediction-dataset" (fedesoriano) and "Cirrhosis Patient" (timothyadeyemi)

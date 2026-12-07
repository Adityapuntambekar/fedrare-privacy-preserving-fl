# FedRare: Privacy-Preserving Federated Learning for Rare Diseases

FedRare is a working, end-to-end demo of federated learning across multiple
simulated hospitals, where the FL server aggregates model updates **without
ever seeing a single plaintext weight** -- every hospital encrypts its update
with TenSEAL's CKKS homomorphic encryption scheme before sending it, and the
server sums/averages the ciphertexts directly.

The clinical use case is diagnosis of **Primary Biliary Cirrhosis (PBC)**, a
rare autoimmune liver disease, using the
[UCI Cirrhosis Patient Survival Prediction dataset](https://archive.ics.uci.edu/dataset/878/cirrhosis+patient+survival+prediction+dataset)
(dataset id 878). Rare diseases are exactly the scenario federated learning
is built for: no single hospital sees enough patients to train a good model
alone, but hospitals can't pool raw patient data either (privacy regulation,
competitive/legal concerns, trust). Federated learning + homomorphic
encryption lets them train one shared, better model together while each
hospital's patient records never leave its own server, even in encrypted
form during aggregation.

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

## How to run

### (a) Data pipeline (run once)

```bash
python data/preprocess.py         # fetches UCI data (or synthetic fallback), partitions it
python data/partition_stats.py    # prints non-IID class balance per hospital
python server/generate_keys.py    # generates keys/ckks_context_{secret,public}.bin
```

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

## Results (actually produced by the runs above, in this sandbox)

12 rounds, 4 hospitals, 3 local epochs/round, non-IID split by disease stage.

| Metric | HomomorphicFedAvg (CKKS) | Plain FedAvg | Overhead |
|---|---|---|---|
| Final accuracy (round 12) | 0.892 | 0.916 | ~equal (run-to-run noise, not systematic) |
| Avg server aggregation time / round | 35.6 ms | 1.0 ms | **~35x** |
| Avg steady-state wall time / round (rounds 2+) | 0.94 s | 0.08 s | **~11x** (+1006%) |
| Avg payload size / round / hospital | 7,767 KB | 52 KB | **~149x** |

*(source: `results/benchmark_results.csv`, produced by `results/run_benchmark.py`;
charts in `results/charts/`)*

![Accuracy over rounds](results/charts/accuracy_over_rounds.png)
![Per-round wall time](results/charts/per_round_time.png)
![Payload size](results/charts/payload_size.png)

**Takeaway:** CKKS homomorphic encryption does not meaningfully hurt model
quality (both modes converge to ~89-92% accuracy on this small dataset, well
within normal run-to-run training variance), at the cost of a real but
manageable computational and bandwidth overhead. For a 3,331-parameter MLP
this overhead is a small absolute cost (about 1 extra second per round);
it would need to be re-measured for larger models, since the KB-per-parameter
and ms-per-layer overheads scale differently than plaintext.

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
- Model and dataset are intentionally tiny (418 patients, ~3,300-parameter
  MLP) so the whole pipeline runs in minutes on a laptop CPU -- this is a
  learning/portfolio project, not a production clinical system.

## Citations

- Flower federated learning framework: https://flower.ai/docs/framework/
- Flower `Strategy` / `FedAvg` reference: https://flower.ai/docs/framework/ref-api/flwr.server.strategy.FedAvg.html
- Flower community "FedHomo" example (referenced for overall pattern, not copied): https://flower.ai/apps/alecatalfamo/fedhomo
- TenSEAL (CKKS homomorphic encryption library): https://github.com/OpenMined/TenSEAL
- CKKS scheme paper (Cheon, Kim, Kim, Song, 2017): https://eprint.iacr.org/2016/421.pdf
- UCI Cirrhosis Patient Survival Prediction dataset (id 878): https://archive.ics.uci.edu/dataset/878/cirrhosis+patient+survival+prediction+dataset
- Kaggle mirrors: "cirrhosis-prediction-dataset" (fedesoriano) and "Cirrhosis Patient" (timothyadeyemi)

# FedRare build progress log

This file was updated after each major milestone during the build so work
could be resumed if interrupted. Final status: **all core components built
and verified end-to-end**; see summary at the bottom.

## 1. Environment setup -- DONE
- Sandbox has no GPU, 2 CPUs, ~8GB RAM, no Docker preinstalled.
- Sandbox default Python is 3.14 (too new for reliable tenseal/ray wheels)
  -> used `python3.12` (available at `/usr/local/bin/python3.12`) for the
  project venv at `fedrare/.venv`.
- Installed: torch 2.14.0+cpu, flwr[simulation] 1.36.0, tenseal 0.3.17,
  scikit-learn 1.9.0, pandas 3.0.5, numpy 2.5.2, matplotlib 3.11.1,
  ucimlrepo 0.0.7. All installs succeeded cleanly.

## 2. Data pipeline -- DONE
- `ucimlrepo.fetch_ucirepo(id=878)` **succeeded** (sandbox has internet
  access) -- real UCI Cirrhosis dataset (418 patients) fetched and saved to
  `data/raw/cirrhosis_uci_878.csv`. Synthetic fallback (`synthetic_fallback.py`)
  was written and is wired into `preprocess.py` as an automatic fallback, but
  was **not** needed/used for this build's results.
- `data/preprocess.py`: median/mode imputation, categorical encoding
  (Y/N -> 0/1, Sex, Drug, ordinal Edema), StandardScaler on numeric features,
  3-class target encoding (C=0, CL=1, D=2).
- Non-IID partition into 4 hospitals by disease Stage (85% of each
  stage-quartile's patients stay in their "home" hospital, 15% spill over
  round-robin to other hospitals so every partition is non-degenerate).
  Verified clear non-IID gradient: hospital_1 mean scaled Stage -1.09 (27%
  death rate) -> hospital_4 mean scaled Stage +0.92 (44% death rate).
- Bug fixed: pandas 3.0's new string dtype inference broke `.median()` on
  numeric columns read back from CSV -- fixed by explicit `pd.to_numeric`
  coercion in `clean_and_encode`.
- `data/partition_stats.py` runs and prints/saves the non-IID summary table.

## 3. Model -- DONE
- `hospital_node/model.py`: `CirrhosisMLP` (17 -> 64 -> 32 -> 3, ReLU,
  dropout 0.2), 3,331 total parameters. `get_weights`/`set_weights` verified
  round-trip correctly.

## 4. Flower client/server (plaintext) -- DONE
- Investigated flwr 1.36.0's API surface: confirmed the classic 1.x
  `NumPyClient` / `ClientApp` / `Strategy` / `start_simulation` /
  `start_server` / `start_client` API is still present (via
  `flwr.compat`/`flwr.simulation.legacy_app`), so the project uses that
  well-documented, stable pattern rather than the brand-new Message API.
- `hospital_node/task.py`: per-hospital DataLoader construction, local
  train loop, evaluate loop with accuracy + per-class F1 (important given
  class imbalance: C=232, D=161, CL=25 patients).
- `hospital_node/client_app.py`: `HospitalClient(NumPyClient)`, both a
  Flower `ClientApp` (`client_fn`) for simulation and a standalone
  `argparse` CLI entrypoint for Docker.

## 5. TenSEAL CKKS homomorphic encryption -- DONE
- `server/crypto_utils.py`: CKKS context (poly_modulus_degree=8192,
  coeff_mod_bit_sizes=[60,40,40,60], global_scale=2**40, Galois keys),
  per-layer flatten/encrypt/decrypt, serialize/deserialize, and
  `weighted_sum_encrypted` (homomorphic weighted average of ciphertexts).
- `server/generate_keys.py`: generates and saves both a WITH-secret-key
  context (for hospitals) and a PUBLIC-only context (for the server).
  Verified: secret context 680.8 KB, public context 34.5 MB on disk.
- `server/strategy.py`: `HomomorphicFedAvg(Strategy)`. Design: clients
  encrypt client-side and ship ciphertext bytes via Flower's `metrics` dict
  (bytes are a valid Scalar type); server deserializes with the PUBLIC
  context only, homomorphically aggregates, and ships the aggregated
  ciphertext back to clients via `FitIns`/`EvaluateIns.config` for next
  round. `--no-fhe` fallback runs ordinary plaintext FedAvg for comparison.
- Basic TenSEAL sanity check (encrypt/add/decrypt round-trip) verified
  correct before wiring into the strategy.

## 6. End-to-end Flower simulation -- DONE, VERIFIED
- Smoke-tested 2-round FHE run and 2-round plain run via `start_simulation`
  -- both completed successfully with real accuracy/F1/timing numbers.
- Full `run_simulation.py` quickstart script written and run for 12 rounds
  in both modes: FHE final accuracy 0.913, plain final accuracy 0.892 (this
  particular run; benchmark script run below is the controlled A/B
  comparison). Training logs saved to `results/training_log_{fhe,plain}.csv`.
- Attempted `flwr run .` (the newer Flower "FAB app" runner, configured via
  `pyproject.toml` + `server/flower_app.py`) -- it started a SuperLink
  daemon and a `flwr-simulation` runtime-isolation subprocess that runs
  `uv sync` to rebuild an isolated venv from scratch. This did not complete
  in reasonable time in this sandbox (re-downloading/re-resolving
  torch+tenseal etc. via `uv`) and was killed. `pyproject.toml` and
  `server/flower_app.py` are still provided and should work on a normal
  machine / real Flower deployment; `run_simulation.py`
  (using `flwr.simulation.legacy_app.start_simulation` directly) is what was
  actually verified and is the documented recommended path.

## 7. Benchmark (FHE vs plaintext) -- DONE, VERIFIED
- `results/run_benchmark.py` runs both modes for 12 rounds via
  `start_simulation`, logs everything to `results/benchmark_results.csv`,
  and produces 3 matplotlib charts in `results/charts/`.
- First run's "per-round time" chart was dominated by one-time Ray
  actor-pool startup cost in round 1 (~10s in both modes) -- fixed by
  excluding round 1 from the steady-state chart/summary stats (with a
  footnote reporting the round-1 numbers separately) so the actual
  FHE-vs-plaintext signal is visible.
- Final verified numbers (see README "Results" section for the full table):
  final accuracy ~equal (0.892 FHE vs 0.916 plain, within normal training
  noise), aggregation time ~35x slower for FHE (35.6ms vs 1.0ms), payload
  ~149x larger for FHE (7.77MB vs 52KB per hospital per round), steady-state
  wall time per round ~11x slower for FHE (0.94s vs 0.08s).

## 8. Docker multi-hospital deployment -- FILES DONE, PARTIALLY VALIDATED
- Wrote `docker/server.Dockerfile`, `docker/client.Dockerfile` (both
  `python:3.11-slim`), `docker/docker-compose.yml` (1 `fl-server` + 4
  `hospital-N` services, each hospital on its own isolated bridge network,
  server attached to all 4, per-container `mem_limit`/`cpus` resource
  limits), and `docker/benchmark_network.py`/`.sh` (payload-size-based
  bandwidth report, per the project brief's preference over iperf3).
- Attempted real Docker usage in this sandbox:
  - Installed `docker.io` + `docker-compose-v2` via apt (succeeded).
  - Docker daemon failed to start normally (`iptables: Failed to initialize
    nft: Protocol not supported` -- sandbox kernel lacks netfilter/nftables).
    Started it with `dockerd --iptables=false` as a workaround, which let
    the daemon run and pull images from the registry.
  - `docker compose config` / `--quiet` **passed** (exit 0) -- full
    syntax + semantic validation of `docker-compose.yml`, saved to
    `docker/compose_config_validated_output.yml`.
  - `docker compose build fl-server` progressed through pulling/extracting
    the base image, then stalled/failed at `apt-get update` inside the
    build -- confirmed via a direct test (`docker run ... ping 8.8.8.8` /
    `wget`) that containers have **no outbound network access** in this
    sandbox (a consequence of the same missing nftables support: no NAT for
    the bridge network). This is a sandbox platform limitation, not a bug
    in the Dockerfiles/compose file.
  - Full details, root-cause diagnosis, and exact commands for the user to
    run this themselves on a normal machine are in `docker/DOCKER_STATUS.md`.

## 9. README / final polish -- DONE
- Wrote top-level `README.md`: architecture diagram, zero-trust threat
  model, setup + run instructions (simulation quickstart, Docker Compose,
  benchmark), results table + embedded charts, non-IID partition table,
  known limitations, and citations with URLs.

## Summary: what's verified vs not

| Component | Status |
|---|---|
| Real UCI dataset fetch | Verified (418 patients, real data used throughout) |
| Data cleaning / non-IID partitioning | Verified, non-IID gradient confirmed numerically |
| PyTorch MLP model | Verified (get/set_weights round-trip) |
| Flower FL simulation (plaintext FedAvg) | Verified end-to-end, real accuracy numbers |
| TenSEAL CKKS encrypt/decrypt | Verified (unit-level + full round-trip in FL loop) |
| HomomorphicFedAvg (server never decrypts) | Verified end-to-end, real timing/accuracy numbers |
| Benchmark comparison + charts | Verified, real CSVs + PNGs produced |
| `flwr run .` (new Flower FAB runner) | Provided but not completed here (too slow/heavy in this sandbox); `run_simulation.py` is the verified equivalent |
| Docker Compose syntax/config | Verified (`docker compose config` passes) |
| Docker Compose full build+run | Not completed here (sandbox lacks container networking); exact repro steps documented |

# Docker validation status (this build environment)

This documents exactly what was and was not verified for the Docker
multi-hospital deployment, in the sandbox used to build this project.

## What WAS verified here

1. **Docker Engine + Compose plugin were installed and run** in this sandbox
   (`docker.io` + `docker-compose-v2` via `apt-get`, daemon started manually
   with `dockerd --iptables=false` -- see below for why that flag was needed).
2. **`docker compose config` / `docker compose config --quiet` PASSED**
   against `docker/docker-compose.yml` with exit code 0 -- this fully parses
   and semantically validates the compose file (service definitions, build
   contexts, volumes, per-hospital network assignments, resource limits,
   command args). The exact resolved configuration is saved alongside this
   file as `compose_config_validated_output.yml` for inspection. It confirms:
   - `fl-server` is attached to all four `net-hospital-*` networks.
   - Each `hospital-N` is attached to exactly one `net-hospital-N` network
     (true isolation from the other hospitals, by construction).
   - Volume mounts (data partitions, CKKS key files) and `mem_limit`/`cpus`
     resource limits resolve correctly.
3. **A real `docker compose build` was attempted** for the `fl-server` image.
   It progressed through pulling and extracting the `python:3.11-slim` base
   image successfully, confirming the Dockerfile syntax, layer ordering, and
   Docker registry connectivity all work.

## What could NOT be completed here, and why

The `RUN apt-get install ...` / `pip install ...` build steps (and therefore
a full `docker compose build` / `docker compose up`) could not complete,
because **containers in this sandbox have no outbound network connectivity**.
Root cause, confirmed by direct testing:

```
failed to register "bridge" driver: failed to create NAT chain DOCKER:
iptables failed: iptables --wait -t nat -N DOCKER: iptables: Failed to
initialize nft: Protocol not supported
```

The sandbox's kernel does not expose the netfilter/nftables modules Docker
needs to set up NAT for its bridge networks. Running `dockerd --iptables=false`
lets the daemon start and lets it pull images (which goes over the *host's*
network via the daemon process itself), but containers it launches then have
no NAT'd route out to the internet, so any in-container `apt-get`/`pip`
install hangs/fails. This is a sandbox platform limitation (no privileged
kernel networking access), not a bug in this project's Docker files.

**This exact limitation is also why the true "hospitals cannot reach each
other" isolation property can't be *demonstrated live* here** (it would also
rely on the same bridge networking stack) -- but it IS guaranteed by
construction in `docker-compose.yml`: each hospital service lists only its
own `net-hospital-N` in `networks:`, and Compose/Docker never creates a route
between two networks unless a container is explicitly attached to both (only
`fl-server` is).

## How to actually run this on a normal machine (with Docker Desktop / a
   standard Linux host with working iptables)

```bash
cd fedrare
python server/generate_keys.py          # generates keys/ckks_context_*.bin
python data/preprocess.py                # generates data/partitions/hospital_*/
cd docker
docker compose build                     # builds fl-server + 4 hospital images
docker compose up                        # runs the full 4-hospital federation

# In another terminal, once containers are up:
docker exec hospital-1 ping -c1 hospital-2   # EXPECTED: fails / no route (isolated)
docker exec hospital-1 ping -c1 fl-server    # EXPECTED: succeeds

# After the run finishes, check results/training_log_fhe.csv and run:
python docker/benchmark_network.py
```

Expect the full `docker compose up` run (12 rounds, 4 hospitals) to take a
few minutes on a normal laptop.

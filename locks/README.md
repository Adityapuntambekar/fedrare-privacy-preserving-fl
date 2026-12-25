# The three locks

FedRare's first design had one lock: updates are encrypted, and the server
cannot read them. Three gaps were left. Each lock closes one.

| | Gap in the first design | Lock |
|---|---|---|
| 1 | All hospitals share one key, so one hospital working with the server can open another's update | **Split key** (`split_key.py`): every hospital holds one share, and a total opens only when all take part |
| 2 | Every hospital sees the clean shared model, which gives away patients with a rare outcome | **Noise inside the encryption** (`noise.py`): each hospital adds a share of the noise before encrypting, so nobody ever sees the clean total |
| 3 | Accuracy, loss and F1 travel in plain text | **Hidden score** (`noise.py`): the score travels in the same ciphertext and is covered by the same noise |

`protocol.py` runs all of it in one process with every message as bytes.
`flower_app.py` runs it over the network.

## Measured on invented patients (4 hospitals, 3,331 parameters)

| | First design | Three locks |
|---|---|---|
| Sent per hospital and round | 324 KB | 322 KB (257 KB update + 65 KB opening piece) |
| Rounds | up to 12 | 100 |
| Sent per hospital in total | about 4 MB | about 31 MB |
| Time per round, all four hospitals on one machine | | 0.13 s |
| Rounding error of an opened total | | below 0.000001 |
| Error of the hidden accuracy score | none, but public | ± 4 percentage points |

More rounds are needed because protected training takes one careful step per
round, which keeps the privacy accounting exact.

## Who can see what (ε = 3 for a partner hospital, δ = 0.0001)

| Observer | Sees | ε |
|---|---|---|
| Server | ciphertexts and sealed pieces | nothing readable |
| Outsider with the final model | the model | 2.5 |
| **One partner hospital, also if it shares notes with the server** | every round's noisy total | **3.0** |
| Two hospitals together | the same, minus their own noise | 3.8 |
| Three hospitals together | the fourth hospital's noisy sum | 5.8 |
| One hospital with a server that **cheats** | one hospital's noisy sum, passed off as the total | 5.8 |

The 3.0 needs everyone to follow the protocol. A cheating server can hand out one
hospital's update as if it were the total. The noise that hospital added itself
still protects its patients, but less.

**What ε means here:** the model would look almost the same if one patient's record
were blanked out. If the patient is swapped for a different one instead, the same
noise gives ε = 6.9. Both are common definitions, so always say which one is meant.

## Limits

- All hospitals must be online in every round. A "3 of 4" key is possible, but
  not built.
- Everyone is assumed to follow the protocol. A server that forges messages, or
  a hospital that sends false updates, is not detected.
- **One key, one training.** Opening a total gives away a little about each key
  share. OpenFHE hides this with noise of a fixed size. Its developers call that
  enough for a limited number of openings, "in the hundreds", and not a proof
  ([source](https://openfhe.discourse.group/t/security-guarantees-and-best-practices-for-fixed-noise-multiparty-vs-noise-flooding-multiparty/1784)).
  One training opens 100 totals. The code refuses to use a key twice, or for more
  than 128 openings.
- `split_key.py` runs the key ceremony in one place, for testing. In a real
  deployment each hospital runs its own step on its own machine.
- Threshold CKKS and shared noise are known techniques. What FedRare adds is
  the combination, and the measurement of what it does for rare patients.
- The noise uses ordinary floating-point numbers, which have known weaknesses
  for formal guarantees. A product would need a hardened noise generator.

## Run it

Needs `pip install openfhe`, which exists for 64-bit Linux only (Ubuntu 24.04 or
similar). On Windows use WSL.

```bash
python -m pytest tests/test_locks.py -q
python -m locks.protocol --cohort synthetic --eps 3

python -m locks.split_key --hospitals 4            # new keys for every training; keys/split/ is git-ignored
python -m locks.flower_app server
python -m locks.flower_app hospital --id 1         # and 2, 3, 4, each in its own terminal
```

The Docker setup and the web app still show the first design.

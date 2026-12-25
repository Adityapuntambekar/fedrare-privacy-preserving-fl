# AIME 2027 test plan

Deadlines (Anywhere on Earth): abstract 31 January 2027, paper 7 February 2027.

**Status: code written and rehearsed on invented patients. No final run yet.**
Merging this file locks the plan. The final runs start only after that.

The ranges in `audit/cohorts.py` were set by hand and then checked against
published studies of other patients ([RANGES.md](RANGES.md)). **No clinician has
reviewed them.** Alkaline phosphatase is the least certain: published ranges are
47–2264 and 70–4615, ours is 300–6000. On invented patients, replacing our ranges
with published ones changed the results little.

## The story

**Build** encrypted learning across small hospitals. **Attack** it, and find who
is still exposed. **Fix** it with three locks (`locks/`). **Attack again.**
**Check** at real hospitals.

One sentence: encryption alone leaves the rarest patients exposed to partner
hospitals; protected training (clipping and shared noise) lowers that exposure,
the noise puts a provable limit on it, and the encryption is what keeps that
noise affordable.

## Disclosure: a pilot came first

On 24 December 2026, before this plan was written, a pilot ran on the PBC and
heart patients (`experiments/pilot/`). The effects of T1 to T4 were seen there.
**T1 to T4 therefore confirm the pilot under stricter methods on the same
patients. They are not independent evidence, and the paper will say so. T5 has
never been looked at.**

Decisions that the pilot, or the make-up of the data, changed:

- The noise level for the main tests is ε = 3. At ε = 8 the pilot showed less
  protection.
- An earlier draft compared the smallest real hospital, Switzerland, with
  Cleveland. Switzerland has 45 patients with disease and 1 without, so the
  comparison would mix size with outcome. It is no longer a main test.
- An earlier draft tested whether noise costs transplant patients more than
  others. The pilot saw that only at ε = 1. It is now reported beside the main
  tests.

## Amendment 1, 25 December 2026

Made after the plan was merged and **before any final run**. T2, T4, T5, the
number of tests and the Holm correction are unchanged.

- **T1 is harder to pass.** It compared the federated model only with the same
  network trained alone. The pilot had also tried two simpler models on the same
  PBC patients, and both did better than that network at 15 patients: AUROC 0.774
  (ridge logistic regression) and 0.776 (random forest) against 0.740. The first
  plan did not mention this. Against them the pilot gain was +0.079 (95% CI
  -0.003 to 0.160) and +0.077 (0.003 to 0.152), not +0.113.
- **T3 keeps its comparison and its test; its claim is narrower.** T3 changes the
  training method and adds noise at the same time. In two checks on invented
  patients, about two thirds and about 85% of the drop came from the method,
  before any noise was added. So T3 cannot show that the noise alone protects.
  Only the noise gives a guarantee, whatever its share of the measured drop.

## Amendment 2, 25 December 2026

Made after a review of the code and **before any final run**. **The five main
tests, their calculation and the Holm correction are unchanged.**

- **The clinical ranges** no longer wait for a clinician. They were checked against
  published studies instead, and the plan says openly that no clinician was
  involved.
- **A stronger attack is reported beside T2 and T3** (`audit/partner.py`). A partner
  hospital can subtract its own part from every round's total and study what the
  others sent. On invented patients this raised the exposure of transplant patients
  from 0.70 to 0.73 without protection, and from 0.58 to 0.60 with it. We chose this
  attack from three candidates because it was the strongest on invented patients.
- **A simpler model is reported beside the network**: logistic regression, trained
  the same way (`--arch logreg`). In the pilot it predicted transplant better than
  the network (0.757 against 0.723) and exposed those patients more (0.828 against
  0.716, before the correction for shared patients). Its settings and its number of
  rounds (12) were chosen on invented patients. Its protected training takes 200
  steps, so a real run would need a second key.
- **T5 is also reported with one number per random cohort.** Its patients share the
  same 40 cohorts a level, so the test over patients is a little too sure of itself.
- **ε is now defined** (rule 3), and the claim of T4 is worded more carefully.
- **One key serves one training.** The code now refuses to use a key twice.

## Main tests

Coded in `audit/primary.py`. One-sided, Holm correction across the five, a claim
holds at adjusted p < 0.05.

| | Claim | Data | Test |
|---|---|---|---|
| T1 | A 15-patient hospital does better with the federated model than with the best model it can train alone | PBC | Nadeau-Bengio, 50 splits |
| T2 | Encryption alone is not enough: transplant patients are the most exposed to partner hospitals | PBC | Permutation within hospitals |
| T3 | Protected training (clipping and shared noise, ε = 3) lowers their exposure | PBC | Paired Wilcoxon over the transplant patients |
| T4 | Encryption pays for the noise: at ε = 3, transplant is predicted better with encryption than without | PBC | Nadeau-Bengio, 100 splits |
| T5 | It is rarity, not PBC: the same patients are more exposed when their group is 5% than when it is 50% | Three real heart hospitals | Paired Wilcoxon over patients |

In T1, "the best model it can train alone" is the best of five on the test
patients: the network at 6, 36 and 100 epochs, ridge logistic regression, and a
random forest. Choosing it that way favours the hospital's own model.

**What we will do with each answer**

- T1 fails: we report the difference and its interval, and do not claim that a
  15-patient hospital gains over its best own model.
- T2 or T3 fails: the central claim fails. We say so, and the paper becomes a
  short paper on the method.
- T4 fails: we report the difference and its interval, and drop "encryption
  pays" from the title and abstract.
- T5 fails: we limit the claim to PBC. If T5 holds but the result per random cohort
  does not (p ≥ 0.05), we call it a sign and not a finding.

**What T4 can and cannot show.** That less noise is needed with encryption is
arithmetic: without it, the same guarantee takes √3 = 1.7 times more noise. T4
measures what this is worth in accuracy for the rarest patients. Any secure way of
adding up the updates would give the same benefit, not only CKKS.

Reported beside them, not part of the decision:

- ε = 1 and 8; noise-free training; 12 rounds
- **the stronger partner attack**, with the highest exposure that the guarantee
  allows any attack
- **logistic regression instead of the network**: exposure, protection and accuracy.
  If it does better, we say so and give the reason for the network, or drop it
- T5 with one number per random cohort
- **where the drop in T3 comes from**: how much from the training method and how
  much from the noise, with intervals (`audit/drop.py`)
- the federated model against each of the five own models separately
- **what the noise costs**, for every outcome, with intervals
- **using the model without joining.** A 15-patient hospital may gain just as
  much by only receiving the model. If so, T1 must be worded as "gains from the
  federated model", not "gains from contributing"
- small against large hospitals, a trend so far (`audit/retest.py`)
- all four real hospitals: exposure with and without noise
- TabPFN, the Mayo score, a larger bias correction, the raw uncorrected numbers

## Rules fixed in advance

1. **Scaling and gaps** use hand-set clinical ranges, not our patients' averages,
   in every arm. Otherwise one patient changes everyone's data and the privacy
   guarantee breaks.
2. **Settings** for noisy training were chosen on invented patients
   (`audit/practice.py`), separately with and without encryption. Both came out
   the same: 100 steps, learning rate 0.3, clipping 0.5
   (`audit/dp_settings.json`).
3. **ε is stated for a partner hospital**, which knows its own part of the noise,
   at δ = 0.0001. "Without encryption" means the same ε against the server,
   which would then see each hospital's update by itself. ε compares training with
   a patient against training with that patient's record blanked out. If the record
   is swapped for another patient's instead, ε = 3 becomes 6.9 for the same noise.
   The paper gives both. ε = 3 also needs everyone to follow the protocol: a server
   that passes off one hospital's update as the total would leave ε = 5.8.
4. **Plain federated training runs 2 rounds**, the median early-stopped round of
   the existing experiments.
5. **The attack** is LiRA over 2,048 models with a correction for models that
   share patients (arXiv:2605.25819). It attacks every round's model. This is not
   the most a partner hospital could learn. The stronger attack is reported beside
   it, and only the ε guarantee covers every attack.
6. The audit trains many models in plain arithmetic. `tests/test_locks.py` checks
   that the encrypted protocol trains the same model.

## First rehearsal on invented patients, 24 December 2026

This was before Amendment 1, so T1 is the old, easier test here.

`bash audit/run_all.sh rehearsal` ran every step in 15 minutes on two cores.
The invented patients have the effects built in, so this checks the code, not
the claims.

| Test | Effect | Adjusted p |
|---|---|---|
| T1 | +0.070 AUROC | 0.03 |
| T2 | +0.116 exposure | 0.0003 |
| T3 | -0.120 exposure | < 0.0001 |
| T4 | +0.014 AUROC | 0.03 |
| T5 | +0.144 exposure | < 0.0001 |

Untrained models, which cannot leak, showed no gap between outcomes (0.51 for
all of them), and none between 5% and 50%. Using the model without joining was
as good as joining for a 15-patient hospital (difference 0.000).

**T4 is the test most likely to fail.** Its effect was small in the rehearsal.

## Second rehearsal, with Amendment 1, 25 December 2026

The same script on the same invented patients, now 20 steps with `audit/drop.py`.
All of them ran without errors.

| Test | Effect | p | Adjusted p | |
|---|---|---|---|---|
| T1 | +0.068 AUROC | 0.04 | 0.058 | just missed |
| T2 | +0.116 exposure | 0.0001 | 0.0003 | holds |
| T3 | -0.120 exposure | < 0.0001 | < 0.0001 | holds |
| T4 | +0.014 AUROC | 0.03 | 0.058 | just missed |
| T5 | +0.144 exposure | < 0.0001 | < 0.0001 | holds |

**The harder T1 also makes T4 harder to pass.** T4 is calculated as before and
its effect did not change. But the Holm correction ties the five tests together:
a larger p-value for T1 raises the bar for T4. **T1 and T4 are now the tests most
likely to fail.** We saw this before any final run and leave the plan as it is.
Changing it because a rehearsal missed would be tuning it until it passes.

Also seen:

- Of the drop in T3, 69% came from the training method and 31% from the noise.
- Untrained models again showed no gap between outcomes (0.51 for all of them),
  and none between 5% and 50%.
- After correction, no patient's exposure was above the theoretical limit.
- At ε = 3 no outcome showed a clear loss of accuracy.
- Using the model without joining was again as good as joining for a 15-patient
  hospital (difference 0.000).

## Third rehearsal, with Amendment 2, 25 December 2026

All steps ran without errors in 22 minutes on two cores. **The five main tests gave
exactly the numbers of the second rehearsal**, so the new code changed nothing in
them. The new side results, on invented patients:

| Exposure of transplant patients | No protection | ε = 3 | Drop |
|---|---|---|---|
| Main attack | 0.702 | 0.582 | 0.120 |
| Stronger partner attack | 0.731 | 0.597 | 0.134 |
| Main attack, logistic regression | 0.714 | 0.605 | 0.109 |

- The stronger attack found more, and the protection still worked against it. No
  attack can get above 0.876 at ε = 3 under the guarantee.
- T5 with one number per random cohort: +0.138 (95% CI 0.129 to 0.146), against
  +0.144 per patient. The two agree.
- Logistic regression predicted as well as the network without noise (transplant
  0.669 against 0.636, p = 0.41). With noise it lost more on transplant (0.605
  against 0.687, p = 0.09).
- The first try gave logistic regression only the network's 2 rounds, which left it
  untrained (transplant 0.51). We then chose its rounds on invented patients and
  repeated the steps for it. The table shows the repeat.

## Final runs

```bash
bash audit/run_all.sh                                 # PBC and heart, about 45 minutes
python -m audit.baselines --cohort pbc --tabpfn --splits 20    # own environment, see requirements-audit.txt
```

## Closest work, checked 24 December 2026

- **federated-audit** (github.com/jackal1-66/federated-audit, no paper linked):
  Fed-Heart-Disease with CKKS, LiRA and noise at ε = 1 to 8. No results per
  patient, per outcome or per hospital. Cite it, and check again before
  submitting.
- **Knolle et al., Nature 2026**: patient-level audit of centrally trained models
  on seven large datasets.
- **Grivet Sébert et al., arXiv:2205.04330**: shared noise under homomorphic
  encryption, on handwriting images. The idea behind lock 2.
- **arXiv:2610.01650**: CKKS with noise on handwriting images, per client.

## Known limits, to be stated in the paper

- The four PBC hospitals are simulated, and 25 patients had a transplant.
- Transplant is a treatment decision that ends follow-up.
- The model does not beat the 1989 Mayo score. The paper is about privacy.
- All hospitals must be online, and everyone is assumed to follow the protocol.
- No clinician has reviewed the clinical ranges.
- OpenFHE protects the key shares with noise of a fixed size. Its developers call
  that enough for a limited number of openings, not a proof. We use a new key for
  every training (100 openings).
- Protected training sends about 31 MB per hospital, against 4 MB before.

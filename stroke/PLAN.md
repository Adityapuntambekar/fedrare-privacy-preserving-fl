# Stroke test plan: can privacy risk be known before training?

**Status: draft, 29 December 2026. Not merged.** On 29 December 2026 a copy of the patient data
(`IST.rda`) was downloaded inside the public RESIDE repository. **It was never opened,** and it
will not be used: the tests use the corrected file named under Data. As far as we know, nobody on
this project has opened any copy; whoever merges this confirms it. Everything here comes from
published papers and from invented patients. The plan counts only once it is merged, and that must happen before
the file is opened.

Written for the journal paper. It changes nothing in `audit/`, `locks/` or
`docs/aime/PLAN.md`, and it runs nothing on the PBC or heart patients.

## The idea

Doctors already ask whether a study has enough patients for the number of inputs in its
model ("events per variable"). **The same count tells you, before training, how exposed
the patients will be.**

> signal = √( (inputs + 1) × (1 − share) / n ),  exposure = Φ( signal / √2 )

- **n**: patients with that outcome in the training data
- **share**: their share of all patients there
- **exposure**: how well an attacker can tell who was in the training data
  (0.5 = guessing, 1 = always right)

**The core is not new.** Without the part about rare outcomes, "signal = √(inputs /
patients)" was shown in 2009 for pooled genetic data (see Closest work). What this plan adds
is the step to clinical prediction models and rare outcomes, and a test on real hospitals
with the forecasts written down first.

**Nothing in it is fitted.** A hospital network knows both numbers beforehand and can add
up its counts encrypted. For a rare outcome, roughly:

| Patients with the outcome, per input | 1 | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|
| Expected exposure | 0.76 | 0.69 | 0.62 | 0.59 | 0.56 | 0.54 |

**Why it should hold.** In a fully trained logistic regression, every patient pulls the
model towards themselves. Statisticians call the strength of that pull leverage. Over all
patients it adds up to the number of inputs plus one, so the average depends only on
counts. Splitting that sum between the outcomes gives the formula.

**Where it stops.** It is for logistic regression trained to the end, and it describes the
average patient in a group, not the worst one. A network can leak more or less.

## What this corrects

The journal plan of 29 December used "signal = 2.5 / √n", whatever the number of inputs.
**That rule does not hold in general.** On invented stroke patients its constant ranged
from 0.2 to 4.3. It fitted PBC and heart because those models were alike. Do not
print it as a general rule in the AIME paper. "About 200 similar patients are enough"
falls with it: the number depends on the inputs.

## What we already know about these patients

The data are public and have been studied for years, so this is not a blind test in every
sense. Before writing this plan we had read:

- how often each outcome happened (Lancet 1997, PubMed 9174558)
- the list of variables (Sandercock et al. 2011, https://doi.org/10.1186/1745-6215-12-101)
- one benchmark on the same patients (Kruger, MICCAI workshop 2026,
  https://papers.miccai.org/miccai-2026-sat/paper/SWITCH_003.pdf). Logistic regression
  reached AUROC 0.786 for the outcome at 6 months. Three more complex models did no
  better (0.778 to 0.786). That is one reason why logistic regression is our main model.

We found no study of privacy attacks on these data, after a few searches.

## Data

- **File:** `IST_corrected.csv`, version 2, https://doi.org/10.7488/ds/104. Not the first
  version, which has wrong dates. Its SHA-256 goes into this folder; the file does not.
- **Licence:** Open Data Commons Attribution (ODC-By). Reuse is allowed with a notice. The
  authors also ask to be told where the data came from in any paper: the source, the
  funders and the trial group.
- **Patients:** 19,435 in 467 hospitals and 36 countries. All stay in, whatever the final
  diagnosis. Hospitals with fewer than 10 patients are left out; we report how many.

| Outcome | In the file | Published rate |
|---|---|---|
| `good6`: alive and independent at 6 months | OCCODE 3 or 4 (1 or 2 = no, else missing) | 37.1% |
| `death14`: dead within 14 days | ID14, where SET14D = 1 | 9.2% |
| `recur14`: new ischaemic stroke within 14 days | ISC14 | about 3.4% |
| `bleed14`: bleeding stroke within 14 days | H14 (a slightly wider definition) | about 0.8% |

**Inputs, all known when the patient entered the trial:**

- **Long list, 23:** age, blood pressure, delay, sex, symptoms on waking, atrial
  fibrillation, scan done, infarct visible, heparin, aspirin, the eight deficits, drowsy,
  unconscious, and three stroke types (the others are the reference).
- **Short list, 8:** age, drowsy, unconscious, arm, leg, speech, neglect, atrial
  fibrillation. These are the parts of the published PLAN score that the trial recorded
  (O'Donnell et al. 2012, https://doi.org/10.1001/2013.jamainternmed.30). That score was
  made on Canadian patients, not on these.

Fixed ranges scale the inputs: age 50 to 95, blood pressure 105 to 215, delay 0 to 48 hours
map to −2 to +2. "Can't assess" counts as half. A missing value becomes the middle of its
range. Not used: hospital, country, dates, treatment, and the file's own predicted risks
(EXPDD, EXPD6, EXPD14), which were made from these patients.

## Steps, in this order

1. **Merge this plan.**
2. **Count only.** A script prints patients per country and hospital, how many values are
   missing, and how many patients had each outcome. No link between inputs and outcomes.
3. **Split by country.** Sort countries by number of patients. The 3rd, 6th, 9th and so on
   are for development, the others for the test. If fewer than 12,000 patients are left
   for the test, take every fourth country instead.
4. **Write down the forecasts** with the real counts (`forecasts.csv`) and **merge them**.
5. **Development countries:** check that the code reads the file correctly. A change to the
   plan is an amendment, dated and merged before step 6. **Also before step 6, a clinician checks**
   the outcomes, the inputs, the scaling ranges and the risk thresholds. What they change is an
   amendment too.
6. **Test countries: one run.** No second try and no tuning afterwards.

## Main tests

One-sided, Holm correction across the four; a claim holds at adjusted p < 0.05. Coded in
`rehearse.py`.

| | Claim | How it is tested |
|---|---|---|
| **H1** | Exposure is known before training | In **every** cell of the table below, the measured exposure is at most 0.02 above and at most 0.05 below the forecast. One cell that fails is enough to fail H1 |
| **H2** | Fewer inputs protect rare patients at no real cost | 40 separate small networks, `death14`: with 8 inputs instead of 23, (a) exposure is lower, (b) AUROC at ε = 3 is less than 0.02 worse, **and** (c) the ordinary model also loses less than 0.02 AUROC, in the small networks and in the whole network. All parts must hold |
| **H3** | With hundreds of hospitals, encryption saves accuracy | `death14`, ε = 1, 23 inputs: AUROC with encryption is higher than without. Corrected t-test over 100 splits |
| **H4** | With enough patients, protection is nearly free | `death14` and `good6`, ε = 3: both lose less than 0.02 AUROC against ordinary logistic regression |

If H2 holds, we also test whether 8 inputs predict **better**. This needs no extra
correction, because it is only tested after the first step has passed.

**Too low is the dangerous mistake** in H1, so it gets the smaller margin.

**Why part (c) of H2.** Noise hurts a long list of inputs more than a short one. Without (c), H2
could pass although the short list throws away information that doctors need.

### H3 is not a repeat of the failed tests

The gain from encryption has already failed twice, both times on the PBC patients at ε = 3:

- T4, with 4 hospitals: +0.011 AUROC (-0.006 to 0.028)
- the added test, with 17 hospitals: +0.017 (-0.031 to 0.065)

H3 asks about hundreds of hospitals and a common enough outcome. **It uses ε = 1 because we expect
the gain to be clearer there, and the reader must know that.** A stricter guarantee needs more
noise, so sharing it matters more. We had also seen signs of it: on PBC, ε = 1 gave +0.056 (0.004
to 0.108) as an uncorrected side result, and prototypes on invented stroke patients gave about
+0.04 at ε = 3 and +0.10 at ε = 1.

So H3 cannot rescue the failed tests. If it holds, we write "at ε = 1, with hundreds of
hospitals", never "encryption saves accuracy" in general. The result at ε = 3 is shown beside it,
whatever it is.

### Forecasts for H1

With the published rates and 14,000 test patients. Step 4 replaces them with real counts.
"8 networks" and "40 networks" mean that the test hospitals are dealt at random into that
many separate networks. Cells with fewer than 10 such patients in training are left out.

| Network | Outcome | Patients with it, in training | Exposure, 23 inputs | Exposure, 8 inputs |
|---|---|---|---|---|
| All hospitals | good6 | 2,597 | 0.521 | 0.513 |
| | death14 | 644 | 0.552 | 0.532 |
| | recur14 | 238 | 0.587 | 0.554 |
| | bleed14 | 56 | 0.678 | 0.611 |
| 8 networks | good6 | 325 | 0.561 | 0.537 |
| | death14 | 80 | 0.644 | 0.589 |
| | recur14 | 30 | 0.734 | 0.649 |
| 40 networks | good6 | 65 | 0.633 | 0.583 |
| | death14 | 16 | 0.795 | 0.693 |

Beside it, without a claim: two rival forecasts. One counts all patients instead of similar
ones; the other is the old 2.5 / √n rule.

## Calibration and usefulness

A model can rank patients well and still give wrong risks. Protected training therefore
sends a second small encrypted summary: how many patients fell into each of 40 risk groups,
and how many of them had the outcome. It gets 10% of the privacy budget, so the total
guarantee stays the same.

**Fixed limits, for `death14` and `good6` at ε = 3.** We call the protected model well
calibrated only if all three hold, as medians over the splits:

- calibration slope between 0.85 and 1.15
- observed divided by expected patients between 0.90 and 1.10
- average error over ten risk groups at most 0.01 worse than ordinary logistic regression

This is a check with limits, not a fifth test. For `recur14` and `bleed14` the numbers are
shown without a verdict, because noise can swamp so few patients.

**Usefulness:** net benefit for `death14` at risk thresholds of 5%, 10% and 20%, against
ordinary logistic regression, treating everyone and treating no one. **A clinician
confirms these thresholds before step 6.**

## Shown beside the tests, without a claim

- exposure of patients without the outcome, where the forecast is close to 0.5
- the attack at 1% and 10% false alarms
- exposure with protection, and the most that the guarantee allows
- a stronger attack that uses every number in the released model
- the network from the AIME paper, after 2 and 12 rounds
- all outcomes at ε = 1 and 3, with and without encryption
- accuracy when a whole country is left out of training
- accuracy and calibration by sex, and for patients over 80

## What we will do with each answer

- **H1 fails:** the main claim fails. We show where the forecast broke, and in which
  direction. If measured exposure is above the forecast, we warn against using it.
- **H2 fails:** we report all its parts and do not advise shorter models.
- **H3 fails:** encryption is described only as what hides each hospital from the server.
- **H4 fails:** we report the loss and do not call protection cheap.
- **Calibration misses a limit:** we say that the risks need correcting before any use.

## Rules fixed in advance

1. **Ordinary model:** logistic regression, ridge 1, 12 Newton steps. Every step needs only
   sums over hospitals.
2. **Attack:** LiRA with random halves of every hospital, 1,024 models, corrected for models
   that share patients. The score is signed, so models that learned nothing give 0.50.
3. **Protected model:** one encrypted summary per hospital, then the calibration summary.
   Settings were chosen on invented patients, separately with and without encryption
   (`settings.json`). The ridge never landed at the edge of its grid.
4. **Networks that are skipped:** a network with fewer than 4 patients with the outcome is left out
   of H1, and one with fewer than 10 is left out of H2. The rule uses counts only. We report how
   many were skipped.
5. **Guarantee:** ε for a partner hospital, for one patient's record left blank, and
   δ = 0.00001. The AIME value of 0.0001 is too weak for 19,435 patients. ε is for one
   released model.

## Rehearsal on invented patients, 29 December 2026

14,000 invented patients in about 300 hospitals, four populations. In two of them the
disease has thresholds and U-shapes that logistic regression cannot follow. To save time it
used 512 models and 50 splits, half of the final run. This checks the code and the size of
the study. It does not predict the result.

| | Simple 1 | Simple 2 | Complicated 1 | Complicated 2 |
|---|---|---|---|---|
| H1: average miss of the forecast | 0.007 | 0.006 | 0.008 | 0.008 |
| miss if all patients are counted | 0.066 | 0.065 | 0.066 | 0.062 |
| miss of the old 2.5 / √n rule | 0.030 | 0.030 | 0.030 | 0.028 |
| H2: exposure lower by | 0.093 | 0.094 | 0.089 | 0.088 |
| H2: AUROC, 8 against 23 inputs | +0.013 | +0.007 | +0.044 | +0.051 |
| H2 (c): ordinary model, 8 against 23 inputs, small networks | +0.008 | not run | not run | not run |
| H2 (c): the same, whole network | **-0.022** | not run | not run | not run |
| H3: encryption adds | +0.136 | +0.133 | +0.131 | +0.119 |
| H4: loss, `death14` | 0.007 | 0.006 | 0.009 | 0.011 |
| H4: loss, `good6` | 0.005 | 0.004 | -0.003 | -0.001 |

- H1, H3 and H4 held in all four populations. The effects are built in, so they should.
- **H2 failed in the one population where we have repeated it with part (c).** In the whole
  network the ordinary model loses 0.022 AUROC with 8 inputs (0.016 to 0.029), over the limit of
  0.02. In the small networks it loses nothing. Without part (c), H2 had held in all four.
- **The repeat is not finished.** Part (c) was added after a review on 29 December. The other
  three populations still have to be run. In the first one, all other numbers came out the same,
  and no network was skipped.
- **The forecast was slightly high almost everywhere**: 72 cells, measured minus forecast
  from -0.028 to +0.001. That is the safe side.
- **H1 can fail.** With 20 undeclared extra inputs, 13 of 18 cells were more than 0.02 above
  the forecast, the worst by 0.105.
- "8 inputs predict better" held in three of four populations. That is why it is not a main
  claim.
- Calibration at ε = 3 was inside all three limits in all four populations (slopes 0.99 to
  1.01). Without encryption at ε = 1 it was poor (slopes 0.46 to 0.56).
- **Changed after the first rehearsal, before any real data:** the margins of H1 (they were
  0.03 on both sides, and one complicated population failed), the claim of H2 (it was
  "better"), and the scoring of H3 (it was wrong and favoured encryption).

## Ethics

- The trial's authors write that patients agreed to take part, but that **consent to publish
  the raw data was not obtained**. They judged the anonymous file to be no material risk.
- We attack only models that we train ourselves. We never try to find out who anyone is, and
  we publish averages over groups, never a result for one patient or one hospital.
- **Ask the mentor whether your institution wants an ethics statement or a waiver** before
  step 2.

## Known limits

- The trial ran from 1991 to 1996. Stroke care has changed.
- The hospitals are real, but the network is not: we hold all the data in one place.
- A partner hospital can subtract its own patients, so it sees slightly more than the
  forecast says: about 7% more signal with 8 hospitals, almost nothing with 300.
- That less noise is needed with encryption is arithmetic, and any secure way of adding up
  would do the same. H3 measures what it is worth.
- All hospitals must be online for the two summaries, but not for 100 rounds.
- The scaling ranges were set by hand. No clinician has seen them.

## Closest work, checked 29 December 2026

| Work | What it already shows | What it leaves open |
|---|---|---|
| **Sankararaman et al. 2009**, Nature Genetics, https://doi.org/10.1038/ng.436 | **The core of our formula.** For averages of genetic markers, signal = √(markers / people) | No prediction models, no outcomes, no rare groups |
| **Azize and Basu 2025**, AISTATS, https://arxiv.org/abs/2402.10065 | The same for each person, and a sketch for many other estimators | They leave the conditions for other estimators to future work. Nothing on rare groups or patients |
| **Tan et al. 2023**, AISTATS, https://arxiv.org/abs/2205.14055 | **Exposure in logistic regression from the ratio of inputs to records**, exact for bell-shaped inputs | Has to be solved by computer. No rare outcomes, no patients |
| **Dorseuil et al. 2026**, NeurIPS, https://arxiv.org/abs/2602.15919 | Leverage decides each record's exposure, also in logistic regression | Needs the data and a trained model. No group averages, no forecast from counts |
| **Moore et al. 2022**, https://doi.org/10.3390/jcp2040045 | On 105 public tables, the ratio of inputs to records in each class is one of the best signs of a class at risk. Logistic regression included | No formula. Says at risk or not, from trained examples |
| Tobaben et al., https://arxiv.org/abs/2402.06674 | The square-root law for images | Balanced classes, images only |
| Vrettos et al. 2026, https://arxiv.org/abs/2610.30229 | Four small models find at-risk patients before training | Needs the data in one place. Says who, not how much |
| Ritchie 2012, https://www2.uwe.ac.uk/faculties/BBS/BUS/Research/economics2012/1209.pdf | UK data centres ask for at least ten degrees of freedom before a regression is released. He calls that number arbitrary | About revealing values, not about who took part |

**We must not claim** that exposure depends on inputs and patients, that rare groups are more
exposed, that the square-root law is ours, or that nobody forecast risk before training.

**We found nobody who**

1. wrote the rule for rare outcomes in counts alone, or linked it to events per variable;
2. tested such a forecast on patients in real hospitals, written down before training;
3. used only counts that hospitals can add up encrypted.

The formula is a short step from known results, so **the paper stands on the test, not on
the formula**. "We found nobody" is the result of about twenty searches, not proof.

**Not read in full:** Sankararaman et al. (we used the restatement in Azize and Basu, equation
14), Moore et al. (partly), Knolle et al. in Nature 2026
(https://doi.org/10.1038/s41586-026-10688-0) and Hu et al. 2025 on rare classes
(https://doi.org/10.1109/TIFS.2025.3607261). Of Azize and Basu, Tan et al. and
Dorseuil et al. we searched the full text and read the main results. Someone should read all
of these before submission and search once more.

## Still to do

- [ ] Before step 6: a clinician checks the outcomes, the inputs, the ranges and the thresholds
- [ ] Finish the repeated rehearsal: populations 2, 3 and 4
- [ ] Decide on H2 before the merge: keep part (c) for the whole network, where H2 will probably
      fail, or ask it only of the small networks, which the claim is about
- [ ] Write the script for steps 2 to 4, and the final run for step 6, with tests
- [ ] Your approval, then merge

# AIME 2027 paper: outline

Draft for review, 29 December 2026. Every number comes from the final
results of 28 and 29 December ([RESULTS.md](RESULTS.md) and `results/audit/`). Nothing was
run for this outline.

**Rules of the conference** (official page, read 29 December): abstract by 31 January, at
most 250 words; paper by 7 February; both "Anywhere on Earth". At most 10 pages **including
references**, Springer LNCS template. The page does not say whether papers are anonymous, or
whether an appendix is allowed. Ask before relying on either.

## The message

> **Encryption hides the hospital, not the rare patient.** In a small federated network, the
> patients with the rarest outcome stay the most exposed, to the partner hospitals. Protected
> training lowers that exposure, and the same patients pay for it in accuracy.

**Title:** *Encryption Hides the Hospital, Not the Rare Patient: A Patient-Level Privacy Audit of
Federated Learning*

Title and message are agreed. The paper itself is in [paper/](paper/README.md).

## Draft abstract

Hospitals that treat rare diseases have too few patients to train good prediction models
alone. Encrypted federated learning lets them train together without sharing data. We ask
which patients remain exposed. Four simulated hospitals trained a model on 418 patients with
primary biliary cholangitis, 25 of whom had a liver transplant. Playing a curious partner
hospital, we measured for every patient how well the shared models reveal that they took part
(0.5 is guessing, 1 is certainty). Tests and analysis were fixed before the final run, after a
pilot on the same patients. A hospital with 15 patients predicted death better with the
federated model than with its best own model (AUROC +0.063, 95% CI 0.016 to 0.111). Yet
transplant patients stayed the most exposed to partner hospitals: 0.685, against 0.574 for the
others. Limiting each patient's influence and adding shared noise inside the encryption (ε =
3) lowered this to 0.580. The same patients paid for it: AUROC for transplant fell from 0.763
to 0.671, while the loss for death was small and unclear. At three real heart hospitals,
patients were more exposed when their diagnosis was made rare than when it was common (by
0.134). We could not show that encryption saves accuracy at this noise level, with 4 or with
17 hospitals. Encryption hides updates from the server, not rare patients from the partners.
Federated studies should report exposure and accuracy for each patient group, not only on
average.

## Page plan

| Section | Pages |
|---|---|
| Title and abstract | 0.6 |
| 1 Introduction | 1.0 |
| 2 Related work | 0.7 |
| 3 Methods, with Figure 1 | 2.6 |
| 4 Results, with Figure 2, Tables 1 and 2 | 2.6 |
| 5 Discussion and limits | 1.1 |
| Data, ethics and AI statements | 0.3 |
| References, 23 | 1.1 |
| **Total** | **10.0** |

If it runs over: shorten Related work first, then the encryption details (point to the code).

## 1 Introduction

1. A rare-disease hospital has few patients. A shared model helps, but data cannot be shared.
2. Common answer: federated learning with encrypted updates. The server sees nothing.
3. **The gap:** the partner hospitals must open the shared model to use it. A partner can then
   ask of any patient: was this person in the training data?
4. Average privacy numbers hide this, because rare patients are few. Knolle et al. (Nature
   2026) showed it for large models trained in one place. We ask it for small hospitals that
   train together under encryption.
5. **What we add:**
   - an audit of every patient, with a partner hospital as the attacker
   - a protected version (split key, shared noise, hidden score), attacked again
   - what that protection costs, for each outcome
   - main tests fixed before the final run, including the two that failed

## 2 Related work

- **Encryption with noise, in medicine:** Health-FedNet (Shahid et al. 2026) combines both across
  five simulated hospitals and attacks its own model. It reports one overall attack rate (43.2%
  down to 5.7%), and checks age and gender groups only for accuracy. We report exposure for
  every patient and every outcome.
- **Encryption with noise, as a method:** Heikkilä et al. 2020 combine secure sums with shared
  noise. Grivet Sébert et al. 2022 and Yıldırım et al. 2026 use encryption, both on handwriting
  images. Grivet Sébert et al. already treat the participating clients as curious. **So neither
  our noise nor our attacker is new. The audit of every patient is what we add.**
- **Who is exposed:** Kulynych et al. 2022; Knolle et al. 2026, on large medical models trained
  in one place; Hu et al. 2025, rare classes leak more, on images.
- **Closest in data:** the federated-audit repository (heart hospitals, noise, encryption). It
  reports no results per patient, outcome or hospital, and links no paper.
- One sentence: we did not find a patient-level audit of encrypted federated learning with a
  partner hospital as the attacker. Write "to our knowledge".

## 3 Methods

**3.1 Patients (0.5 page).** PBC: 418 patients, 17 inputs; 232 alive, 161 died, 25 transplant.
Split into four simulated hospitals (107, 104, 103, 104) by disease stage; transplants 3, 5, 6
and 11. Heart: 740 patients from four real hospitals (303, 261, 46, 130). Scaling uses fixed
clinical ranges, so no patient changes another patient's data.

**3.2 Training and encryption (0.7).** Network with 3,331 weights, 2 rounds of federated
averaging. CKKS with a split key: every hospital holds one share and a total opens only when
all take part (128-bit security, ring dimension 8192). 0.13 seconds per round on one machine;
about 31 MB sent per hospital for a protected training. **Say openly:** the audit trains
thousands of models without encryption, and tests check that the encrypted protocol trains the
same model.

**3.3 Attacker and attack (0.7), Figure 1.** One partner hospital that follows the protocol but
is curious. It sees every round's shared model. Attack: LiRA over 2,048 models, corrected for
models that share patients. Exposure is the attack's AUC for each patient. A stronger attack,
where the partner first subtracts its own part, is reported beside it.

**3.4 Protected training (0.4).** Each patient's influence is clipped, and every hospital adds a
share of the noise before encrypting. 100 rounds. ε = 3 for a partner hospital, δ = 0.0001, for
one record left blank (ε = 6.9 if a patient is swapped for another). Settings were chosen on
invented patients.

**3.5 Tests fixed in advance (0.3).** Five main tests with Holm correction, plus one added
later with its own plan. **Say that a pilot on the same patients came first**, so T1 to T4
confirm it under stricter rules and are not independent evidence. T5 had never been looked at.
Link the dated plan in the repository.

## 4 Results

**4.1 The shared model helps small hospitals (0.3).** T1: +0.063 (0.016 to 0.111), adjusted
p = 0.0099, against the best of five own models. Only receiving the model is as good
(-0.0005), so write "gains from the federated model", never "from contributing". Full-size
hospitals: +0.016 (-0.005 to 0.037), not clear.

**4.2 Rare patients stay the most exposed (0.8), Figure 2.** T2: 0.685 against 0.574, adjusted
p = 0.0003. The most exposed single patient is a transplant patient (0.801), but one patient
who stayed alive comes close (0.790). Encryption is not useless: without it, the server would
reach 0.817 for transplant patients. T5 points to rarity itself as the cause: at three real
heart hospitals, exposure was 0.134 higher (0.127 to 0.149) at 5% than at 50%.

**4.3 Protection works, and rare patients pay (0.8), Table 2.** T3: 0.685 to 0.580, a drop of
0.106 (0.085 to 0.128). The highest single exposure falls from 0.801 to 0.598. **Transplant
patients stay the most exposed group after protection:** 0.580 against 0.551 (descriptive, not
one of the tests). Of the drop, 0.066 comes from the training method and 0.040 from the noise;
**only the noise gives a guarantee**. Stronger attack: 0.713 to 0.592. Cost for transplant:
AUROC 0.763 to 0.671, a loss of 0.092 (0.009 to 0.176), of which 0.085 comes from the training
method.

**4.4 What we could not show (0.4).** T4 failed: with encryption, transplant is predicted
+0.011 better (-0.006 to 0.028). The added test with 17 hospitals failed too: +0.017 (-0.031 to
0.065). With 25 transplant patients we can only detect gains of about 0.06.

**4.5 How strong is the attack in practice? (0.3)** For transplant patients, ordinary training:
at a false alarm rate of 8.2% the attack finds 22.5% of those who took part, and at 0.1% it
finds 0.8%. These are the rates we measured; the attack was set for 10% and 1%. **Say this
before a reviewer does:** a careful attacker finds almost nobody.

## 5 Discussion and limits

1. Encryption answers "what does the server see?", not "what do the partners learn?"
2. Advice for a small network: report exposure for each patient group; add noise if a rare
   group matters; tell clinicians what it costs that group.
3. Privacy and fairness meet here: the group that needs protection is the group that pays.
4. **Limits, all in the paper:** the four PBC hospitals are simulated; only 25 transplants;
   transplant is a treatment decision; "alive" patients were followed for different lengths of
   time; T1 to T4 confirm a pilot on the same patients; no clinician checked the ranges; everyone
   is assumed to follow the protocol and be online; the model does not beat the 1989 Mayo score;
   no calibration.
5. Next: a test on patients of hundreds of real hospitals, planned before the data are opened.
   One sentence, no formula.

## Figures and tables

| | Shows | Source |
|---|---|---|
| Figure 1 | Who sees what: encryption hides the updates, but every partner opens the model | **Drawn:** `figures/fig1_who_sees_what.pdf` |
| Figure 2 | a: exposure of every PBC patient, ordinary and protected. b: heart patients, diagnosis made rare or common | **Drawn:** `figures/fig2_exposure.pdf`, from `patients_pbc_fedavg.csv`, `patients_pbc_dp_eps3.csv`, `rarity_heart_summary.csv` |
| Table 1 | All six tests: claim, result, interval, p, holds or fails | `primary_tests.csv`, `RESULTS.md`, `hospitals_pbc_summary.csv` |
| Table 2 | Each outcome: AUROC and exposure for ordinary, clipping only, ε = 3 and ε = 1 | `utility_pbc_summary.csv`, `groups_pbc_*.csv` |

Both figures are drawn at the printed width (12.2 cm) by `figures/draw.py`, from saved tables
only. Together they take about two thirds of a page, plus captions.

**Caption, Figure 1.** *Who sees what in protected training.* Every hospital adds up its patients'
clipped updates and a share of the noise, and encrypts the result. The server adds the
encrypted sums and can read none of them. All hospitals together open the total, so every
partner holds the shared model of each round. Our attacker is one of them. Ordinary training
works the same way, without clipping and noise.

**Caption, Figure 2.** *Rare patients are the most exposed, and protection lowers it.* **a** Every
dot is one of the 418 PBC patients; bars are averages. Below each group are its average and its
highest exposure. "Protected" means clipping and shared noise at ε = 3. **b** Patients of
three real heart hospitals, ordinary training. The diagnosis was made rare or common by
drawing patients at random, 40 times for each share, with hospital sizes kept the same.
Averages with 95% intervals over patients.

**Table 2, ready to use**

| Outcome | AUROC: ordinary / clipping / ε = 3 / ε = 1 | Exposure: ordinary / clipping / ε = 3 / ε = 1 |
|---|---|---|
| Alive | 0.837 / 0.838 / 0.837 / 0.827 | 0.564 / 0.566 / 0.548 / 0.527 |
| Died | 0.849 / 0.843 / 0.842 / 0.833 | 0.589 / 0.575 / 0.556 / 0.533 |
| **Transplant** | **0.763 / 0.678 / 0.671 / 0.639** | **0.685 / 0.619 / 0.580 / 0.543** |

Untrained models, which cannot leak, gave 0.51 for every outcome. That is the zero line of the
exposure columns.

## Do not write

- that encryption saves accuracy for rare patients. Both tests failed. The gain at ε = 1
  (+0.056, 0.004 to 0.108) was a planned side result without correction; one sentence at most
- that a hospital gains by contributing
- that the noise alone explains the drop in exposure
- "2.5 / √n" or "200 patients are enough" as a rule. It does not hold in general
- "first" without "to our knowledge"
- how many patients the attack "works on". That count grows with the number of simulated models:
  with four times as many, 2 of 25 transplant patients at ε = 3 would become about 19 of 25
- that patients can be identified. The attack asks whether a known person took part
- a privacy limit without saying which one: at ε = 3 no attack can pass 0.718 if a record is
  left blank, or 0.876 if a patient is swapped, which is how our attack is set up

## Questions reviewers will ask

| Question | Answer |
|---|---|
| Only 25 rare patients? | Yes, that is what a rare outcome looks like. T5 repeats the finding in 275 heart patients |
| Simulated hospitals? | For PBC yes, for heart no |
| Why a network and not logistic regression? | We report both. It predicts as well (transplant 0.750 against 0.763) and exposes slightly more (0.708 against 0.685) |
| Is membership a real harm? | Taking part in a study of a rare liver disease reveals the disease |
| Why CKKS and not simple secure addition? | Any secure addition would do. Say so |
| Did you tune until it worked? | Rules were fixed before the run, and two failed tests are in the paper |

## References to use

All 23 are in [paper/references.bib](paper/references.bib), confirmed on 29 December 2026 at the official
records (Crossref, PubMed, PMLR, arXiv, UCI). Where an arXiv paper has been published, the
published version is cited.

- **Heart data:** UCI now asks for the year 1989. A comment in `audit/cohorts.py` says 1988; use
  1989 in the paper.
- **TRIPOD+AI** has a published correction (https://doi.org/10.1136/bmj.q902). Use the corrected
  version of the checklist.
- **Before submission,** check again whether Jälkö 2026, Heikkilä 2020, Grivet Sébert 2022 and
  Yıldırım 2026 have been published somewhere. We found only the arXiv versions.
- **Read in part only:** Health-FedNet, Hu, Grivet Sébert and Heikkilä were searched for the facts
  used here, not read from start to end. An author should read them.

## Statements at the end

- **Data and code:** both datasets are public; code, plan and results are in the repository. It
  needs a licence first.
- **Thanks to the heart data's investigators.** The data owners ask every publication to name
  them: Andras Janosi (Budapest), William Steinbrunn (Zurich), Matthias Pfisterer (Basel) and
  Robert Detrano (Long Beach and Cleveland). See `data/heart/DATA_SOURCE.md`.
- **Ethics:** ask the mentor what the institution wants for public, anonymous data.
- **AI use, required by AIME, placed before the references.** Their form: "The author(s) used
  [tool] for [activity class]. After using this technology, the author(s) reviewed the results
  and take(s) full responsibility for the contents of the manuscript." Claude wrote code, ran
  analyses, searched the literature and drafted text here, so naming only language help would be
  wrong. The classes come from the STM list that AIME links. Four of its nine fit: writing or
  drafting content (2), illustrative figures (5), visualisations of results (6) and gathering
  references (8). A proposed wording is in `paper/sections/statements.tex`.

## Before submission

| By | What | Who |
|---|---|---|
| 5 January | Title and message: done. Ask the mentor about a doctor and the ethics statement | You |
| 12 January | Methods and results moved into the template (drafted by Cowork), figures and tables in place | Cowork, you review |
| 19 January | Full draft in the LNCS template, within 10 pages | |
| 26 January | Mentor and doctor have read it; TRIPOD+AI checklist filled in | You |
| **31 January** | **Abstract submitted** | You |
| 5 February | Every number checked again against the tables; licence and README done | |
| **7 February** | **Paper submitted** | You |

**Open point:** whether the paper mentions that TabPFN was planned as a side comparison but has
not been run.

# Where the clinical ranges come from

`audit/cohorts.py` scales every lab value with a fixed range. The ranges were
written by hand before any audit run, and checked on 25 December 2026 against
published studies of **other** patients. **No clinician has reviewed them.**

Why not use our own patients' averages? One patient would then change everyone's
data, and the privacy guarantee would break.

A range is where most patients should fall. Values outside it still count, up to
twice its width.

## PBC

| Value | Our range | Published | Fits? |
|---|---|---|---|
| Age, years | 30–75 | 22–83 (1); 21–86 (2); 52 ± 9.5 (3) | Yes |
| Bilirubin, mg/dL | 0.3–20 | 0.2–25.1 (1); 0.2–22.9 (2) | Yes |
| Albumin, g/dL | 2.5–4.5 | 2.3–5.8 (1); 2.5–5.3 (2) | Yes |
| Cholesterol, mg/dL | 150–800 | 108–1096 (1); 77–1036 (2) | Yes |
| Triglycerides, mg/dL | 50–300 | 42–448 (1) | Yes |
| SGOT | 30–300 | 66 ± 42 (3) | Yes, but our top is high |
| Platelets, thousands | 100–450 | 245 ± 100 (3) | Yes |
| Prothrombin time, seconds | 9.5–14 | 11.6 ± 1.5 (3) | Yes |
| Urine copper, µg/day | 15–300 | averages of 170 and 537 in 18 patients (4); 72 in early and 207 in late disease, 70 patients with a related disease (5) | Little data |
| Alkaline phosphatase, U/L | 300–6000 | 47–2264, median 304 (1); 70–4615, median 729 (2) | **Weakest** |

**Alkaline phosphatase is the least certain.** Our top is above both published
maxima, and our bottom is about the median of one study. Laboratories of the time
used different scales. The range was not computed from the data file, but this
dataset is well known, so we cannot rule out that its scale influenced the choice.
We keep the range and say so.

Studies 1 and 2 give the lowest and highest value with a median; study 3 gives
average ± standard deviation. Study 2 reports bilirubin, albumin and cholesterol
in other units, converted here. Study 3 prints no units for its lab values; we
read them as the usual US ones.

1. Raszeja-Wyszomirska et al. 2013, 120 patients, https://doi.org/10.1155/2013/510547
2. Longo et al., Gut 2002, 400 patients in Milan, https://doi.org/10.1136/gut.51.2.265
3. Peters et al., Hepatology 2007, 535 patients at 12 US centres, https://doi.org/10.1002/hep.21759
4. Parés et al., Gastroenterology 1981, https://pubmed.ncbi.nlm.nih.gov/7202940/
5. Gross et al., Gastroenterology 1985, primary sclerosing cholangitis, https://doi.org/10.1016/0016-5085(85)90326-9

**Not used:** Deering et al. 1977 (PubMed 870369). It is almost certainly the
trial that our own patients come from, so it is not an independent check.

## Heart

A range spans 2 standard deviations either side of its middle, so it is compared
with "average ± 2 SD" in published patients. None are from our four hospitals.

| Value | Our range | Published | Fits? |
|---|---|---|---|
| Age, years | 30–75 | 28–80 (A); 30–74 (B); 35–82 (C) | Yes |
| Resting systolic pressure, mmHg | 90–180 | 94–170 (A); 90–164 (B); calculator limits 90–200 (D) | Yes |
| Total cholesterol, mg/dL | 100–400 | 103–248 (B); calculator limits 130–320 (D) | Yes, but our top is high |
| Maximum heart rate | 80–200 | 109–193 (A); 105–194 (C); 101–188 (B, patients with angina) | Yes, a little wide |
| ST depression, mm | 0–4 | "0 to 4 mm or more" (E); 2.2 ± 1 in patients with ischaemia (F) | Yes |

- A: 34,212 patients in the Henry Ford treadmill registry, https://doi.org/10.1186/s12911-017-0566-6
- B: 970 Korean patients, https://doi.org/10.1186/s40885-019-0108-x (the 779 controls, except where stated)
- C: 155 Danish patients with suspected heart disease, https://doi.org/10.2147/JIR.S54360
- D: American College of Cardiology risk calculator, https://tools.acc.org/cvd-risk-estimator-plus/
- E: 268 men before bypass surgery in Oslo, abstract only, https://doi.org/10.1111/j.1365-2796.1991.tb00354.x
- F: 60 patients in Jerusalem, abstract only, https://doi.org/10.1016/0002-9149(91)90740-c

**Not used:** the treadmill study in Am Heart J 2009
(https://doi.org/10.1016/j.ahj.2009.04.015). It is from the Cleveland Clinic, one
of our four hospitals.

## Do the exact numbers matter?

Hardly. Checked on **invented** patients, with our ranges replaced by published ones:

| PBC ranges | Transplant exposure | Alive / died | Transplant at ε = 3 | AUROC for death, without / with noise |
|---|---|---|---|---|
| As in the code | 0.702 | 0.573 / 0.619 | 0.585 | 0.754 / 0.764 |
| Only alkaline phosphatase, 47–2264 | 0.692 | 0.567 / 0.611 | 0.583 | 0.764 / 0.766 |
| Six published ranges | 0.683 | 0.567 / 0.605 | 0.579 | 0.762 / 0.753 |

| Heart ranges (T5) | Exposure when rare (5%) | When common (50%) | Difference |
|---|---|---|---|
| As in the code | 0.703 | 0.572 | +0.130 |
| Published ones | 0.715 | 0.569 | +0.146 |
| Ours, 50% wider | 0.696 | 0.571 | +0.124 |

These are smaller runs than the planned ones (512 models and 10 splits for PBC, 10
draws for heart). They do not predict the results on real patients.

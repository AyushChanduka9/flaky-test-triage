# Cost-aware flaky test triage

Predicting which failing tests are *flaky* rather than genuinely broken — and
evaluating it under a protocol that doesn't flatter the model.

A **flaky test** passes and fails non-deterministically on identical code. When one
fails in CI, the developer can't tell whether their change broke something. The
industry answer is to rerun the test until it contradicts itself, which is expensive
and — as measured below — barely works.

---

## The problem, in three measurements

All three come from `scripts/audit_labels.py` on this repo's data. Nothing here is
quoted from a blog post.

### 1. Rerunning does not find flaky tests

The source dataset reran every test **10,000 times**. Using the recorded index of each
test's first failure, a realistic CI rerun budget catches almost nothing:

| Rerun budget | Flaky tests caught | Share |
|---:|---:|---:|
| 1   | 18 / 825  | **2.2%** |
| 10  | 36 / 825  | **4.4%** |
| 100 | 86 / 825  | **10.4%** |

Over 95% of flaky tests survive a 10-rerun budget undetected. This is the argument
for prediction.

> Caveat: a few `FirstFailingRunID` values exceed the documented 10,000 reruns, so the
> far tail of this distribution is unreliable. Budgets ≤ 100 are unaffected, which is
> where the practical argument lives.

### 2. The dataset's two labels barely agree

The release ships two independent flakiness labels, and they are **not** redundant:

| | count |
|---|---:|
| flaky by both sources | 62 |
| rerun-observed only | 763 |
| tool-detected only | 141 |
| **Cohen's kappa** | **0.110** |
| **Jaccard on positives** | **6.42%** |

Raw agreement is 96.54%, which is meaningless at a 3% base rate — calling everything
non-flaky "agrees" 97% of the time. Chance-corrected, agreement is near zero.

This is a *mechanism* difference, not noise. Rerun labels catch non-order-dependent
flakiness (concurrency, timing). Tool labels come from iDFlakies, which permutes test
order to find **order-dependent** flakiness — which same-order reruns can never catch,
at any budget. So a test labelled flaky by tooling that never failed in 10,000 reruns
is most likely order-dependent, not mislabelled.

Consequence: silently picking one label redefines the task. `flaky_triage.labels`
exposes `rerun`, `tool`, `union` and `agreed` and makes the caller choose.

### 3. Published accuracy was a split artefact — and it reproduces here

Prior flaky-test classifiers reported F1 ≈ 82%. Rahman, Dutta and Shi
([OOPSLA 2025](https://doi.org/10.1145/3763098)) showed that came from a flawed split
plus an unrealistically balanced dataset; corrected, the same approach scored **56.62%**
and their improved model reached **65.79%**.

Tests within one project share identifiers, helpers and idioms, so a random split lets
a model memorise *the project* instead of learning flakiness. `scripts/run_baseline.py`
runs both protocols so the gap is a measured output of this repo, not a borrowed claim:

| Model | Random k-fold PR-AUC | Leave-one-project-out PR-AUC |
|---|---:|---:|
| Stratified dummy (floor) | 0.031 | 0.094 |
| Logistic regression | 0.181 | 0.149 |
| **Random forest** | **0.782** | **0.185** |

Read as lift over the dummy floor on the same protocol, the random forest goes from
**25× → 2.0×**.

**The sharper finding:** under the naive split the random forest looks *4.3× better*
than logistic regression (0.782 vs 0.181). Under a leak-free split that advantage
nearly vanishes (0.185 vs 0.149). The extra capacity was being spent memorising
projects, not learning flakiness.

> Methodological note: the leave-one-project-out figure is a **macro-average over
> projects whose prevalence ranges 0.02%–35.9%**, so it is not directly comparable to a
> pooled k-fold number — which is why the dummy floor is reported on both protocols and
> why `score_fold` emits a per-fold `baseline_ap` and `ap_lift`. The dummy's *higher*
> LOPO score is this averaging effect, not a model improvement.

---

### 4. Calibration does not survive the project shift

A triage decision compares costs, so `P(flaky)` has to mean what it says. A model can
rank acceptably and still be badly calibrated, which silently corrupts every
cost-based threshold built on top of it.

`scripts/run_calibration.py` fits the calibrator on a **disjoint set of training
projects** — never the held-out one, since in deployment you have no labels for a new
project. (sklearn's `CalibratedClassifierCV` isn't group-aware, so the nested protocol
is implemented directly in `calibration.py`.)

| Calibrator | PR-AUC | ECE | median slope | median intercept |
|---|---:|---:|---:|---:|
| none | 0.186 | 0.0992 | 0.852 | −2.018 |
| sigmoid (Platt) | 0.186 | 0.0978 | 1.614 | 0.518 |
| isotonic | **0.155** | **0.0865** | 0.778 | −0.410 |
| sigmoid + *oracle* prevalence | 0.186 | **0.0703** | 1.395 | **−0.018** |

Perfect calibration is slope 1.0, intercept 0.0. Four things fall out:

**Standard recalibration barely helps.** Platt scaling moves ECE 0.0992 → 0.0978. The
calibrator is fitted on projects whose flake rates don't match the target either, so it
has nothing useful to transfer.

**Isotonic buys calibration with discrimination.** Best ECE of the deployable options,
but PR-AUC falls 0.186 → 0.155 — it's a step function, so it ties scores together and
destroys fine-grained ranking. For a triage system that must *rank* which tests to
spend reruns on, that trade is probably the wrong way round.

**Miscalibration is almost perfectly explained by prevalence shift.**

```
corr(held-out project flake rate, ECE) = 0.977
```

The mechanism is visible directly: mean predicted probability spans only
**0.020–0.105** across folds, while true prevalence spans **0.0002–0.620**. On Alluxio,
62% of tests are flaky and the model predicts 8%. On Activiti, 1.6% are flaky and it
predicts 10%. The output range cannot track the real variation.

**But knowing the base rate is necessary and not sufficient — the important result.**
An oracle prevalence correction (using the held-out labels, so diagnostic only) removes
just **28%** of the calibration error, and it is not uniform: it helps 17 of 23 projects
and makes **6 worse**. It does structurally straighten the curve — the median intercept
moves from 0.518 to −0.018 — while leaving ranking untouched, since the transform is
monotone.

So the residual 72% is not a base-rate problem. On projects where the model has little
signal, shifting probabilities upward just converts vague errors into confident ones.
Per-project threshold tuning won't fix that. **Declining to predict is the fix**, which
is what the next stage builds.

> Note: this protocol reserves ~30% of the training projects for the calibrator, leaving
> less data to fit the model. That is a real cost of doing calibration honestly.

### 5. Abstention works — but not on the signal you'd reach for first

`scripts/run_abstention.py` compares four abstention signals, all computable
**without held-out labels** (a signal needing labels isn't deployable). `random` is
the floor: an uninformative signal gives a flat risk-coverage curve, so anything near
0% is noise.

| Signal | AURC | risk@100% | risk@70% | risk@50% | vs random |
|---|---:|---:|---:|---:|---:|
| random (floor) | 0.03061 | 0.03098 | 0.03035 | 0.03024 | — |
| **confidence** | 0.04065 | 0.03098 | 0.03529 | 0.03790 | **−32.8%** |
| ensemble variance | 0.01415 | 0.03098 | 0.01648 | 0.01359 | +53.8% |
| **novelty** (isolation forest) | **0.01410** | 0.03098 | 0.01644 | 0.01377 | **+53.9%** |

**Confidence-based abstention is worse than abstaining at random.** This is the trap the
calibration stage predicted, and it reproduces cleanly: when probabilities don't transfer
across projects, "low confidence" doesn't mean "likely wrong". The confidently-wrong
predictions on shifted projects are exactly the ones a confidence filter keeps.

What does work is *epistemic* uncertainty — tree disagreement, and feature-space novelty
— both ~53% better than the floor. These measure "am I extrapolating?" rather than "how
sure am I?", which is the right question when the shift is the problem.

**The caveat that matters more than the headline.** Risk falls partly because abstention
removes the hard *positive* cases:

| Coverage | risk | flaky tests retained |
|---:|---:|---:|
| 100% | 0.0310 | 100% |
| 70% | 0.0165 | **~37%** |
| 50% | 0.0136 | **~24%** |

At 50% coverage the system abstains on three-quarters of the flaky tests it exists to
find. Risk reduction alone is **not** evidence the policy is useful — `positive_retention`
is reported in the same table so this can't be read selectively. Whether the trade is
worth it is a question for the cost model, not the risk curve.

**Conformal prediction's guarantee does not hold here, measurably.** Split conformal
assumes exchangeability between calibration and test data; holding out a whole project
breaks that by construction. Measured rather than assumed:

```
mean empirical coverage: 0.881   (target 0.900)
mean set size          : 0.942   (1.0 = informative, 2.0 = says nothing)
projects below target  : 10 of 23
worst: alluxio 0.380, hbase 0.622, undertow 0.765
```

Alluxio gets **38% coverage against a 90% target**. A mean set size below 1.0 means some
prediction sets are *empty* — the threshold fitted on confident, correct calibration data
excludes both labels on shifted points. Coverage is always reported next to set size,
because a set containing both labels covers trivially while saying nothing.

**Project-level gating is the most useful result.** Since the failure is organised by
project, the deployable question is "should I trust the model on this project at all?"

```
Spearman(mean novelty, ECE)       = +0.726
Spearman(mean tree variance, ECE) = +0.518
```

Dropping just the single most novel-looking project moves mean ECE **0.0978 → 0.0763, a
22% reduction** — chosen without looking at a single held-out label. A label-free
novelty score can flag in advance which projects the model should decline, which is a
shippable policy in a way that per-test confidence filtering is not.

### 6. The two mechanisms are two different problems

Finding 2 *inferred* that the disagreeing labels detect different mechanisms. This stage
replaces the inference with explicit third-party labels: [IDoFT](https://github.com/TestingResearchIllinois/idoft)
records a detected mechanism per test (`OD`, `OD-Vic`, `OD-Brit`, `NOD`, `NDOD`, `ID`, …).
Joining it onto FlakeFlagger covers 512 tests, 230 of them order-dependent across 8
projects.

**The inference was right, and the number is stark:**

| IDoFT order-dependent | not rerun-flaky | rerun-flaky |
|---|---:|---:|
| no | 25,131 | 773 |
| **yes** | **178** | 52 |

**178 of 230 order-dependent tests (77.4%) never failed once in 10,000 same-order
reruns.** That isn't a labelling disagreement, it's a structural blind spot: rerunning in
a fixed order cannot expose a failure that requires a different order. So a model trained
on rerun-derived labels is a *NOD model* whatever we call it.

One documentation detail mattered: IDoFT says to "use `UD` if you do not know the
category", so those 76 tests are **unlabelled, not a mechanism**, and are excluded rather
than scored.

| Task | PR-AUC | base rate | lift | ROC-AUC | folds |
|---|---:|---:|---:|---:|---:|
| NOD detection | 0.185 | 0.090 | **2.05×** | 0.725 | 23 |
| OD classification | 0.728 | 0.599 | **1.22×** | 0.573 | 7 |

OD's PR-AUC of 0.728 looks strong until you read it against a 0.599 base rate — the lift
is 1.22× and ROC-AUC is 0.573, barely above chance. Per project it's wildly unstable:
Activiti 0.980, java-websocket **0.155**, wro4j **0.250**. Three of seven folds rank
*worse than chance*.

**Cross-mechanism transfer is the decisive test** (ROC-AUC; 0.500 = no transfer). Every
cell holds out the evaluation project, so no fold trains on the tests it is scored
against:

| | eval on NOD | eval on OD |
|---|---:|---:|
| trained on NOD | **0.725** | 0.536 |
| trained on OD | 0.395 | **0.573** |

Matched mechanism **0.649**, crossed mechanism **0.465**. A NOD-trained model ranks OD
tests at chance, and an OD-trained model ranks NOD tests at 0.395 — *worse* than chance,
meaning the features indicating OD point away from NOD. These are two problems sharing a
name.

Feature importances agree more than expected (Spearman **+0.812**), but that agreement is
weak evidence: it is read off a model at ROC-AUC 0.573. The likeliest reading is shared
*confounding* — both mechanisms favour big, slow, heavily-covered tests — rather than
shared mechanism signal.

> Scope caveat: the OD task is framed as *classification* ("given a test IDoFT confirmed
> flaky, is the mechanism order-dependent?") so both classes are verified labels. Treating
> every uncovered test as non-OD would be positive-unlabelled learning, since IDoFT is not
> an exhaustive census of any project. With 230 positives over 8 projects, this is the
> thinnest result in the repo and is reported as directional.

## Why these metrics

At a 3.16% positive rate, accuracy and ROC-AUC both flatter a model. Average precision
is the headline, with precision@k alongside it, because the deployed decision is "which
handful of tests do I spend attention on". Brier score is tracked because the planned
triage stage needs *calibrated* probabilities to weigh a rerun's cost against a false
developer interruption — which is also why the baselines use `class_weight="balanced"`
rather than resampling, since resampling distorts the base rate and makes scores
uninterpretable as probabilities.

## Quick start

```powershell
pip install -r requirements.txt
python scripts/download_data.py
python scripts/audit_labels.py --save
python scripts/run_baseline.py --model random_forest --label rerun --save
python scripts/run_calibration.py --save
python scripts/run_abstention.py --save
python scripts/download_idoft.py
python scripts/run_mechanisms.py --save
```

Baseline ~60s on a CPU laptop, calibration ~120s, abstention ~85s, mechanisms ~70s.
No GPU anywhere.

```powershell
python -m pytest -q
```

## Layout

```
src/flaky_triage/
  config.py      paths, Zenodo source, leakage allowlists
  data.py        download, join, join diagnostics
  labels.py      the four label definitions, agreement audit, rerun-budget curve
  features.py    feature matrix, with label/identifier leakage guards
  evaluation.py  leave-one-project-out, metrics, protocol comparison
  baseline.py    dummy / logistic / random forest / hist-GBDT
  calibration.py ECE / slope / reliability, group-aware nested calibration,
                 prevalence correction
  selective.py   risk-coverage, abstention signals, conformal coverage check,
                 per-project gating
  mechanisms.py  IDoFT join, OD/NOD category mapping, cross-mechanism transfer
scripts/         download_data.py, download_idoft.py, audit_labels.py,
                 run_baseline.py, run_calibration.py, run_abstention.py,
                 run_mechanisms.py
tests/           88 tests, focused on leakage, split correctness, whether an
                 uninformative abstention signal is detected as useless, and
                 whether a column added downstream can become a feature
```

`build_matrix` is an **allowlist**, not a denylist, and that is deliberate. An earlier
denylist version silently admitted `mech_od` — the label of the mechanism task — as a
feature, and the OD model scored a perfect 1.000 on every held-out project. Nothing
failed; the number just looked impossible. A regression test now asserts that columns
added downstream stay inert.

The join is on `testClassName#testMethodName`, because the two files use different
project names (`logback` vs `qos-ch-logback`). This is only safe because no test key
appears under more than one project in either file — `load_joined` verifies that and
raises if it ever stops holding. 26,134 of 26,619 feature rows join (98.2%); the
remainder are projects present in only one file.

## Data

[FlakeFlagger replication package](https://doi.org/10.5281/zenodo.4450723)
(Alshammari et al., ICSE 2021), **CC-BY-4.0**. Only the three CSVs are used
(~10.4 MB); the record's ~35 GB of coverage tarballs are not needed.

[IDoFT](https://github.com/TestingResearchIllinois/idoft) (UIUC) supplies per-test
mechanism labels (~2.2 MB). The two datasets are complementary by construction:
FlakeFlagger's 10,000 same-order reruns find non-order-dependent flakiness, IDoFT's
order permutation finds the order-dependent flakiness those reruns structurally cannot.

Both are downloaded, not committed.

26,134 tests · 25 projects · 23 features · 3.16% flaky · 512 with mechanism labels

## Status

- [x] Data loader with join and leakage verification
- [x] Label audit — the two sources disagree (κ = 0.110)
- [x] Rerun-budget curve — 4.4% caught in 10 reruns
- [x] Leave-one-project-out baseline — reproduces the generalisation collapse
- [x] Group-aware nested calibration — recalibration does not transfer: ECE correlates
      0.977 with prevalence shift, and an oracle base-rate fix recovers only 28% of it
- [x] Selective prediction — confidence-based abstention is *worse than random*;
      epistemic signals beat the floor by ~53%; project-level gating cuts ECE 25%
      with no labels
- [x] Separate OD / NOD models — confirmed with explicit IDoFT labels that 77.4% of
      order-dependent tests are invisible to same-order reruns, and that the two
      mechanisms do not transfer (crossed 0.465 vs matched 0.649)
- [ ] Cost model: CI minutes vs false developer interruptions — the open question is
      whether abstaining on ~63% of flaky tests at 70% coverage is a trade worth making
- [ ] More OD labels: 230 positives over 8 projects is the repo's thinnest result

## References

- Rahman, Dutta, Shi. *Understanding and Improving Flaky Test Classification.* OOPSLA 2025. [doi:10.1145/3763098](https://doi.org/10.1145/3763098)
- Alshammari et al. *FlakeFlagger: Predicting Flakiness Without Rerunning Tests.* ICSE 2021.
- Lam et al. *iDFlakies: A Framework for Detecting and Partially Classifying Flaky Tests.* ICST 2019.
- Shi et al. *iFixFlakies: A Framework for Fixing Order-Dependent Flaky Tests.* ESEC/FSE 2019 — source of the OD-Victim / OD-Brittle distinction.
- Lam et al. *Root Causing Flaky Tests in a Large-Scale Industrial Setting.* ISSTA 2019 — Google: ~16% of 4.2M tests fail independently of code changes; 2–16% of the testing budget goes to reruns.
- Leinen et al. *Cost of Flaky Tests in Continuous Integration.* ICST 2024 — ≥2.5% of productive developer time.

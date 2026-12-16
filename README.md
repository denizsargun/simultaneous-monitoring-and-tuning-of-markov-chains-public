# Simultaneous Monitoring and Tuning of Markov Chains

A simulation framework for controlling a Markov chain that can only be observed
at a cost. At every step an agent decides **whether to measure** the hidden state
and **how to tune** the chain's transition matrix, while keeping a Bayesian belief
over the hidden state and the hidden category of the system.

This repository accompanies

> D. Sargun, H. B. Tulay, C. E. Koksal, *Belief-Space Control for Personalized
> Cancer Treatment via Active Inference*, Allerton Conference on Communication,
> Control, and Computing, 2026.

**Data note.** The paper's experiments use AACR Project GENIE BPC **colorectal**
cancer data. This repository instead ships aggregate transition matrices fitted to
AACR Project GENIE BPC **NSCLC** (non-small-cell lung cancer) data: a baseline
matrix and additive treatment effects per patient cohort. It contains no
patient-level data. See [Data](#data).

**Research use only.** Nothing here is validated for clinical use or is medical
advice.

## Quick start

```bash
git clone https://github.com/denizsargun/simultaneous-monitoring-and-tuning-of-markov-chains-public.git
cd simultaneous-monitoring-and-tuning-of-markov-chains-public
pip install -r requirements.txt
python3 -m simulation.runner sample_configs/sample_run.yaml
```

Run commands from the repository root; paths in the configs are relative to it.
Results are written to `results/simulation_results/<timestamp>/`.

Or, from Python:

```python
from simulation.runner import run_from_yaml

result = run_from_yaml("sample_configs/sample_run.yaml")
print(result["runs"][0]["requested_metrics"])
```

## Model

Categories `c`, hidden states `X_k`, a desired state distribution `π*`, and a tuning
basis `B^(c,a)`: for each category `c` and action `a`, `B^(c,None) = P_0^(c)` (the
untreated baseline) and `B^(c,a) = rownorm(clip(P_0^(c) + T^(c,a)))`, with the last
(absorbing) state kept absorbing.

```
C, X_0 ─► b_0 ─► M_1 ─► T_0 ─► P_1 ─► X_1 ─► Y_1 ─► P̂_1 ─► b_1 ─► M_2 ─► T_1 ─► …
          └─ agent decides ─┘  └─ environment ───┘  └─ agent updates ─┘
```

At each step `k`:

1. **Agent decides** from its belief `b_k`: whether to measure the next state,
   `M_{k+1}`, and the action weights `w_k`.
2. **Environment** (true category `C`): `P_{k+1} = (1 − α_k) P_k + α_k T_k^(C)` with
   `T_k^(C) = Σ_a w_{k,a} B^(C,a)`; samples `X_{k+1} ~ P_{k+1}(X_k, ·)`; reveals
   `Y_{k+1} = X_{k+1}` if `M_{k+1} = 1`.
3. **Agent updates** its model of each category it has not ruled out,
   `P̂_{k+1}^(c) = (1 − ᾱ_k) P̂_k^(c) + ᾱ_k T_k^(c)`, and its joint belief with a
   Bayes filter (predict with `P̂_{k+1}`, then condition on `Y_{k+1}`).

## Configuration

Every run is driven by a YAML file; see the annotated
[`sample_configs/sample_run.yaml`](sample_configs/sample_run.yaml). Every parameter
is required and a missing one raises an error instead of falling back to a default;
the exceptions are the metric flags (absent means off) and the optional
`environment.state_names`.
Sections: `data`, `agent` (`measurement_policy`, `tuning_policy`), `environment`,
`costs`, `metrics`, `visualization`, `output`.

### Measurement policy — when to observe

| Parameter | Values |
|---|---|
| `state_measurement_decision_algorithm` | `entropy_threshold` (measure when the state-belief entropy ≥ `entropy_threshold`) \| `dynamic_programming` (a measurement-only value-iteration policy; requires `is_category_known: true`) |

### Tuning policy — which action to apply

| Parameter | Values |
|---|---|
| `tuning_space` | `data` (fitted matrices from `data/`) \| `synthetic` (one Metropolis–Hastings matrix per category) |
| `is_category_known` | `true` (prior one-hot on the true category) \| `false` (uniform prior, Bayesian inference) |
| `tuning_selection` | `given_constant` \| `random_constant` \| `convex` \| `argmax` |
| `constant_tuning_selection` | action name, required for `given_constant` |
| `tuning_cadence` | positive integer `N`: apply the selected action every `N` steps and `None` in between |

An action must be fitted for every category the agent models (only the true one
when the category is known, all of them otherwise); otherwise the run fails at
start-up. For example, `Targeted` is fitted only for `Targetable+` in the
`targ_pdl1` data. `random_constant`, `convex` and `argmax` can apply any action, so
with `is_category_known: false` they need a data file where every cohort has every
action (`pdl1_high` or `pdl1_pos`).

### Alpha (tuning rate)

The environment draws `α_k` from an exponential distribution clipped to `[0, 1]`
(so the realized mean is `m(1 − e^{−1/m})` for configured mean `m`). The agent uses
the configured, unclipped mean `m`, which overestimates the realized α when `m` is
large.

| Type | Environment | Agent estimate |
|---|---|---|
| `constant` | `α ~ Exp(m)` | `m` |
| `decaying` | `α ~ Exp(m·e^{−λk})` | `m·e^{−λk}` |

## Metrics

Computed from the logged episodes by `core.metrics` (the `Metrics` class, plus
`time_to_reach_regex_pattern` and `compute_overall_cost`):

| Metric | Description |
|---|---|
| `measurement_frequency` | fraction of steps with a measurement |
| `state_rates` | fraction of steps in each state |
| `time_to_reach` | step at which the single capture group of a regex `pattern` first matches the state trace |
| `tracking_error` | L2 distance between the true category's belief row and the true state |
| `control_error` | Jensen–Shannon distance between the belief and the steady state of the agent's model |
| `average_entropy` | mean state-belief entropy |
| `desired_distribution_distance` | L2 distance between the empirical state distribution and `π*` |
| `tuning_matrix_switches` | number of changes of the chosen action |
| `overall_cost` | Σ (`measurement_cost`·M + `switching_cost`·switch) |

Each run writes `config.pkl` (including the tuning basis), `episode_NNNN.pkl` (every
step's states, matrices, weights and belief), CSV summaries and a plot.

## Data

`data/` holds aggregate transition matrices for Stage IV NSCLC, fitted to the AACR
Project GENIE Biopharma Collaborative (BPC) NSCLC v2.0 registry. The files contain
**only fitted matrices and labels**: no patient records, identifiers, dates, transition
counts or free text.

| File | Cohorts (stratification) |
|---|---|
| `T_additive_complete_nsclc_targ_pdl1.pkl` | `Targetable+` (targetable driver), and driver-negative patients by PD-L1: `T-/PDL1-High` (≥50%), `T-/PDL1-Low` (<50%), `T-/PDL1-Unknown` |
| `T_additive_complete_nsclc_pdl1_high.pkl` | PD-L1 `High` (≥50%) vs `Low` (<50%), tested patients only |
| `T_additive_complete_nsclc_pdl1_pos.pkl` | PD-L1 `Positive` (≥1%) vs `Negative` (<1%), tested patients only |
| `T_additive_complete_nsclc_targ_pdl1_age65.pkl` | the four `targ_pdl1` cohorts, each split at age 65 (`<cohort> \| <65`, `<cohort> \| >=65`), estimated with empirical-Bayes Dirichlet partial pooling across the two age groups |
| `T_additive_complete_nsclc_targ_pdl1_three_levels_age65.pkl` | `Targetable+`, and driver-negative patients by PD-L1 `0` (<1%), `1-49`, `50+` and `Unknown`, each split at age 65 at diagnosis (`<group> \| <65`, `<group> \| >=65`); a (cohort, action) with no observed transitions from one of the live states has no entry |
| `T_additive_complete_nsclc_targ_pdl1_three_levels_age65_wo_12_outliers.pkl` | the same cohorts, refitted without 12 patients given as outliers; they fall in four cohorts, and the two `Unknown` ones are the only ones whose matrices differ |

`sample_configs/` use the `targ_pdl1` file. The web app's *Transition matrices* selector
offers all six: `docs/data/matrices.json` holds them as JSON (rounded to 6 decimals), and
`docs/app.html` inlines the same numbers.

Each pkl is a list of dicts, one per (cohort, action):

| Key | Meaning |
|---|---|
| `category` | cohort name |
| `action` | the string `"None"` (untreated baseline) or a treatment class: `Chemo`, `IO`, `Targeted`, `Chemo+VEGF`, `Investigational` |
| `P_0` | 3×3 weekly baseline transition matrix of the cohort (untreated) |
| `T` | 3×3 additive weekly effect of the action (zero for `None`) |
| `states`, `states_short` | `Progress`, `Disease Control`, `Death` (`PD`, `DC`, `D`); `Death` is absorbing |
| `simulation_interval_days` | 7 (one step = one week) |
| `stratification_mode` | `targ_pdl1`, `pdl1_high`, `pdl1_pos` or `targ_pdl1_three_levels_age65` (`targ_pdl1` in `T_additive_complete_nsclc_targ_pdl1_age65.pkl`) |

Inspect a file with `python3 peek_pkl.py data/<file>.pkl`. Only load pickles you
trust; `data/SHA256SUMS` lists the published checksums.

**How the matrices were estimated.** Observations (imaging and oncologist
assessments) were mapped to the three states per patient. `P_0` was estimated from
observation pairs with no active treatment and rescaled to a 7-day step. For each
action, `T` was fitted by maximum likelihood so that `(P_0 + T)^k` matches the
transitions observed while the action was active, with `k` the average observation
interval in weeks.

**Caveats.** Some (cohort, action) cells rest on few observed transitions, the age-split ones fewer still (in
`targ_pdl1_three_levels_age65`, fitted without pooling, down to 8 per (cohort, action), and one row of `T`
on a single transition). A patient whose PD-L1 is recorded only as positive or negative is counted as <1%,
which is to be fixed; this shapes `Negative`, `Low`, `T-/PDL1-Low` and above all PD-L1 `0`, mostly made up
of such patients. A patient whose first pathology report records no PD-L1 is counted as `Unknown` even if a
later report has the result, also to be fixed; most `Unknown` patients were in fact never tested, but a third
of them have a result the fit does not use. Entries of `P_0 + T` below zero are clipped. For example, `Chemo+VEGF` in
`T-/PDL1-High` has zero weekly probability of `Death`.

## Data Processing

[`data_processing/aacr_genie_nsclc/`](data_processing/aacr_genie_nsclc/) is the code that
fits the matrices from the GENIE BPC NSCLC v2.0 CSVs. **The data is not included**
(Tenet 6): the registry files, every patient-level table derived from them, the split
assignment and the record-ID lists stay with whoever has GENIE BPC access. Put the eight
CSVs in `private/aacr_genie_bpc/data_raw/nsclc/` (`private/` is git-ignored) and run,
from the repository root:

```bash
python3 -m data_processing.aacr_genie_nsclc.run_pipeline data_processing/aacr_genie_nsclc/pipeline.yaml
```

Every path and fitting parameter comes from
[`pipeline.yaml`](data_processing/aacr_genie_nsclc/pipeline.yaml), and a path inside the
repository that git does not ignore raises before anything is read.

| Step | Module | Writes |
|---|---|---|
| 1. Clean the CSVs | `load_raw_tables.py` | cleaned patient, imaging, oncologist-assessment, regimen and pathology tables |
| 2. PD-L1 per patient | `pdl1_categories.py` | a PD-L1 category per patient |
| 3. Cohort, states, actions, transition pairs, count tables | `count_transitions.py` (+ `regimen_categories.py`, `cohort_exclusions.py`) | treated and untreated count tables per matrix set |
| 4. Weekly `P_0` and additive `T` by maximum likelihood | `fit_additive_tuning_matrices.py` | `T_additive_complete_nsclc_<matrix set>.pkl` |

A matrix set is a stratification, or a stratification refitted without a cohort
exclusion's patients (`<stratification>_wo_<exclusion name>`). The one exclusion,
`12_outliers`, reads a list of record IDs that is not distributed; set
`cohort_exclusions: {}` in `pipeline.yaml` to run without it.

**Known issues**, each to be fixed in its own change because each fix changes the
matrices (marked "Known issue" in the code):

1. *PD-L1 binary result.* The binary PD-L1 field is upper-cased to `YES`/`NO` but tested
   for `'Yes'`, so all 182 patients whose PD-L1 comes from it are labelled `<1%`; at least
   17 of them are positive.
2. *A report without PD-L1 hides later results.* Per test slot, the first pathology report
   whose PD-L1 field is not missing is used, and "no PD-L1 on this report" counts, so 123
   tested patients land in `T-/PDL1-Unknown` (75 with a TPS).
3. *First PD-L1 test.* The first recorded test is used, not the latest one before treatment.
4. *Row correction after the fit.* `T[i] -= s/n` moves the effective matrix away from the
   maximum-likelihood optimum, because the likelihood already row-normalizes `P_0 + T`.
5. *Deaths outside treatment windows* are credited to the patient's last regimen and may
   also count in `P_0`.
6. *CPS labels* lack the `%` of the TPS labels, so the stratifications would raise on them;
   no patient has a CPS without a TPS.
7. *Regimens without an end date* contain every later event, and where windows overlap the
   earliest-starting one wins, so an open window takes the events of regimens that start
   after it (all 239 Investigational regimens have no end date).

### Holdout validation

[`holdout/`](data_processing/aacr_genie_nsclc/holdout/) holds the patient-level split for
testing the matrices on patients they were not fitted on: a 20% lockbox, left out of all
development work, and 5 patient folds over the other patients, dealt within strata of
category × first-line action × overall-survival status. All of a patient's pairs, regimens
and endpoints fall on one side of every split. `draw_splits` draws the assignment once and
refuses to draw again; `run_holdout` loads it and raises if its SHA-256 differs from
`assignment_sha256` in [`holdout.yaml`](data_processing/aacr_genie_nsclc/holdout/holdout.yaml),
or if the split parameters or the cohort's patients changed. The assignment itself is
patient-level and not distributed.

`run_holdout` then refits the matrices on each patient fold's training patients and writes
the validation file `private/aacr_genie_nsclc/holdout/validation_targ_pdl1_patient_fold_seed_0.json`
(`validation_file` in `holdout.yaml`): the refitted matrices and aggregates of the held-out
patients, with no record IDs. Open it in the web app's *Held-out accuracy* tab, which reads it
in the browser and sends it nowhere; it is derived from patient-level data, so keep it
private (Tenet 6).

## Web app

A client-side port of the simulator runs in the browser on the same matrices, with a
selector for the six data sets, a tab that compares (cohort, tuning policy, initial state) cases,
and a *Held-out accuracy* tab that tests the matrices on held-out patients from a validation
file you build yourself (see Holdout validation; it is not distributed).
It runs entirely in the visitor's browser; GitHub
Pages only serves the files. By default it measures the state every step and its agent
knows the true cohort, so it shows the effect of the tuning policy alone. ⚙ Settings adds
the monitoring policies, an unknown cohort, the costs, the desired distribution π* and a
fixed random seed; the *Additional metrics* sub-tabs show the belief, entropy and
monitoring metrics.

- [`docs/index.html`](docs/index.html): served by GitHub Pages at
  `https://denizsargun.github.io/simultaneous-monitoring-and-tuning-of-markov-chains-public/`;
  loads `docs/data/matrices.json` and re-runs on every change.
- [`docs/app.html`](docs/app.html): self-contained variant with the data sets inlined
  and an explicit Run button; opens directly from disk.

See [`docs/README.md`](docs/README.md).

## Repository layout

```
├── agents/               # Agent (measurement + tuning policies) and Belief
├── core/                 # config builder, recorder, metrics, plots, utilities
├── environment/          # true Markov chain, category, state, alpha generators
├── simulation/           # YAML runner and simulation loop
├── sample_configs/       # sample run and alpha × cadence sweep
├── data/                 # aggregate NSCLC matrices and their SHA256SUMS
├── data_processing/      # GENIE BPC NSCLC CSVs -> matrices, and the holdout split (code only)
├── docs/                 # web app
├── tests/                # smoke and regression tests
├── alpha_cadence_sweep.py
├── plot_time_to_reach_pattern.py
└── peek_pkl.py           # print a summary of a data pkl
```

## Design principles (tenets)

Code comments cite these as "Tenet N".

1. **Simulations are the source of truth.** Every step is logged; metrics are
   computed from the logs.
2. **PEP 8 / PEP 20**, formatted with Black.
3. **No hidden defaults.** Configuration fields are required and a missing value
   raises; a few internal helpers still carry defaults.
4. **Explicit names.**
5. **Data-independent core.** Generic code speaks of tuning, measurement and
   category rather than a particular domain.
6. **No patient-level data in the repository.** Registry files and every
   patient-level table derived from them stay in git-ignored folders; only
   aggregate transition matrices are published.

## Known limitations

- `argmax` selection is degenerate on chains with an absorbing state: every
  steady state is the absorbing state, so it always picks `None`.
- `tracking_error` uses the true category's joint belief row without normalizing it.
- Runs are not seeded, so they are not reproducible run-for-run.
- The `dynamic_programming` measurement policy is solved once, on the untuned
  baseline, and ignores tuning.
- The synthetic Metropolis–Hastings basis uses a non-symmetric proposal without
  the Hastings correction, so its stationary distribution is not exactly `π*`.

## Development

```bash
pip install -r requirements-dev.txt
black --check .
pytest
```

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

The code is licensed under the GNU Affero General Public License v3.0 only
([`LICENSE`](LICENSE)). The matrices in `data/`, `docs/data/` and the data sets
inside `docs/app.html` are derived from AACR Project GENIE data and are not covered
by the code license; use them in line with GENIE's terms of access.

## Acknowledgment

The authors would like to acknowledge the American Association for Cancer Research
and its material support in the development of the AACR Project GENIE registry, as
well as members of the consortium for their commitment to data sharing.
Interpretations are the responsibility of study authors.

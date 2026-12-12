# Personalized modeling protocols

A protocol records how to evaluate a model before fitting it. In the QSAR team,
ask for a protocol preview, review the split and selection metric, and request
changes before training. The same workflow is available through MCP and the
`qsaria-protocol` command after installing the project and prediction extra.

## Preview and apply a protocol

For a solubility dataset whose target column is `logS`, save this as `study.json`.

```json
{
  "question": "How accurately can we predict aqueous solubility for new scaffolds?",
  "endpoint": "logS",
  "unit": "log10(mol/L)",
  "task_type": "regression",
  "deployment": "new scaffolds",
  "audience": "guided",
  "metric": "mae",
  "tolerance": 0.5,
  "validation": {"kind": "holdout", "split_family": "scaffold", "seed": 42}
}
```

```bash
qsaria-protocol resolve study.json > snapshot.json
qsaria-protocol show snapshot.json
```

The snapshot identifies its contents by digest and records the source of each
setting. Set `audience` to `expert` for a compact technical view. A regression
tolerance is expressed in the target unit. Here ±0.5 logS corresponds to a
factor of about 3.16 in concentration.

An omitted or null validation seed resolves to 42 before review. An explicit
seed must be an integer from 1 through 2,147,483,647, the range the native
split policy preserves. The preview displays the seed, which is recorded as
`random_state` in holdout metadata and `seed` in the nested fold manifest. Reproducing row assignments
requires the same input rows, in the same order, and splitter implementation.

To prepare a single-model training request, save the following as `model.json`.

```json
{
  "representation": {"kind": "generated", "name": "rdkit_all"},
  "backend": {"name": "lightgbm"}
}
```

```bash
qsaria-protocol bind snapshot.json model.json > training-request.json
```

Pass that JSON to `QSARTrainingToolkit.train_qsar_model` as its `request`.
For a benchmark, use a benchmark request such as `{"backends":["lightgbm"]}`
and add `--benchmark` to the bind command. The protocol supplies the target,
task, split, primary metric, and tolerance. Existing explicit target columns and
task types must agree. Scikit-learn and LightGBM tuning use the selected metric across the
validation rows. Chemprop retains its native validation-loss tuning objective.
The campaign compares candidates using the declared development metric on the
same validation rows in every fold. It leaves the recommendation empty when
the leading scores tie, the evidence is incomplete, or the scored rows differ.

With MCP, call `qsaria_preview_protocol` first. To prepare a tool-ready request
at the same time, include the model or benchmark settings in `request` and set
`benchmark=true` for a campaign. To preview an edit, provide the previous
snapshot and the fields that changed. Create the experiment with the reviewed
snapshot in the `protocol` argument to `qsaria_create_experiment`. Its scientific tools use
the saved settings and the report context retains the snapshot. Experiments
without a protocol continue to use the normal training contracts.

## Choose validation for the question and fit budget

Compare example designs before choosing a protocol. The command prints the
core fit counts for one model and representation. Omit `--trials` to see
formulas in terms of the candidate count C.

```bash
qsaria-protocol strategies --trials 5
```

Pick the split family to match deployment. A random split estimates performance
when future compounds resemble the sampled chemistry. Scaffold splitting
keeps each Bemis–Murcko core together and tests transfer to held-out cores.
Check scaffold and class counts before committing to folds. A few large
scaffolds can dominate fold scores. Holdout also supports clustering by
chemical similarity. When future assays, laboratories or dates change,
a labeled external dataset from that setting tests a different source of error.

The preview counts **model fits per estimator and representation**. Here C is
the number of candidate hyperparameter configurations, R the number of repeats,
and K the number of folds. A fixed model has C = 1. These counts cover the
requested evaluation and any explicit final fit. Backend-specific selection
refits, ensemble members and outlier variants can add work on the non-nested
paths. Run a representative fit on your hardware to estimate its cost. A
fold on fewer rows and a final fit on all development rows can take different
amounts of time.

| Strategy | Core fit budget | When to use it |
| --- | --- | --- |
| `standard_qsar` or three-way `holdout` | C | Screen a model quickly. Select on validation rows and score the untouched test rows once. Standard uses one random 80/10/10 partition. |
| Two-way `holdout` | 1 | Evaluate one fixed configuration. There is no validation partition for tuning. |
| `repeated_holdout` | R × C | Show sensitivity to the split seed. A molecule can occur in several test partitions or none. A two-way split again requires C = 1. |
| `cross_validation` | K × R × C, plus one if `final_refit` is enabled | Every development row gets one out-of-fold prediction per repeat. If you use those folds to tune, reserve an independent test with `outer_test_size` to assess the selected procedure. Ordinary CV uses random folds. |
| `nested_cv` | outer folds × (inner folds × C + 1) | Estimate how the complete selection procedure transfers to an unseen fold. All tuning occurs inside each outer training partition. The one additional fit per outer fold refits its inner winner. |
| `full_train` | 1 | Fit fixed settings on all supplied rows after choosing a model. Evaluate the resulting predictor on independent labeled data. |

Use a training request for `full_train` or a two-way holdout, including repeated
two-way holdouts. These strategies have no development validation rows for ranking
benchmark candidates. Use a three-way holdout, cross-validation, or nested CV to
compare candidates.

For inexpensive screening, one fixed scaffold holdout costs one core fit.
Three repeated scaffold holdouts with fixed settings cost three. For a
selection-aware estimate with one LightGBM representation, three outer folds,
two inner folds and three candidates cost **21 fits**. Five outer folds, three
inner folds and five trials cost **80 fits**. Lowering the number of trials
reduces the number of settings compared. Fewer outer folds change the amount
of training data in each assessment. Freeze these choices before examining
outer scores.

Nested CV supports one target per run with LightGBM or scikit-learn and either
random or scaffold folds. Direct training and benchmark campaigns both default to **five search
trials per outer fold and representation** when tuning at least one parameter.
Set `tuning.n_trials` on a direct request or `nested_search_trials` on a
campaign to change this budget. With the default five outer and three inner
folds, the five-trial search costs **80 fits** per representation. An explicit
50-trial search costs **755 fits**. Disabling tuning or fixing every selected
parameter still evaluates that configuration on each inner fold (20 fits).
For a benchmark with three eligible representations, the 80-fit plan totals
240 fits. Use the request-aware preview to see the eligible representations
and total for a specific campaign.

To run nested scaffold validation on the solubility example, replace the value
of `validation` in `study.json` with the following object.

```json
{"kind": "nested_cv", "split_family": "scaffold", "n_outer_folds": 5, "n_inner_folds": 3, "seed": 42}
```

```bash
qsaria-protocol resolve study.json > snapshot.json
qsaria-protocol show snapshot.json --request model.json
qsaria-protocol bind snapshot.json model.json > training-request.json
```

Nested CV returns pooled outer-fold predictions, fold scores and a manifest
of split assignments and inner trials. Each outer row is scored once after
the inner winner is fixed. It produces an evaluation result. To deploy one
fixed configuration, budget one additional training fit on the development
data. A new search over that full development set costs its own inner folds
and candidate fits. If you choose among representations after seeing outer
scores, assess that choice on a fresh external set before reporting its
generalization performance.

## Train and compare scikit-learn models

A three-way holdout costs **C + 1 fits** per scikit-learn estimator. After
selecting on validation data, Qsaria refits on training and validation rows
before scoring the test set. Repeating the split R times costs R × (C + 1).
A two-way holdout and full training each use a fixed configuration. For
K-fold evaluation with scikit-learn, choose `nested_cv`. Ordinary
`cross_validation` is available for other supported backends.

Set the backend name to `sklearn` in the same `train_qsar_model` request used
above. Generated descriptors and fingerprints start from SMILES. To use
existing numeric columns, choose a precomputed representation. Standard training
searches five configurations for each tunable scikit-learn estimator by default
and evaluates all validation rows. Outlier, activity-cliff and applicability-domain
analysis are unavailable during scikit-learn training. Each fit learns
its imputation statistics on the fitting rows. SVM and regularized linear
models also learn their scaling there. The saved pipeline applies the same
transformations to new rows. For prediction or external evaluation, a
descriptor-only CSV is sufficient when it supplies every feature required by
the registered model or by every member of an ensemble.

| `backend.estimator` | Regression | Binary or multiclass classification |
| --- | --- | --- |
| `random_forest` | RandomForestRegressor | RandomForestClassifier |
| `svm` | SVR | SVC with class probabilities |
| `ridge` | Ridge, with penalty strength `alpha` | L2 LogisticRegression, with inverse penalty strength `C` |
| `dummy` | Predict the training mean | Predict from the training class proportions |

For a fixed Ridge model on solubility, use this `model.json` with the protocol
bind command above.

```json
{
  "backend": {"name": "sklearn", "estimator": "ridge", "alpha": 1.0, "clip_to_training_range": true},
  "representation": {"kind": "generated", "name": "rdkit_all"},
  "tuning": {"enabled": false}
}
```

### Limit descriptor extrapolation

The example opts into `clip_to_training_range` for Ridge. It defaults to
`false` and is also available for L2 logistic regression, SVR and SVC. Each fit
learns the minimum and maximum of each descriptor from its own training rows.
The pipeline fills in missing values, clips new values to those bounds, then
standardizes them. It saves the bounds with the estimator for future prediction.

This can limit extreme predictions when a molecular descriptor spans orders
of magnitude. It also maps distinct values beyond a boundary to the same
value. Check the `prediction_clipped_feature_count` column and the number of
affected molecules in the report. Choose this option before evaluating on
held-out molecules. If the decision follows an inspection of test errors, treat
the comparison as exploratory and confirm it on independent data.

### Evaluate a fixed ensemble on shared folds

For a nested comparison on the same scaffold folds, save this as `campaign.json`.
It requests one representation, two search trials for each tunable model and a
fixed dummy reference. On three outer and two inner folds, each tunable model
uses 15 fits and the dummy uses nine, for **69 fits total**. Fit counts measure
calls to fit an estimator. Tree building and SVC's internal probability
calibration affect runtime within a fit.

```json
{
  "backends": ["lightgbm", "sklearn"],
  "sklearn_estimators": ["random_forest", "svm", "ridge", "dummy"],
  "sklearn_clip_estimators": ["ridge"],
  "nested_ensemble_estimators": ["random_forest", "svm"],
  "include_candidate_variants": false,
  "nested_search_trials": 2
}
```

```bash
qsaria-protocol show snapshot.json --request campaign.json --benchmark
qsaria-protocol bind snapshot.json campaign.json --benchmark
```

Set `validation.n_outer_folds` and `validation.n_inner_folds` in the study
before resolving the snapshot. Including `sklearn` with no estimator list
compares random forest and SVM. Add `ridge` or `dummy` to include them.

Here `sklearn_clip_estimators` applies the bounds only to Ridge.
`nested_ensemble_estimators` requests an extra row in the benchmark for each
representation. Choose at least two distinct members from `sklearn_estimators`.
Qsaria matches the held-out rows and fold assignments, then averages the
predictions with equal weights. For classification, it averages probabilities
for each class and selects the most probable class. The ensemble reuses
the member predictions for **zero additional fits**. The report includes
per-fold scores, pooled scores, the member IDs and a prediction file. Omitting
both lists runs the individual models with their default preprocessing.

To deploy a consensus, train the selected members and persist each in the
catalog. Pass their returned IDs as `model_ids`, with the same `target` and
`task_type`, to `qsaria_ensemble_create_ensemble_from_catalog`. Regression
accepts `median` (default) or `mean`. Classification accepts `majority_vote`
(default) or `soft_vote`. Soft voting averages member probabilities by class
label and predicts the class with the highest average. To match the nested
ensemble, set `aggregation_strategy` to `mean` or `soft_vote` explicitly.
Evaluate the ensemble
on a labeled dataset to measure whether combining members improves prediction.

## Use a personal or lab practice

A practice can supply defaults for matching studies. For example, save this as
`practice.json` to document the lab's selection metric and tolerance.

```json
{
  "rule_id": "solubility-new-series",
  "level": "project",
  "scope": {"endpoint": "logS", "unit": "log10(mol/L)", "deployment": "new scaffolds"},
  "settings": {"metric": "mae", "tolerance": 0.5},
  "rationale": "Report error in assay units and the fraction within our operating tolerance."
}
```

```bash
qsaria-protocol practice save lab-practices.json practice.json
qsaria-protocol resolve study.json --practice lab-practices.json solubility-new-series
```

Only explicitly selected matching practices participate. One-run settings take
precedence over optional defaults. Conflicting required project rules raise an
error so the experimenter can resolve it. List and inspect stored practices
with `practice list` and `practice show`. Editing and forgetting require the
expected revision. A saved snapshot can be read after the practice changes.
When explicit choices supersede every setting in an optional practice, the
snapshot records it under `overridden_rules`. Its paper evidence is included
only if the experimenter also selects it explicitly.

## Explore a related paper

```bash
qsaria-protocol papers "aqueous solubility molecular descriptors" --limit 3
qsaria-protocol papers "DOI:10.1021/ci034243x"
```

Only an explicit search sends the query to Europe PMC. Results provide the
record link and either an abstract excerpt or bibliographic metadata. To adopt
a suggestion, copy the selected record into the protocol's `evidence` list and
add a `rationale` and `limitations`. For example, the original ESOL study
suggests a descriptor baseline and uses data related to the ESOL benchmark.
Check overlap before treating another dataset as independent. Re-resolve the
protocol and specify the candidate model in the ordinary training or benchmark
request. A citation documents the choice and does not start a fit.

## Read the scorecard

Regression reports use **bias = prediction − measurement**. A negative value
indicates systematic underprediction. With a tolerance, the scorecard reports
the fraction of scored predictions whose absolute errors meet it, including
values exactly on the boundary.

Binary classification adds Matthews correlation coefficient (MCC), average
precision alongside the positive-class prevalence when scores are available,
and Brier score when probabilities are available. Multiclass reports can
include MCC and log loss when probabilities cover all classes in their recorded
order. An undefined or unavailable metric is distinct from a measured zero.
When a test set contains no observations of a class, its recall is undefined.
Balanced accuracy averages recall over observed classes. Macro F1 includes
every class observed or predicted, so false positives for an unobserved class
contribute an F1 of zero.
Scaffold comparisons require enough distinct groups for the requested split.

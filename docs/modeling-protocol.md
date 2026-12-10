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
split policy preserves. The preview displays the split seed, and the run's
split metadata records it as `random_state`. Reproducing row assignments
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
task types must agree. LightGBM tuning uses the selected metric across the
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

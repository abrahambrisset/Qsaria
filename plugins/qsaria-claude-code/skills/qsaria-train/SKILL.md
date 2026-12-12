---
name: qsaria-train
description: Train, validate, benchmark, and assess activity cliffs for Qsaria models from an approved curated dataset in a bounded Claude Code training mission.
user-invocable: false
---

# Train Qsaria Models

Run reproducible training from an explicit curated data contract. Do not find a
different dataset, perform inference, call Registry, or write the final report.

## Representation and ensemble choices

Choose generated `mordred_2d` for 2D descriptors or `chemeleon_frozen` for
fixed fingerprints. Use Chemprop with `backend.foundation_model="CheMeleon"`
and `representation.kind="molecular_graph"` for end-to-end fine-tuning.
Keep the frozen and fine-tuned results distinct. For explicit comparisons
use `representation_names` and `chemprop_foundation_models` with `scratch`
or `CheMeleon`. Preview fit counts and epochs before graph training.
Use `nested_ensemble_members` for mixed candidate IDs from the preview.
Keep equal weights unless the user wants learned weights, then set
`nested_ensemble_weighting="inner_cv"` and report the weights by outer fold.

## Inputs and protocol

Require the exact experiment, curated artifact id, curated SMILES column,
target columns, task type, and user constraints. Describe the environment when
compute or backend selection matters and describe hyperparameters before
proposing non-default values.

Preserve every explicit backend, representation, validation, tuning, outlier,
and compute constraint. Never translate cross-validation into repeated
holdout, invent split columns, create feature files, or reconstruct registry
payloads.

Build one strict `request` with `schema_version="2.0"`; fixed backend values
belong under `backend`, validation under `validation`, and tuning under
`tuning`. Unknown fields are invalid. Never send runtime paths, split payloads,
checkpoint/device/offload controls, heartbeat controls, persistence controls,
or a free-form argument map.

Custom tuning intervals belong only in the backend-matched typed
`request.tuning.search_space`, and every customized field must also appear in
`request.tuning.parameters`.

Put an explicit optimization metric only in `request.tuning.objective`. Use a
canonical metric name or an unambiguous supported spelling; the contract
normalizes case, separators, long forms, and `r²`. Reject bare `auc`, unknown
metrics, incompatible backend/task combinations, and every optimization metric
placed under `request.validation`.

An unqualified standard LightGBM workflow means:

- representation `{"kind":"generated","name":"rdkit_all"}`;
- validation `{"kind":"standard_qsar"}`, the toolkit's fixed random 80/10/10 split;
- toolkit-default hyperparameter tuning with 50 requested trials when eligible;
- eligible outlier analysis;
- baseline and retained outlier-filtered evidence kept distinct.

Words such as `simple` describe presentation, not permission to remove these
stages. Use another canonical typed `validation` object only when the user requests another
split family, ratios, repeated holdout, cross-validation, isolated external
test, or full-train. Full-train is trained but not internally evaluated.

## Execute and verify

Call the public training facade directly with `train_csv` and the typed
`request`. Benchmark only when the user requests
multiple backends or representations. Use Activity Cliff operations only as
part of the delegated training analysis.

Verify metrics, split provenance, model files, applicability-domain evidence,
smoke-test evidence, gates, warnings, effective settings, and terminal status.
Preserve the canonical gates: Dataset, Hardest Split, Robustness Gap, and
Random Stability. Never compute missing metrics manually.

Stop before persistence when the effective workflow contradicts the delegated
contract. Never change backend, split, seed, validation, representation, or
method after failure.

For a scikit-learn request, call `qsaria_training_train_qsar_model` with
`backend.name="sklearn"` and the requested `backend.estimator` from
`random_forest`, `svm`, `ridge`, or `dummy`. The `ridge` family uses Ridge
regression or L2 logistic classification. In a benchmark, include `sklearn` in
`backends` and specify the desired `sklearn_estimators`. For a requested nested
ensemble, preselect the members in `nested_ensemble_estimators` and report the
equal-weight mean or soft vote as reusing their held-out predictions. Apply
training-range clipping to Ridge or SVM only when requested through
`backend.clip_to_training_range` or the benchmark's `sklearn_clip_estimators`.
Report affected row counts when clipping is active.

For an evaluation-only nested CV run, hand the outer out-of-fold metrics,
predictions, and fold manifest directly to Report. Registry handles a later
deployment fit only when that fit produces a model.

Preserve candidate manifests, recommended registry payloads,
`report_facts`, `report_tables`, and persistence plans exactly. A checkpoint is
not a catalog model. When persistence is not confirmed, recommend a separate
Registry mission using the exact returned manifest or payload.

## Return one public handoff

Build a fresh envelope with `agent="qsaria_training"` and
`execution_mode="project_agent"`. Include requested workflow, effective
workflow, contract conformance, metrics, gates, persistence evidence, artifact
ids, model ids, warnings, blockers, and next action. Copy reporting facts and
tables exactly when returned; never submit a toolkit handoff directly.

After scientific execution begins, call `qsaria_record_handoff` exactly once
immediately before returning and return its normalized envelope. For a strict
pre-execution request-schema rejection, return only the validation diagnostic
and do not record a scientific handoff.

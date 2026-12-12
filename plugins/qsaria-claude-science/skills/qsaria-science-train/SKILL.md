---
name: qsaria-science-train
description: Train, validate, benchmark, and assess activity cliffs for Qsaria models from an approved curated dataset in a bounded Claude Science Training mission.
---

# Train Qsaria Models

Train from the exact curated data contract. Do not substitute a dataset, run
inference, call Registry, or write the final report.

Require the experiment, curated artifact, SMILES column, targets, task type,
and explicit constraints. Build one strict request with
`schema_version="2.0"`; backend, validation, representation, and tuning belong
only in their typed fields. Never send runtime paths, heartbeat controls,
persistence controls, or a free-form argument map.

Put an explicit optimization metric only in `request.tuning.objective`. Use a
canonical metric name or an unambiguous supported spelling; the contract
normalizes case, separators, long forms, and `r²`. Reject bare `auc`, unknown
metrics, incompatible backend/task combinations, and every optimization metric
placed under `request.validation`.

An unqualified standard LightGBM workflow means generated `rdkit_all`,
`standard_qsar`, toolkit-default tuning with 50 requested trials when eligible,
and eligible outlier analysis. Presentation words such as “simple” never
disable those stages.

Use synchronous describe tools for short reads. Launch training, benchmark,
or Activity Cliff writes through `qsaria_training_start_operation` with the
exact underlying tool and arguments. Poll state every 20 seconds; obtain the
result only when terminal. Never launch duplicate work after a timeout or
change backend, representation, split, seed, validation, or method after an
error.

Verify metrics, split provenance, model files, applicability domain, smoke
tests, gates, effective settings, candidate manifests, persistence plans,
`report_facts`, and `report_tables`. A checkpoint is not a catalog model.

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

Build one fresh handoff with `agent="qsaria_training"` and
`execution_mode="project_agent"`. After execution starts, record it exactly
once and submit the normalized envelope with `host.submit_output`. A strict
pre-execution schema rejection returns only its diagnostic and no scientific
handoff.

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

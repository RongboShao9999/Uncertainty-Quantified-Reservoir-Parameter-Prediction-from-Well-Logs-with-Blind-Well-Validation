# Reviewer experiments: reproducible run protocol

This document records the reviewer-revision design and its inferential limits. Executable, portable PowerShell commands are in [docs/FORMAL_REPRODUCTION.md](docs/FORMAL_REPRODUCTION.md), and the complete candidate grids are in [docs/MODEL_CONFIGURATIONS.md](docs/MODEL_CONFIGURATIONS.md). Historical local artifacts now include five `complete.json` files and summary directories for each of the five main matrices and the active-learning matrix; that file-presence observation is not a substitute for independent hash/provenance verification. Previously inspected field wells do not become prospectively unseen through nested evaluation.

The historical local coordinator imposed an external provenance gate: outer folds 0–4, prepared-source identity, per-fold source and well roles, synthetic flag, and code hash were checked before formal summary or core export. The standalone public package does not include that private coordinator. Therefore, its direct `summarize` command alone does not reproduce every historical acceptance condition. Consult archived private manifests before citing a historical result.

Do not upload private logs, the verified well map, depth-wise predictions, checkpoints, or field-well figures to a public release. Use a new versioned output directory for any subsequent run.

## Frozen comparison design

- Five outer whole-well folds, three internal whole-well folds, seed 20261111; a separate 20% subset of outer development wells calibrates intervals. Each well's depths, windows and core samples retain the same outer role.
- Nine fitted methods: MLP, RF, XGBoost, LSTM, Bi-LSTM, MC Dropout, BNN, Deep Ensemble (five members), CQR. All use the same center samples in single-point and 15-depth-window conditions. Six declared candidates, two tuning seeds, five final seeds, up to 500 unique labeled training centers per fit. Internal selection uses equal-well standardized error.
- MC/BNN caches also generate simple fusion, M5 and three M5 ablations. The M5 weight is selected internally from 0, 0.25, 0.5, 0.75, 1. At weight 1, the BNN mean and epistemic variance still contribute.
- Calibration wells determine interval scaling only. Raw and calibrated intervals at 80%, 90% and 95% coverage are scored before and after physical clipping; PHIF, SW and VSH use fraction bounds 0–1. PERM trains in log10(mD), with both log10(mD) and mD reports.
- The active-learning budget counts unique `(well, depth)` annotation units. Initial budget 100; cumulative requested budgets 100, 125, 200, 500; random, uncertainty/consistency mixed, and diversity policies use the same initial pool. Labels are queried only from outer-training wells. The threshold is fixed using initially acquired labels and internal validation. Unreached thresholds are recorded without extrapolation.
- The field geological comparison uses label-blind well-level formation composition and five groups. Its random comparator uses the same 163-well geology cohort. There are no well coordinates, so neither a location map nor a spatial-distance claim is supported.
- Core samples were confirmed by the user as unused in interpretation-label calibration. Core porosity and water saturation are source percentages; horizontal permeability is mD; depths use the same metre datum. Primary nearest-center tolerance is 0.25 m, with 0.125 m and 0.5 m sensitivity. Measurement pressure/temperature, total versus effective porosity, recovered versus in-situ saturation and support-scale differences remain unresolved.

The current field training table stores `POR`, `SW` and `PERM` as the targets used here (`POR` is named `PHIF` in model outputs). Its upstream interpretation equations, input-curve dependencies and any earlier core correction procedure are not documented in the supplied files. The user has specifically confirmed that the supplied independent core samples were not used for correction; that statement does not establish how the training labels were originally produced. The geologic interpretation conclusion workbook is a separate interpreted product, not an independent property reference. The core table is used only after held-out predictions exist.

The BNN uses a two-hidden-layer mean-field Gaussian variational regressor (`models.bayesian.BayesianRegressor`) with a standard-normal prior, heteroscedastic mean/log-variance head and objective `masked heteroscedastic NLL + KL / training sample count`. Six fixed candidates vary hidden width 16/32/64 and learning rate 0.003/0.001; Adam uses weight decay 0. The shared neural trainer uses batches of 64, gradient-norm clip 5, at most 100 epochs and patience 12 on internal-validation loss. Internal BNN validation averages three stochastic draws. Final refits use the internally selected median epoch count without an external early-stop check. Predictive MC/BNN uncertainty uses 50 stochastic draws in formal mode. Parameter counts, actual epochs, train/inference times and peak CUDA memory are saved per fit; no equality of BNN and recurrent-model capacity is assumed.

## Data flow

```mermaid
flowchart LR
    A[Raw logs and verified well map] --> B[Source audit and units]
    B --> C[Whole-well outer folds]
    C --> D[Training wells]
    C --> E[Separate calibration wells]
    C --> F[Outer test wells]
    D --> G[Three inner folds: preprocessing and model selection]
    G --> H[Fixed final refit and fusion/diagnostic rules]
    E --> I[Interval calibration]
    H --> J[Frozen run lock]
    I --> J
    J --> K[Outer prediction caches]
    F --> K
    K --> L[Point, interval and risk tables]
    K --> M[Independent core and geological analyses]
    D --> N[Unique-unit active learning]
    N --> O[Frozen active-learning lock and outer caches]
```

`locked_run.json` is written before outer-test labels enter the evaluator. A successful file write or a single finished fold is not a complete matrix. Each fold's `complete.json` records SHA-256 hashes of the declared artifacts. A summary checks all declared folds and their expected prediction files. Existing output directories with different code, source, roles or configuration identities are rejected; use a new versioned directory after a protocol change.

## Commands and acceptance

See [the formal reproduction protocol](docs/FORMAL_REPRODUCTION.md) for installation, synthetic verification, SPWLA and forward-modelled matrices, and authorised field, geological, and active-learning runs. The documented commands explicitly pass data roots and maps rather than relying on workstation-specific defaults. `--folds 0` runs only one predeclared fold for a pipeline check and cannot produce a complete five-fold summary. The data sources are read-only. `environment.json`, `split_manifest.json`, `well_roles.csv`, `preprocessing_fit_scope.json`, `inner_search_results.csv`, `weight_scan.csv`, `costs.csv`, `normalization_ranges.json`, `locked_run.json`, and prediction/checkpoint hashes document each completed run. Outputs containing private well identifiers remain local.

## Scale and interpretation

The five-fold main matrix requires 3,240 internal adapter fits plus 450 final adapter fits per dataset/cohort before member and quantile submodels are counted. Five planned cohorts imply 18,450 adapter fits in total, plus separate active-learning runs. Development-only timing pilots are not formal training-cost or performance evidence. Full training and reporting may take hours or longer; completion is determined by hashes and all declared folds, not by elapsed time.

In the results, `±` must always name its unit: seed SD, well SD, or well-bootstrap interval. The bootstrap treats wells as independent units; within-well ranking intervals use contiguous depth blocks. Pointwise conformal calibration does not itself establish a distribution-free coverage guarantee for a new well. Cross-domain transfer is not claimed by separately fitting and testing the three datasets.

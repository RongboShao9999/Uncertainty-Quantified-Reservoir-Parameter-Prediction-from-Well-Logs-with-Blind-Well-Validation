# Uncertainty-Quantified Reservoir-Parameter Prediction from Well Logs

This candidate release provides source code, configuration files, tests, and a documented protocol for uncertainty-quantified reservoir-parameter prediction from well logs. Source data and rendered figures are not cleared for redistribution and are excluded from the default GitHub candidate tree.

The formal reviewer-revision commands are in [the reproduction protocol](docs/FORMAL_REPRODUCTION.md); the complete configuration and search spaces are in [the model-configuration record](docs/MODEL_CONFIGURATIONS.md). Before publication, complete the [GitHub release checklist](docs/GITHUB_RELEASE_CHECKLIST.md).

## Confidentiality notice

Field well-log data, well identifiers, raw interpretations, trained weights, depth-wise predictions, and field-well figures are confidential. Do not upload them to a public repository. Field-related code is retained for methodological transparency and can be executed only by authorised users with local access to the private data.

The `dataset/`, `private_dataset/`, `figures/`, `figure/`, and `outputs/` directories are ignored in the candidate release. Common tabular-data and image extensions are also ignored. SPWLA and forward-modelled data may be supplied locally only under their applicable rights and citation terms. A rendered figure is not automatically safe to publish merely because its underlying data are absent.

## Repository layout

```text
well_log_uncertainty_inversion_release/
├── configs/                 # Experiment, training, and transfer configurations
├── dataset/                 # Local input data; ignored pending rights review
├── figures/                 # Local rendered figures; ignored pending review
├── docs/                    # Formal run, model-configuration, release guides
├── src/bnn_inversion/       # Package: data, models, training, uncertainty, results
├── tests/                   # Unit and data-contract tests
├── tools/                   # Experiment orchestration and plotting scripts
├── pyproject.toml           # Dependencies and package metadata
└── README.md                # This document
```

## Installation

Python 3.10 or later is required; Python 3.11 is recommended. Run the following commands from the repository root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m pip install xgboost
```

Core dependencies include PyTorch, NumPy, Pandas, scikit-learn, SciPy, PyYAML, Matplotlib, and Joblib. XGBoost is an additional dependency of the formal model comparison. Formal reviewer runs request CUDA; the synthetic pipeline check can run on CPU.

## Data organisation and processing

The local `dataset/` directory may contain SPWLA and forward-modelled files when the user has lawful access. It is ignored by Git pending a redistribution review. The private field dataset is not part of this release.

| Dataset | Location | Input logs | Prediction targets | Processing convention |
|---|---|---|---|---|
| Field | Authorised private location | GR, CAL, SP, AC, CNL, DEN, RT | PHIF, SW, PERM | Confidential; PERM is modelled in `log10` space |
| SPWLA | Local `dataset/train.csv` | CALI, DEN, GR, NEU, RDEP, RMED | PHIF, SW, VSH | RDEP and RMED are log-transformed; well-wise split |
| Forward-modelled | Local `dataset/forward_dataset/*.csv` | Configured well-log curves | PHIF, SW, VSH | Used for idealised generalisation evaluation |

PHIF, SW, and VSH are represented as fractions in `[0, 1]`. Positive resistivity variables are log-transformed during preprocessing. The data audit checks schema, missingness, units, and physical ranges. The preprocessor is fitted on training data only and reused for validation, testing, and transfer evaluation.

The SPWLA and forward YAML configurations expect local files under `dataset/`. Legacy field YAML files use the relative placeholder `private_dataset/`; authorised users must set `data.root` to their own local source directory. The formal reviewer CLI likewise requires an explicit well-map path for field preparation, and an explicit geology-counts path for grouped field preparation. No private-data path is embedded in the published defaults.

Run data audits:

```powershell
.\.venv\Scripts\python.exe -m bnn_inversion.cli audit --config configs/spwla.yaml
.\.venv\Scripts\python.exe -m bnn_inversion.cli audit --config configs/forward.yaml
```

## Formal reviewer-revision workflow

The formal comparison uses `configs/reviewer_revision.json`, not the legacy YAML files. It declares five outer well-level folds, three inner folds, five final seeds, six candidates per method, 100 maximum epochs, patience 12, and 50 stochastic draws. Its executable PowerShell commands, including synthetic smoke, public-data matrices, authorised field matrices, geological grouping, and active learning, are given in [docs/FORMAL_REPRODUCTION.md](docs/FORMAL_REPRODUCTION.md). The independent external blind-well workflow remains paused and is not represented as a completed formal result.

## Legacy YAML workflow (separate from the formal matrix)

### Single training run

```powershell
.\.venv\Scripts\python.exe -m bnn_inversion.cli train --config configs/spwla.yaml
.\.venv\Scripts\python.exe -m bnn_inversion.cli train --config configs/forward.yaml
```

The older `configs/fast.yaml` targets field data under the local `private_dataset/` placeholder; it is not a public synthetic smoke test. Use the reviewer-pipeline `smoke` command in the formal reproduction guide for a data-free check.

### Main experiment matrix

```powershell
.\.venv\Scripts\python.exe -m bnn_inversion.cli run-matrix --config configs/spwla.yaml
```

For a smaller debugging run, use options such as `--methods M1,M5,M9` and `--seeds 0,1`.

### Earlier workflow and supplementary experiments

```powershell
# Preview the workflow without starting training
.\.venv\Scripts\python.exe tools\run_all_experiments.py --fast --dry-run

# Run supplementary uncertainty ablation, risk identification, and calibration experiments
.\.venv\Scripts\python.exe tools\run_supplementary_experiments.py --dry-run
.\.venv\Scripts\python.exe tools\run_supplementary_experiments.py --sections summary
```

These tools belong to the older YAML-driven workflow. Their configuration and output should not be conflated with the JSON-driven reviewer-revision matrices.

### Plotting

```powershell
.\.venv\Scripts\python.exe tools\plot_uncertainty_supplementary_results.py
.\.venv\Scripts\python.exe tools\plot_three_dataset_composite_logs.py --scale 1000
```

Do not publish field plotting outputs without a separate confidentiality review. The local `figures/` directory is excluded by default; this includes both field and non-field PDFs until their rights and metadata have been checked.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The test suite covers data adapters, audits, preprocessing, well-based splits, sequence windows, model behaviour, uncertainty fusion, metrics, experiment orchestration, and plotting-data contracts.
The historical real-data contract test is skipped unless `BNN_PRIVATE_DATA_ROOT` is explicitly set by an authorised user. Routine public tests neither require nor open private data.

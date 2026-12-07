# Reproduction protocol for the reviewer experiments

This document describes the **reviewer-revision pipeline** implemented by
`tools/run_reviewer_experiments.py`. It is distinct from the earlier
`bnn_inversion.cli` YAML-driven experiments. All commands below assume
PowerShell and the prospective repository root as the working directory.
Running `prepare`, `run`, or `active-run` creates local artifacts; the
synthetic commands do not constitute empirical validation.

## 1. Environment and source identity

```powershell
py -3.11 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install --upgrade pip
& $py -m pip install -e '.[test]'
& $py -m pip install xgboost
& $py -m json.tool configs/reviewer_revision.json > $null
& $py tools/run_reviewer_experiments.py --help
& $py -m pip freeze > .venv/environment_freeze.txt
```

`xgboost` is required by the declared XGBoost candidate but is not currently
listed in `pyproject.toml`. Record its installed version and the PyTorch/CUDA
versions before interpreting computational-cost comparisons. Do not commit
`.venv/environment_freeze.txt` until it has been checked for local paths;
the virtual environment is excluded from the candidate release.

The historical five-fold reviewer artifacts were produced from a frozen
source snapshot identified by SHA-256
`36a9a29153d3cb5b5598f138f03b3662a5650f9bdc5ba8a5ebf579b5edea7252`.
The current checkout may have changed after that snapshot. A new run using
this checkout must use a **new output directory** and must not be described
as an identical rerun of the historical artifacts unless its code, inputs,
split manifest, and configuration hashes are independently matched.

## 2. Synthetic pipeline check

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py tools/run_reviewer_experiments.py smoke --output outputs/synthetic_smoke --device cpu
& $py tools/run_reviewer_experiments.py summarize --runs outputs/synthetic_smoke/runs
& $py tools/run_reviewer_experiments.py active-smoke --output outputs/synthetic_active_smoke --device cpu
& $py tools/run_reviewer_experiments.py active-summarize --runs outputs/synthetic_active_smoke/runs
```

The smoke commands intentionally use one seed and reduced fit bounds. Label
their results **synthetic smoke only**; they are not estimates of field-well
accuracy, uncertainty calibration, or annotation savings.

## 3. Data contracts and role separation

`prepare` accepts `synthetic`, `field`, `spwla`, or `forward`. For SPWLA,
`--data-root` must contain `train.csv`; for the forward dataset it must
contain `forward_dataset/*.csv`. The private field root must contain
`区块4(筛选).csv`, and `--well-map` must point to a verified bijective mapping
with `WELLNUM` and `wellid` columns. Geological comparisons additionally
require a local formation-count table passed through `--geology-counts`.
These source files are not distributed by this repository.

Whole wells—not individual depths or overlapping windows—are assigned to
five outer folds. Each outer development set contains a separate calibration
subset; the remaining development wells enter three inner well-level folds
for candidate and fusion-weight selection. Feature imputation, winsorisation,
and scaling are fitted on the corresponding training wells only. The outer
test labels are not used in selection or calibration. The `locked_run.json`
record is written before outer-test prediction and scoring. A completed
inner fold or a single outer fold is not a completed five-fold experiment.

## 4. Public-data matrices, subject to redistribution rights

Place lawfully obtained source files under `dataset/` locally. The directory
is ignored by Git until the data owner authorises a specific redistribution
license. The commands below run the complete five-fold protocol for each
dataset; they do not use the older YAML training configuration.

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$tool = 'tools/run_reviewer_experiments.py'
$config = 'configs/reviewer_revision.json'
& $py $tool prepare --dataset spwla --data-root dataset --output outputs/prepared_spwla --window-size 15 --max-gap 1
& $py $tool run --prepared outputs/prepared_spwla --output outputs/formal_spwla --config $config
& $py $tool summarize --runs outputs/formal_spwla
& $py $tool prepare --dataset forward --data-root dataset --output outputs/prepared_forward --window-size 15 --max-gap 1
& $py $tool run --prepared outputs/prepared_forward --output outputs/formal_forward --config $config
& $py $tool summarize --runs outputs/formal_forward
```

Run each command to completion and inspect `$LASTEXITCODE` before continuing.
If a source, configuration, or code version changes, choose fresh versioned
`outputs/` directories; the artifact identities are designed to reject an
incompatible in-place resume.

## 5. Authorised private field matrices

This block is for a local, authorised workstation only. It prompts for paths
so that private locations are not embedded in public documentation. The
field root, verified map, and geological counts must be prepared and audited
separately. Do not enter a blind-test source here: the field matrices below
use the declared development cohort and are **not** an independent external
blind-well test.

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$tool = 'tools/run_reviewer_experiments.py'
$config = 'configs/reviewer_revision.json'
$fieldRoot = Read-Host 'Private field directory containing 区块4(筛选).csv'
$wellMap = Read-Host 'Verified WELLNUM-to-wellid CSV'
$geologyCounts = Read-Host 'Formation-count-by-well CSV'
foreach ($path in @($fieldRoot, $wellMap, $geologyCounts)) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Missing input: $path" }
}
$prepared = 'outputs/prepared_field'
$random = 'outputs/prepared_field_geology_random'
$grouped = 'outputs/prepared_field_geology_grouped'
& $py $tool prepare --dataset field --data-root $fieldRoot --well-map $wellMap --output $prepared --window-size 15 --max-gap 1
if ($LASTEXITCODE -ne 0) { throw 'Field preparation failed' }
& $py $tool prepare --dataset field --data-root $fieldRoot --well-map $wellMap --geology-mode random --geology-counts $geologyCounts --output $random --window-size 15 --max-gap 1
if ($LASTEXITCODE -ne 0) { throw 'Random-geology preparation failed' }
& $py $tool prepare --dataset field --data-root $fieldRoot --well-map $wellMap --geology-mode grouped --geology-counts $geologyCounts --output $grouped --window-size 15 --max-gap 1
if ($LASTEXITCODE -ne 0) { throw 'Grouped-geology preparation failed' }
& $py $tool run --prepared $prepared --output outputs/formal_field --config $config
if ($LASTEXITCODE -ne 0) { throw 'Field matrix failed' }
& $py $tool summarize --runs outputs/formal_field
if ($LASTEXITCODE -ne 0) { throw 'Field summary failed' }
& $py $tool run --prepared $random --output outputs/formal_field_geology_random --config $config
if ($LASTEXITCODE -ne 0) { throw 'Random-geology matrix failed' }
& $py $tool summarize --runs outputs/formal_field_geology_random
if ($LASTEXITCODE -ne 0) { throw 'Random-geology summary failed' }
& $py $tool run --prepared $grouped --output outputs/formal_field_geology_grouped --config $config
if ($LASTEXITCODE -ne 0) { throw 'Grouped-geology matrix failed' }
& $py $tool summarize --runs outputs/formal_field_geology_grouped
if ($LASTEXITCODE -ne 0) { throw 'Grouped-geology summary failed' }
& $py $tool active-run --prepared $prepared --output outputs/formal_field_active --config $config
if ($LASTEXITCODE -ne 0) { throw 'Active-learning matrix failed' }
& $py $tool active-summarize --runs outputs/formal_field_active
if ($LASTEXITCODE -ne 0) { throw 'Active-learning summary failed' }
```

The geological random and grouped runs must use the same eligible geology
cohort; `geology-mode random` first restricts to wells with geological
metadata and then randomises well-level folds. This comparison is based on
formation composition, not geographic distance. No well-coordinate map or
spatial generalisation claim follows from these data.

The active-learning controller counts unique `(wellid, depth)` annotation
units and queries only development wells. Its cumulative budgets are 100,
125, 200, and 500 labels, with random, mixed, and diversity acquisition
strategies. It uses the same outer well roles as the field preparation.

## 6. Independent core comparison on the private development workstation

The existing core-export command is held in the enclosing development
repository, not in this candidate public package. After the field matrix
and its provenance gate pass, an authorised user working in the current
nested development layout can run:

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$coreCsv = Read-Host 'Private independent-core CSV'
if (-not (Test-Path -LiteralPath $coreCsv)) { throw 'Core CSV not found' }
if (-not (Test-Path -LiteralPath '..\tools\export_independent_core.py')) {
    throw 'The private development-repository core exporter is unavailable'
}
& $py ..\tools\export_independent_core.py `
  --runs outputs/formal_field `
  --core $coreCsv `
  --output outputs/core_field
if ($LASTEXITCODE -ne 0) { throw 'Independent-core export failed' }
```

This command is not portable to a standalone public clone, and its output
remains private. The source core measurements were reported by the data
owner as unused in label calibration, but the upstream equations and
correction history for interpreted PHIF, SW, and PERM labels remain
undocumented. A successful core export does not resolve that provenance gap.

## 7. Acceptance and interpretation

For every matrix, require outer folds `fold_0` through `fold_4`, each with
`complete.json` and its declared SHA-256 artifacts, followed by a successful
summary. Retain `matrix_manifest.json`, `identity.json`, the prepared
`split_manifest.json`, per-fold `well_roles.csv`, `inner_search_results.csv`,
`weight_scan.csv`, `locked_run.json`, `costs.csv`, and prediction-file hashes.
An exit code alone does not establish provenance. The original private
orchestrator applied an additional source-and-role gate that is not part of
the standalone public package; reproducing its historical evidence requires
the frozen source snapshot and those private manifests.

No core-derived numerical claims should be inferred from a successful model
run alone. Core validation additionally requires its paired export and
independent review of depth matching, units, and correction provenance.

The external blind-well workflow is intentionally omitted here because it
is paused and its agreed final holdout has not been accepted. Five-fold
nested re-evaluation of previously inspected wells is useful but does not
retroactively make those wells prospectively unseen. Separate training and
testing within each dataset is also not a cross-domain transfer experiment.

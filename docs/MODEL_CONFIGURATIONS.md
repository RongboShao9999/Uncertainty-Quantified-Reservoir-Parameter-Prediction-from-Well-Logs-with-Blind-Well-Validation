# Model configurations and hyperparameter provenance

The repository contains two experiment families that must not be merged in
methods reporting. The reviewer-revision experiments use
[`configs/reviewer_revision.json`](../configs/reviewer_revision.json) and the
`bnn_inversion.review_revision` runner. Earlier experiments use YAML files
through `bnn_inversion.cli`. A YAML value is not evidence that it was used in
the reviewer-revision matrices.

## Inspect and select a configuration

Run from the repository root in PowerShell:

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m json.tool configs/reviewer_revision.json
Get-FileHash -Algorithm SHA256 configs/reviewer_revision.json
& $py tools/run_reviewer_experiments.py run --help
```

The formal model-configuration instruction is
`--config configs/reviewer_revision.json` on `run` or `active-run`. Do not
modify this file to make a run shorter while retaining the label *formal*;
the runner rejects reduced bounds unless the run is explicitly marked
`smoke`. For a new scientific protocol, create a newly named configuration
and output directory, record its hash, and describe it as a new analysis.

## Frozen reviewer-revision settings

| Setting | Formal value | Implementation source |
|---|---:|---|
| Outer/inner splits | Five whole-well outer folds; three whole-well inner folds | `review_revision/protocol.py` |
| Split seed | `20261111` | `reviewer_revision.json` |
| Calibration role | 20% of outer development wells, separate from inner tuning | `review_revision/protocol.py` |
| Inputs | Single centre depth and a 15-depth window | `reviewer_revision.json`; `review_revision/runner.py` |
| Maximum adjacent-depth gap | 1.0 m | `prepare --max-gap`; `review_revision/data.py` |
| Point and UQ methods | MLP, RF, XGBoost, LSTM, Bi-LSTM, MC Dropout, BNN, five-member deep ensemble, CQR | `reviewer_revision.json` |
| Candidate budget | Six fixed candidates per method/input | `review_revision/models.py` |
| Inner tuning/final seeds | `[0, 1]` / `[0, 1, 2, 3, 4]` | `reviewer_revision.json` |
| Training budget | Up to 500 unique labelled centre units per fit | `reviewer_revision.json`; `review_revision/runner.py` |
| Neural fit | At most 100 epochs; patience 12; Adam; batch size 64; gradient-norm clip 5 | `reviewer_revision.json`; `review_revision/models.py` |
| Validation sampling limit | 5,000 centre units | `reviewer_revision.json` |
| Predictive draws | 50 for MC Dropout and BNN | `reviewer_revision.json`; `review_revision/models.py` |
| Requested coverage | 80%, 90%, 95% | `reviewer_revision.json` |
| Device | CUDA | `reviewer_revision.json` |
| Active-learning labels | Cumulative 100, 125, 200, 500 unique `(wellid, depth)` units | `review_revision/active.py` formal defaults |
| Bootstrap repeats | 500 in the configured report | `reviewer_revision.json` |

For each outer fold and each input representation, the inner search fits all
six candidates over three inner folds and two tuning seeds. It selects the
lowest mean equal-well, target-standardised validation MAE. The final neural
refit uses the rounded median best epoch from the selected inner fits; it
does not run early stopping against the outer test wells. Thus there is **no
single selected hidden width, recurrent-layer count, or dropout rate** for
all folds and datasets. The selected candidate and fixed epoch are stored in
the per-fold `locked_run.json` and `inner_search_results.csv` artifacts.

The preparation command, rather than the JSON `run` command, constructs the
windows. Pass `--window-size 15 --max-gap 1` during `prepare` as shown in
the reproduction guide. Likewise, the JSON key `active_learning_budgets`
does not override `review_revision/active.py`'s formal `budgets` list; the
effective values above are its built-in defaults. These duplicated JSON
fields are descriptive rather than independent configuration controls.

## Declared search grids

The exact ordered candidate lists are defined by
[`review_revision/models.py`](../src/bnn_inversion/review_revision/models.py).
Each row below is evaluated in the displayed order; `candidate_index` is
zero-based.

| Method | Six declared `(candidate_index: parameters)` |
|---|---|
| RF | `0: (80 trees, depth 8, leaf 2)`; `1: (120, 10, 2)`; `2: (160, 12, 2)`; `3: (100, 6, 4)`; `4: (160, 10, 4)`; `5: (200, 12, 3)` |
| XGBoost | `0: (80 trees, depth 2, LR .05, L2 2)`; `1: (120, 3, .05, 2)`; `2: (160, 3, .04, 4)`; `3: (100, 2, .08, 4)`; `4: (160, 4, .03, 8)`; `5: (200, 3, .03, 8)`; all use row/column subsampling 0.85 |
| CQR | `0: (50 trees, depth 2, LR .07, leaf 3)`; `1: (80, 2, .05, 3)`; `2: (100, 3, .05, 3)`; `3: (70, 2, .10, 5)`; `4: (120, 2, .04, 5)`; `5: (120, 3, .04, 5)`; seven fitted quantiles per target |
| BNN | Width/LR pairs: `(16, .003)`, `(32, .003)`, `(64, .003)`, `(16, .001)`, `(32, .001)`, `(64, .001)`; weight decay 0 |
| MLP | Width/dropout/LR: `(32, 0, .003)`, `(64, 0, .003)`, `(32, .1, .003)`, `(64, .1, .003)`, `(32, .1, .001)`, `(64, .1, .001)`; weight decay `1e-4` |
| LSTM, Bi-LSTM, MC Dropout, deep ensemble | Width/layers/dropout/LR: `(16, 1, .1, .003)`, `(32, 1, .1, .003)`, `(32, 2, .1, .003)`, `(16, 2, .2, .001)`, `(32, 2, .2, .001)`, `(64, 1, .2, .001)`; weight decay `1e-4` |

RF uses two worker threads. XGBoost uses two worker threads, squared-error
regression, and the stated L2 penalty. CQR uses scikit-learn quantile
gradient boosting; its seven fitted quantiles are 0.025, 0.05, 0.10, 0.50,
0.90, 0.95, and 0.975. The deep ensemble contains five independently seeded
members. The MLP has two hidden linear layers with SiLU activations. The
recurrent models read the centre hidden state of the input window; Bi-LSTM,
MC Dropout, and ensemble members are bidirectional. MC Dropout and the
ensemble use a heteroscedastic mean/log-variance head.

The BNN is a two-hidden-layer mean-field Gaussian variational regressor with
a standard-normal prior. It minimises masked heteroscedastic negative
log-likelihood plus `KL / number_of_training_samples`. Internal validation
averages three stochastic draws. Prediction uses 50 draws and separates
epistemic variance of predictive means from mean aleatoric variance.
The fusion weight is selected on inner validation predictions from
`{0, 0.25, 0.5, 0.75, 1}`. The exact selected weight and component ablations
must be read from each fold's lock and weight-scan artifacts. A value of 1
does not by itself prove that every BNN contribution vanishes; the fusion
formula must be inspected.

## Outcome scales

The field adapter reads `POR` as model target `PHIF`; `PHIF` and `SW` are
converted from percent to fractions. Positive `PERM` is modelled as
`log10(mD)`. Permeability results must identify whether they are reported
in `log10(mD)` or back-transformed `mD`. The SPWLA targets are `PHIF`, `SW`,
and `VSH`; forward-modelled percent targets are converted to fractions.
Positive resistivity is transformed by `log10` before model input. The
feature scaler uses training-only medians, 1st/99th percentile clipping,
and interquartile ranges.

## Legacy YAML experiments: exploratory, not the formal matrix

`configs/base.yaml` specifies 500 maximum epochs, patience 20, and a
three-layer target-aware Bi-LSTM with base hidden width 96. Dataset-specific
YAML files may override those values. The manuscript phrase “two layers,
hidden 64, dropout 0.2, 500 epochs” is not a faithful description of the
reviewer-revision matrix and should be corrected or explicitly tied to a
separately identified earlier experiment.

The older CLI supports dotted overrides, for example:

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m bnn_inversion.cli train --config configs/spwla.yaml `
  --override runtime.device=cpu `
  --override model.hidden_size=64 `
  --override training.epochs=5
```

This is a **new exploratory legacy run**, not a reproduction of the formal
five-fold reviewer experiments. Its settings and output must be reported
separately. Do not apply these YAML override instructions to the JSON-driven
reviewer runner.

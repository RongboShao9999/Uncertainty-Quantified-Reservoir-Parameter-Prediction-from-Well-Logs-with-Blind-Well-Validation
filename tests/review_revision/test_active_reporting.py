import json

import numpy as np
import pandas as pd
import pytest


def _cache(*, target="SW", truth=None, prediction=None, strategy="random", budget=10, seed=0):
    truth = np.asarray([0.2, 0.4, 0.3, 0.7] if truth is None else truth, dtype=float)
    prediction = np.asarray([0.1, 0.5, 0.2, 0.9] if prediction is None else prediction, dtype=float)
    return {
        "mean": prediction[:, None],
        "y": truth[:, None],
        "wellid": np.asarray(["a", "a", "b", "b"]),
        "depth": np.asarray([1.0, 2.0, 1.0, 2.0]),
        "row_id": np.arange(4),
        "segment": np.asarray([0, 0, 1, 1]),
        "targets": np.asarray([target]),
        "role": np.asarray(["test"] * 4),
        "strategy": np.asarray(strategy),
        "budget": np.asarray(budget),
        "seed": np.asarray(seed),
    }


def test_active_cache_scores_perm_in_model_and_physical_units():
    from bnn_inversion.review_revision.active_reporting import score_active_cache

    cache = _cache(target="PERM", truth=[0.0, 1.0, 0.0, 1.0], prediction=[1.0, 1.0, 0.0, 0.0])
    result = score_active_cache(cache, fold=2)

    assert set(result["space"]) == {"log10_mD", "mD"}
    assert set(result.loc[result.space == "mD", "unit"]) == {"mD"}
    assert result.loc[(result.space == "log10_mD") & (result.wellid == "a"), "mae"].item() == 0.5
    assert result.loc[(result.space == "mD") & (result.wellid == "a"), "mae"].item() == 4.5


def test_active_macro_does_not_inflate_duplicate_seed_well_rows():
    from bnn_inversion.review_revision.active_reporting import aggregate_learning_curves

    frame = pd.DataFrame(
        {
            "fold": [0, 0, 1, 1, 0],
            "seed": [0, 0, 0, 0, 0],
            "strategy": ["random"] * 5,
            "actual_budget": [10] * 5,
            "target": ["SW"] * 5,
            "space": ["fraction"] * 5,
            "unit": ["fraction"] * 5,
            "wellid": ["a", "b", "c", "d", "a"],
            "mae": [1.0, 3.0, 5.0, 7.0, 1.0],
            "n": [2] * 5,
        }
    )
    result = aggregate_learning_curves(frame)

    assert result.loc[0, "n_wells"] == 4
    assert result.loc[0, "n_seed_well_cells"] == 4
    assert result.loc[0, "mae_mean"] == 4.0
    assert np.isclose(result.loc[0, "mae_well_sd"], np.std([1.0, 3.0, 5.0, 7.0], ddof=1))


def _curve_rows(strategy, errors):
    rows = []
    for budget, error in zip((10, 20), errors):
        for well in ("a", "b"):
            rows.append(
                dict(fold=0, seed=0, strategy=strategy, actual_budget=budget, target="SW",
                     space="fraction", unit="fraction", wellid=well, mae=error, n=2)
            )
    return rows


def test_label_savings_uses_observed_budgets_and_preserves_negative_and_unreached():
    from bnn_inversion.review_revision.active_reporting import build_label_savings

    frame = pd.DataFrame(
        _curve_rows("random", (0.4, 0.3))
        + _curve_rows("mixed", (0.8, 0.4))
        + _curve_rows("diversity", (0.8, 0.7))
    )
    result = build_label_savings(
        frame, {(0, 0, "SW"): 0.5}, expected_strategies=("random", "mixed", "diversity")
    )

    mixed = result[result.strategy == "mixed"].iloc[0]
    assert mixed.reference_achieved_budget == 10
    assert mixed.strategy_achieved_budget == 20
    assert mixed.saving_percent == -100.0
    assert mixed.status == "negative_savings"
    diversity = result[result.strategy == "diversity"].iloc[0]
    assert diversity.status == "method_not_reached"
    assert pd.isna(diversity.strategy_achieved_budget)
    assert json.loads(diversity.observed_actual_budgets) == [10.0, 20.0]


def test_active_summary_refuses_incomplete_matrix(tmp_path):
    from bnn_inversion.review_revision.active_reporting import summarize_active_matrix

    (tmp_path / "matrix_manifest.json").write_text(
        json.dumps({"matrix_kind": "active_learning", "expected_folds": [0], "config": {}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no performance export"):
        summarize_active_matrix(tmp_path, figures=False)


def test_active_cli_real_small_run_and_export(tmp_path):
    from bnn_inversion.review_revision.artifacts import RunStore
    from bnn_inversion.review_revision.cli import main
    from bnn_inversion.review_revision.workflow import prepare_bundle, synthetic_bundle

    prepared = tmp_path / "prepared"
    prepare_bundle(
        synthetic_bundle(wells=9, points=12, seed=17), prepared, window_size=3, max_gap=1.0,
        identity={"dataset": "synthetic", "synthetic": True, "fixture": "active-cli"},
    )
    prepared_identity = json.loads((prepared / "identity.json").read_text(encoding="utf-8"))["identity"]
    manifest = json.loads((prepared / "split_manifest.json").read_text(encoding="utf-8"))
    manifest["folds"] = manifest["folds"][:1]
    prepared_store = RunStore(prepared, prepared_identity)
    prepared_store.write_json("split_manifest.json", manifest)
    prepared_store.complete([
        "windows.npz", "metadata.csv", "split_manifest.json", "well_roles.csv",
        "window_coverage.csv", "environment.json",
    ])

    config = {
        "run_label": "smoke", "initial_budget": 12, "budgets": [12], "seeds": [0],
        "strategies": ["random", "mixed", "diversity"], "tuning_seeds": [0],
        "candidate_count": 1, "epochs": 1, "patience": 1, "samples": 2,
        "validation_limit": 100, "device": "cpu", "split_seed": 20261111,
    }
    config_path = tmp_path / "active.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    runs = tmp_path / "active-runs"

    main(["active-run", "--prepared", str(prepared), "--output", str(runs), "--config", str(config_path)])
    main(["active-summarize", "--runs", str(runs)])

    summary = runs / "summary"
    assert (summary / "learning_curve_per_well.csv").is_file()
    assert (summary / "learning_curve_macro.csv").is_file()
    assert (summary / "label_savings.csv").is_file()
    budget = json.loads((summary / "budget_definition.json").read_text(encoding="utf-8"))
    assert budget["annotation_unit"] == "unique same-well/depth center"
    assert budget["shared_label_reuse"] == "one center annotation is reused by every overlapping window"
    status = json.loads((summary / "status.json").read_text(encoding="utf-8"))
    assert status["active_learning_matrix_complete"] is True
    assert status["ten_experiments_complete"] is False

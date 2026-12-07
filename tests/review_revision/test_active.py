import json

import numpy as np
import pandas as pd
import pytest

from bnn_inversion.review_revision.protocol import nested_folds


def _case(*, duplicate=False):
    rng = np.random.default_rng(2026)
    wells = [f"w{i}" for i in range(9)]
    wellid = np.repeat(wells, 12)
    depth = np.tile(100.0 + 0.25 * np.arange(12), len(wells))
    x = rng.normal(size=(len(wellid), 3, 2)).astype(np.float32)
    offset = np.repeat(np.arange(len(wells), dtype=float), 12)
    y = np.column_stack(
        (0.2 + 0.02 * offset + 0.08 * x[:, 1, 0], 1.0 + 0.03 * offset + 0.2 * x[:, 1, 1])
    ).astype(np.float32)
    metadata = pd.DataFrame(
        {
            "wellid": wellid,
            "depth": depth,
            "row_id": np.arange(len(wellid)),
            "segment": np.repeat(np.arange(len(wells)), 12),
        }
    )
    if duplicate:
        x = np.concatenate([x, x[[0]]])
        y = np.concatenate([y, y[[0]]])
        extra = metadata.iloc[[0]].copy()
        extra["row_id"] = len(metadata)
        metadata = pd.concat([metadata, extra], ignore_index=True)
    return x, y, metadata, ("PHIF", "PERM"), nested_folds(wells)[0]


def _config(*, strategies=("random", "mixed", "diversity"), budgets=(12, 15, 20)):
    return {
        "run_label": "smoke",
        "initial_budget": 12,
        "budgets": list(budgets),
        "seeds": [0],
        "strategies": list(strategies),
        "tuning_seeds": [0],
        "candidate_count": 1,
        "epochs": 1,
        "patience": 1,
        "samples": 2,
        "device": "cpu",
        "split_seed": 20261111,
    }


def _run(output, *, values=None, duplicate=False, config=None):
    from bnn_inversion.review_revision.active import run_active_fold

    x, y, metadata, targets, roles = _case(duplicate=duplicate)
    return run_active_fold(
        x,
        y if values is None else values,
        metadata,
        targets,
        roles,
        output,
        config=_config() if config is None else config,
        source_identity={"fixture": "active-nine-well"},
    )


def _selection(lock, strategy, budget):
    rounds = lock["selection"]["strategies"]["0"][strategy]["rounds"]
    return next(row for row in rounds if row["requested_budget"] == budget)


def test_mixed_scores_and_selection_are_label_blind_and_deterministic():
    from bnn_inversion.review_revision.active import mixed_score_components, select_next_units

    point = np.array([[0.0, 0.0], [1.0, 1.0], [4.0, 4.0]])
    mc = {
        "mean": np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]),
        "epistemic": np.array([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]]),
        "aleatoric": np.full((3, 2), 0.01),
    }
    bnn = {
        "mean": mc["mean"].copy(),
        "epistemic": np.array([[0.05, 0.05], [0.4, 0.4], [0.2, 0.2]]),
        "aleatoric": np.full((3, 2), 0.02),
    }
    components = mixed_score_components(point, mc, bnn, np.array([0.5, 0.5]))
    assert components["score"].shape == (3,)
    assert components["inconsistency_component"][-1] == 2.0
    chosen = select_next_units(
        np.array(["a", "b", "c"]), selected=[], count=2, strategy="mixed", seed=7,
        scores=components["score"],
    )
    assert chosen == ["c", "b"]


def test_active_smoke_freezes_shared_initial_and_writes_secure_caches(tmp_path):
    result = _run(tmp_path / "active")

    assert result["status"] == "completed"
    assert result["outer_performance"] is None
    lock = json.loads((tmp_path / "active" / "locked_run.json").read_text())
    initial = lock["selection"]["initial_selection"]["0"]["units"]
    assert len(initial) == 12
    for strategy in ("random", "mixed", "diversity"):
        first = _selection(lock, strategy, 12)
        assert first["query_units"] == initial
        assert first["cumulative_unique_units"] == 12
        assert _selection(lock, strategy, 20)["cumulative_unique_units"] == 20
        assert set(well for well, _ in first["query_units"]) <= set(_case()[-1]["train_wells"])
        for budget in (12, 15, 20):
            cache = tmp_path / "active" / "predictions" / f"{strategy}_budget{budget}_seed0.npz"
            assert cache.is_file()
            with np.load(cache, allow_pickle=False) as arrays:
                assert set(arrays.files) >= {
                    "mean", "epistemic", "aleatoric", "y", "role", "wellid",
                    "depth", "row_id", "segment", "targets", "strategy", "budget", "seed",
                }
                assert set(arrays["role"]) == {"test"}
                for name in arrays.files:
                    arrays[name]


def test_outer_test_labels_cannot_change_frozen_active_record(tmp_path):
    x, y, metadata, _, roles = _case()
    changed = y.copy()
    test = metadata.wellid.isin(roles["test_wells"]).to_numpy()
    changed[test] += 1000.0
    config = _config(strategies=("random",), budgets=(12, 15))

    _run(tmp_path / "first", values=y, config=config)
    _run(tmp_path / "second", values=changed, config=config)

    for name in ("locked_run.json", "initial_selection/seed0.json", "split_manifest.json"):
        assert json.loads((tmp_path / "first" / name).read_text()) == json.loads(
            (tmp_path / "second" / name).read_text()
        )
    with np.load(tmp_path / "first" / "predictions/random_budget15_seed0.npz") as first, np.load(
        tmp_path / "second" / "predictions/random_budget15_seed0.npz"
    ) as second:
        np.testing.assert_array_equal(first["mean"], second["mean"])
        assert not np.array_equal(first["y"], second["y"])


def test_exact_duplicate_unit_is_stable_and_not_charged_twice(tmp_path):
    _run(tmp_path / "duplicate", duplicate=True, config=_config(strategies=("random",), budgets=(12,)))

    lock = json.loads((tmp_path / "duplicate" / "locked_run.json").read_text())
    row = _selection(lock, "random", 12)
    assert row["cumulative_unique_units"] == 12
    assert len({(well, depth) for well, depth in row["query_units"]}) == 12
    assert row["windows_supported"] == 12
    assert row["total_requested_scalar_labels"] == 24


def test_conflicting_duplicate_representation_fails(tmp_path):
    from bnn_inversion.review_revision.active import run_active_fold

    x, y, metadata, targets, roles = _case(duplicate=True)
    x[-1, 0, 0] += 1.0
    with pytest.raises(ValueError, match="conflicting duplicate"):
        run_active_fold(
            x, y, metadata, targets, roles, tmp_path / "bad", config=_config(),
            source_identity={"fixture": "conflicting-duplicate"},
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("budgets", [100, 500]),
        ("seeds", [5, 6, 7, 8, 9]),
        ("tuning_seeds", [2, 3]),
        ("strategies", ["random"]),
    ],
)
def test_formal_active_label_requires_exact_preregistered_lists(key, value):
    from bnn_inversion.review_revision.active import FORMAL_CONFIG, _resolved_config

    config = dict(FORMAL_CONFIG)
    config[key] = value
    with pytest.raises(ValueError, match="run_label='smoke'"):
        _resolved_config(config)


def test_formal_active_label_requires_three_numbered_inner_folds():
    from bnn_inversion.review_revision.active import FORMAL_CONFIG, _validate_formal_roles

    roles = _case()[-1]
    roles["inner"] = roles["inner"][:2]
    with pytest.raises(ValueError, match="three inner folds"):
        _validate_formal_roles(roles, FORMAL_CONFIG)


def test_saturated_active_rounds_keep_requested_history_and_unique_actual_artifacts(tmp_path):
    config = _config(strategies=("random",), budgets=(12, 100, 125))
    output = tmp_path / "saturated"
    _run(output, config=config)

    split = json.loads((output / "split_manifest.json").read_text())
    pool_size = split["unique_train_units"]
    lock = json.loads((output / "locked_run.json").read_text())["selection"]
    rounds = lock["strategies"]["0"]["random"]["rounds"]
    assert [row["requested_budget"] for row in rounds] == [12, 100, 125]
    assert [row["actual_budget"] for row in rounds] == [12, pool_size, pool_size]
    assert [row["saturated"] for row in rounds] == [False, True, True]
    caches = sorted(path.name for path in (output / "predictions").glob("random_*.npz"))
    assert caches == [f"random_budget12_seed0.npz", f"random_budget{pool_size}_seed0.npz"]

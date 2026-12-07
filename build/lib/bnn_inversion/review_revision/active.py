"""Annotation-unit active learning with an immutable outer-test boundary.

The controller in this module deliberately treats a center ``(wellid, depth)``
as the only annotation unit.  Candidate labels are never accepted by the
selection helpers, and outer-test labels are not sliced until ``locked_run``
has been written by :class:`~bnn_inversion.review_revision.artifacts.RunStore`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bnn_inversion.active_learning import score_pool_components, select_batch

from .acquisition import select_units
from .artifacts import RunStore, code_hash, digest
from .data import FeatureScaler
from .evaluation import fuse, intervals
from .models import candidates, fit_model, load_model
from .runner import _equal_well_standardized_mae, _save_npz, _validate_inputs, _write_csv


PROTOCOL_VERSION = "review_revision_active_annotation_v1"
FORMAL_CONFIG = {
    "run_label": "formal",
    "initial_budget": 100,
    "budgets": [100, 125, 200, 500],
    "seeds": [0, 1, 2, 3, 4],
    "strategies": ["random", "mixed", "diversity"],
    "tuning_seeds": [0, 1],
    "candidate_count": 6,
    "epochs": 100,
    "patience": 12,
    "samples": 50,
    "device": "cuda",
    "split_seed": 20261111,
}
SMOKE_CONFIG = {
    **FORMAL_CONFIG,
    "run_label": "smoke",
    "initial_budget": 12,
    "budgets": [12, 15, 20],
    "seeds": [0],
    "tuning_seeds": [0],
    "candidate_count": 1,
    "epochs": 1,
    "patience": 1,
    "samples": 2,
    "device": "cpu",
}
_MODELS = ("bilstm", "mc", "bnn")
_STRATEGIES = ("random", "mixed", "diversity")
_WEIGHT_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def _resolved_config(config):
    supplied = {} if config is None else copy.deepcopy(dict(config))
    label = str(supplied.get("run_label", "formal"))
    if label not in {"formal", "smoke"}:
        raise ValueError("run_label must be 'formal' or 'smoke'")
    resolved = copy.deepcopy(SMOKE_CONFIG if label == "smoke" else FORMAL_CONFIG)
    resolved.update(supplied)
    for key in ("initial_budget", "candidate_count", "epochs", "patience", "samples"):
        value = int(resolved[key])
        if value < 1 or value != resolved[key]:
            raise ValueError(f"{key} must be a positive integer")
        resolved[key] = value
    if resolved["candidate_count"] > 6:
        raise ValueError("candidate_count cannot exceed six preregistered candidates")
    for key in ("budgets", "seeds", "tuning_seeds"):
        values = list(resolved[key])
        if not values or len(values) != len(set(values)) or any(int(v) != v for v in values):
            raise ValueError(f"{key} must contain unique integers")
        resolved[key] = [int(v) for v in values]
    if any(value < 1 for value in resolved["budgets"]) or resolved["budgets"] != sorted(resolved["budgets"]):
        raise ValueError("budgets must be positive and increasing")
    if resolved["budgets"][0] != resolved["initial_budget"]:
        raise ValueError("the first budget must equal initial_budget")
    strategies = list(resolved["strategies"])
    if not strategies or len(strategies) != len(set(strategies)) or not set(strategies) <= set(_STRATEGIES):
        raise ValueError("strategies must be unique random, mixed, and/or diversity entries")
    resolved["strategies"] = strategies
    resolved["split_seed"] = int(resolved["split_seed"])
    resolved["device"] = str(resolved["device"])
    if resolved["device"] != "cpu" and not resolved["device"].startswith("cuda"):
        raise ValueError("device must be 'cpu' or a CUDA device")
    if label == "formal":
        for key in ("budgets", "seeds", "tuning_seeds", "strategies"):
            if resolved[key] != FORMAL_CONFIG[key]:
                raise ValueError(f"formal {key} must match the preregistered protocol; variants require run_label='smoke'")
        for key in ("initial_budget", "candidate_count", "epochs", "patience", "samples"):
            if resolved[key] < FORMAL_CONFIG[key]:
                raise ValueError("reduced bounds require run_label='smoke'")
        if (len(resolved["seeds"]) < len(FORMAL_CONFIG["seeds"])
                or len(resolved["tuning_seeds"]) < len(FORMAL_CONFIG["tuning_seeds"])
                or max(resolved["budgets"]) < max(FORMAL_CONFIG["budgets"])):
            raise ValueError("reduced bounds require run_label='smoke'")
    return resolved


def _validate_formal_roles(roles, config):
    """Pin formally labelled runs to the preregistered three inner folds."""
    if config["run_label"] != "formal":
        return
    inner = list(roles["inner"])
    fold_ids = [row.get("fold") for row in inner]
    if len(inner) != 3 or fold_ids != [0, 1, 2]:
        raise ValueError("formal protocol requires exactly three inner folds numbered 0, 1, and 2; variants require run_label='smoke'")


def _same_representation(first, second):
    return np.array_equal(first, second, equal_nan=True)


def _unit_key(well, depth):
    return f"{str(well)}\x1f{float(depth).hex()}"


def _unit_pair(metadata, index):
    row = metadata.iloc[int(index)]
    return [str(row["wellid"]), float(row["depth"])]


def _deduplicate(x, metadata):
    """Keep the stable first input representation without consulting labels."""
    if not np.isfinite(pd.to_numeric(metadata["depth"], errors="coerce")).all():
        raise ValueError("metadata depth must be finite")
    first = {}
    keep = []
    for index, row in metadata.reset_index(drop=True).iterrows():
        key = _unit_key(row["wellid"], row["depth"])
        if key not in first:
            first[key] = index
            keep.append(index)
            continue
        prior = first[key]
        same_x = _same_representation(np.asarray(x[prior]), np.asarray(x[index]))
        same_segment = metadata.iloc[prior]["segment"] == metadata.iloc[index]["segment"]
        if not same_x or not same_segment:
            raise ValueError(f"conflicting duplicate representation for {(row['wellid'], row['depth'])}")
    keep = np.asarray(keep, dtype=int)
    return np.asarray(x)[keep], metadata.iloc[keep].reset_index(drop=True), keep


def _round_robin_initial(metadata, train_wells, count, seed):
    """Label-blind randomized round robin, ensuring broad well representation."""
    rng = np.random.default_rng(seed)
    queues = {}
    for well in sorted(map(str, train_wells)):
        indices = np.flatnonzero(metadata["wellid"].eq(well).to_numpy())
        queues[well] = list(indices[rng.permutation(len(indices))]) if len(indices) else []
    wells = list(queues)
    if wells:
        wells = [wells[i] for i in rng.permutation(len(wells))]
    chosen = []
    while len(chosen) < count and any(queues.values()):
        for well in wells:
            if queues[well] and len(chosen) < count:
                chosen.append(int(queues[well].pop()))
    return np.asarray(chosen, dtype=int)


def mixed_score_components(point, mc, bnn, weights):
    """Return M5 acquisition components using predictions only (never labels)."""
    point = np.asarray(point, dtype=float)
    combined = fuse(mc, bnn, weight=np.asarray(weights, dtype=float), ablation="full")
    if point.shape != np.shape(combined["mean"]):
        raise ValueError("point and uncertainty predictions must have identical shapes")
    lower, upper = intervals(combined, 0.9)
    inside = (point >= lower) & (point <= upper)
    result = score_pool_components(
        np.asarray(combined["epistemic"]), inside, strategy="mixed", penalty=2.0
    )
    result["m5_mean"] = np.asarray(combined["mean"])
    result["m5_epistemic"] = np.asarray(combined["epistemic"])
    result["m5_aleatoric"] = np.asarray(combined["aleatoric"])
    result["inside_raw90"] = inside
    return result


def select_next_units(units, *, selected, count, strategy, seed, scores=None, features=None):
    """Select unique units from inputs/predictions only; no label argument exists."""
    units = np.asarray(units, dtype=str)
    if strategy in {"random", "diversity"}:
        return select_units(
            units, selected=selected, count=count, strategy=strategy, seed=seed, features=features
        )
    if strategy != "mixed":
        raise ValueError("unknown active-learning strategy")
    if len(np.unique(units)) != len(units):
        raise ValueError("mixed selection requires unique unit representations")
    values = np.asarray(scores, dtype=float) if scores is not None else np.asarray([])
    if values.shape != units.shape or not np.isfinite(values).all():
        raise ValueError("mixed selection requires one finite score per unit")
    chosen = set(map(str, selected))
    available = np.asarray([i for i, unit in enumerate(units) if unit not in chosen], dtype=int)
    count = min(int(count), len(available))
    if count < 0:
        raise ValueError("negative acquisition count")
    if not count:
        return []
    positions = select_batch(
        values[available], available, budget=count, random_fraction=0.1, seed=int(seed)
    )
    return units[positions].tolist()


def _write_immutable_json(store, name, value):
    path = store.target(name)
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if digest(previous) != digest(value):
            raise ValueError(f"immutable artifact mismatch: {name}")
        return
    store.write_json(name, value)


def _target_scale(values):
    scale = []
    for target in range(values.shape[1]):
        observed = values[np.isfinite(values[:, target]), target]
        if not len(observed):
            raise ValueError(f"target {target} has no finite queried training labels")
        value = float(np.std(observed))
        scale.append(value if value > 1e-6 else 1.0)
    return np.asarray(scale)


def _raw_equal_well_mae(y, mean, metadata, target):
    scores = []
    for well in sorted(metadata["wellid"].unique()):
        rows = metadata["wellid"].eq(well).to_numpy()
        valid = rows & np.isfinite(y[:, target]) & np.isfinite(mean[:, target])
        if valid.any():
            scores.append(float(np.mean(np.abs(y[valid, target] - mean[valid, target]))))
    if not scores:
        raise ValueError(f"target {target} has no finite internal validation labels")
    return float(np.mean(scores))


def _raw_interval_score(y, prediction, metadata, target, coverage=0.9):
    lower, upper = intervals(prediction, coverage)
    scores = []
    for well in sorted(metadata["wellid"].unique()):
        rows = metadata["wellid"].eq(well).to_numpy()
        valid = rows & np.isfinite(y[:, target])
        if not valid.any():
            continue
        lo, hi, truth = lower[valid, target], upper[valid, target], y[valid, target]
        width = hi - lo
        score = width + 2.0 / (1.0 - coverage) * (
            np.maximum(lo - truth, 0) + np.maximum(truth - hi, 0)
        )
        scores.append(float(np.mean(score)))
    if not scores:
        raise ValueError(f"target {target} has no finite internal validation labels")
    return float(np.mean(scores))


def _tune_initial(x, y, metadata, initial_indices, roles, config, final_seed):
    initial = set(map(int, initial_indices))
    search_rows = []
    predictions = {}
    for method in _MODELS:
        for candidate_index, params in enumerate(candidates(method)[: config["candidate_count"]]):
            for inner in roles["inner"]:
                train = np.asarray([
                    i for i in initial if metadata.iloc[i]["wellid"] in set(inner["train_wells"])
                ], dtype=int)
                validation = np.asarray([
                    i for i in initial if metadata.iloc[i]["wellid"] in set(inner["validation_wells"])
                ], dtype=int)
                if not len(train) or not len(validation):
                    raise ValueError("initial annotations do not cover every internal whole-well role")
                scaler = FeatureScaler().fit(x[train])
                train_x = scaler.transform(x[train])
                validation_x = scaler.transform(x[validation])
                scale = _target_scale(y[train])
                for tuning_seed in config["tuning_seeds"]:
                    model = fit_model(
                        method, train_x, y[train], params=params, seed=tuning_seed,
                        x_val=validation_x, y_val=y[validation], epochs=config["epochs"],
                        patience=config["patience"], device=config["device"], fixed_epochs=False,
                    )
                    prediction = model.predict(validation_x, samples=config["samples"])
                    score, per_target, observed_well_targets = _equal_well_standardized_mae(
                        y[validation], prediction["mean"], metadata.iloc[validation].reset_index(drop=True), scale
                    )
                    key = (method, candidate_index, int(inner["fold"]), tuning_seed)
                    predictions[key] = {
                        "indices": validation,
                        "prediction": {name: np.asarray(value) for name, value in prediction.items()},
                    }
                    search_rows.append({
                        "final_seed": final_seed, "method": method,
                        "candidate_index": candidate_index,
                        "params": json.dumps(params, sort_keys=True, separators=(",", ":")),
                        "inner_fold": int(inner["fold"]), "tuning_seed": tuning_seed,
                        "score": score, "target_scores": json.dumps(per_target),
                        "observed_well_targets": observed_well_targets,
                        "best_epoch": int(model.info["best_epoch"]),
                        "epochs_used": int(model.info["epochs_used"]),
                        "actual_train_units": len(train), "actual_validation_units": len(validation),
                    })
                    del model
    frame = pd.DataFrame(search_rows)
    selected = {}
    final_epochs = {}
    for method in _MODELS:
        means = frame[frame.method == method].groupby("candidate_index", sort=True).score.mean()
        candidate_index = int(means.idxmin())
        selected[method] = {
            "candidate_index": candidate_index,
            "params": copy.deepcopy(candidates(method)[candidate_index]),
            "mean_equal_well_standardized_mae": float(means.loc[candidate_index]),
        }
        epochs = frame[(frame.method == method) & (frame.candidate_index == candidate_index)].best_epoch
        final_epochs[method] = max(1, int(np.rint(np.median(epochs))))

    oof = {method: {} for method in _MODELS}
    for method in _MODELS:
        candidate_index = selected[method]["candidate_index"]
        for inner in roles["inner"]:
            for tuning_seed in config["tuning_seeds"]:
                key = (method, candidate_index, int(inner["fold"]), tuning_seed)
                oof[method][(int(inner["fold"]), tuning_seed)] = predictions[key]

    threshold_values = [[] for _ in range(y.shape[1])]
    for key, record in oof["bilstm"].items():
        idx = record["indices"]
        meta = metadata.iloc[idx].reset_index(drop=True)
        for target in range(y.shape[1]):
            threshold_values[target].append(
                _raw_equal_well_mae(y[idx], record["prediction"]["mean"], meta, target)
            )
    thresholds = [0.9 * float(np.mean(values)) for values in threshold_values]

    weights = []
    weight_rows = []
    for target in range(y.shape[1]):
        scans = []
        for weight in _WEIGHT_GRID:
            scores = []
            for key in sorted(oof["mc"]):
                mc_record, bnn_record = oof["mc"][key], oof["bnn"][key]
                if not np.array_equal(mc_record["indices"], bnn_record["indices"]):
                    raise RuntimeError("internal OOF predictions are misaligned")
                idx = mc_record["indices"]
                combined = fuse(mc_record["prediction"], bnn_record["prediction"], weight=weight)
                scores.append(_raw_interval_score(
                    y[idx], combined, metadata.iloc[idx].reset_index(drop=True), target
                ))
            value = float(np.mean(scores))
            scans.append((value, weight))
            weight_rows.append({
                "final_seed": final_seed, "target_index": target,
                "weight": weight, "raw90_equal_well_interval_score": value,
            })
        weights.append(float(min(scans)[1]))
    return selected, final_epochs, weights, thresholds, search_rows, weight_rows


def _annotation_record(metadata, y, acquired, newly, requested, pool_size):
    acquired = np.asarray(acquired, dtype=int)
    return {
        "requested_budget": int(requested),
        "actual_budget": int(len(acquired)),
        "saturated": bool(len(acquired) < requested),
        "query_units": [_unit_pair(metadata, i) for i in acquired],
        "new_query_units": [_unit_pair(metadata, i) for i in newly],
        "cumulative_unique_units": int(len(acquired)),
        "newly_queried_units": int(len(newly)),
        "observed_scalar_labels": int(np.isfinite(y[acquired]).sum()),
        "total_requested_scalar_labels": int(len(acquired) * y.shape[1]),
        "windows_supported": int(len(acquired)),
        "duplicate_charge": 0,
        "pool_remaining": int(pool_size - len(acquired)),
        "train_well_coverage": int(metadata.iloc[acquired]["wellid"].nunique()),
    }


def _fit_round(x, y, acquired, settings, config, final_seed, store, strategy, budget):
    scaler = FeatureScaler().fit(x[acquired])
    scaled = scaler.transform(x)
    fitted = {}
    paths = {}
    for method in _MODELS:
        model = fit_model(
            method, scaled[acquired], y[acquired], params=settings["selected_params"][method]["params"],
            seed=final_seed, epochs=settings["final_epochs"][method], patience=config["patience"],
            device=config["device"], fixed_epochs=True,
        )
        name = f"models/{strategy}_{method}_budget{budget}_seed{final_seed}.joblib"
        model.save(store.target(name))
        fitted[method] = model
        paths[method] = name
    return scaler, scaled, fitted, paths


def _expected_files(config, pool_size):
    expected = ["split_manifest.json", "inner_search_results.csv", "weight_scan.csv", "locked_run.json"]
    actual_budgets = sorted({min(pool_size, budget) for budget in config["budgets"]})
    for seed in config["seeds"]:
        expected.append(f"initial_selection/seed{seed}.json")
        for strategy in config["strategies"]:
            for budget in actual_budgets:
                expected.extend([
                    f"selections/{strategy}_budget{budget}_seed{seed}.json",
                    f"preprocessing/{strategy}_budget{budget}_seed{seed}.json",
                    f"predictions/{strategy}_budget{budget}_seed{seed}.npz",
                ])
                expected.extend(
                    f"models/{strategy}_{method}_budget{budget}_seed{seed}.joblib" for method in _MODELS
                )
    return expected


def run_active_fold(x, y, metadata, targets, roles, output, *, config, source_identity) -> dict:
    """Run one active-learning outer fold and stop at metric-free test caches."""
    resolved = _resolved_config(config)
    x, source_y, metadata, targets, roles = _validate_inputs(x, y, metadata, targets, roles)
    _validate_formal_roles(roles, resolved)
    x, metadata, source_rows = _deduplicate(x, metadata)
    train_mask = metadata["wellid"].isin(roles["train_wells"]).to_numpy()
    train_indices = np.flatnonzero(train_mask)
    if not len(train_indices):
        raise ValueError("outer training pool is empty")
    unit_ids = np.asarray([_unit_key(row.wellid, row.depth) for row in metadata.itertuples()], dtype=str)
    expected = _expected_files(resolved, len(train_indices))
    identity = {
        "protocol": PROTOCOL_VERSION, "config": resolved, "source_identity": source_identity,
        "package_code_sha256": code_hash(Path(__file__).resolve().parent.parent), "roles": roles,
    }
    store = RunStore(output, identity)
    if store.is_complete(expected):
        return {
            "status": "resumed", "output": str(store.path), "fold": roles.get("fold"),
            "expected_files": expected + ["complete.json"], "outer_performance": None,
        }
    store.write_json("split_manifest.json", {
        "protocol": PROTOCOL_VERSION, "config": resolved, "roles": roles,
        "unique_train_units": int(len(train_indices)),
        "initial_policy": "label-blind randomized round robin across outer-training wells",
    })

    all_search_rows = []
    all_weight_rows = []
    initial_records = {}
    settings_by_seed = {}
    strategy_records = {}
    scaler_records = {}
    model_paths = {}
    outer_fold = int(roles.get("fold", 0))

    initial_indices_by_seed = {}
    for final_seed in resolved["seeds"]:
        selection_seed = resolved["split_seed"] + 100_000 * outer_fold + final_seed
        initial = _round_robin_initial(
            metadata, roles["train_wells"], min(resolved["initial_budget"], len(train_indices)), selection_seed
        )
        initial_indices_by_seed[final_seed] = initial
        initial_value = {
            "policy": "label-blind randomized round robin across train_wells",
            "seed": selection_seed, "requested_budget": resolved["initial_budget"],
            "actual_budget": int(len(initial)), "saturated": len(initial) < resolved["initial_budget"],
            "units": [_unit_pair(metadata, i) for i in initial],
        }
        initial_value["selection_sha256"] = digest(initial_value["units"])
        _write_immutable_json(store, f"initial_selection/seed{final_seed}.json", initial_value)
        initial_records[str(final_seed)] = initial_value

    # Every final seed's initial units are now immutable.  From this point on,
    # labels are materialized only when their center unit has been queried.
    for final_seed in resolved["seeds"]:
        selection_seed = resolved["split_seed"] + 100_000 * outer_fold + final_seed
        initial = initial_indices_by_seed[final_seed]
        queried_y = np.full((len(metadata), source_y.shape[1]), np.nan, dtype=source_y.dtype)
        queried_y[initial] = source_y[source_rows[initial]]

        selected, epochs, weights, thresholds, search_rows, weight_rows = _tune_initial(
            x, queried_y, metadata, initial, roles, resolved, final_seed
        )
        all_search_rows.extend(search_rows)
        all_weight_rows.extend(weight_rows)
        settings = {
            "selected_params": selected, "final_epochs": epochs,
            "weights": weights,
            "thresholds": {name: thresholds[i] for i, name in enumerate(targets)},
            "tuning_annotation_cost_included_in_initial_budget": True,
            "hidden_validation_annotation_overhead": 0,
        }
        settings_by_seed[str(final_seed)] = settings
        strategy_records[str(final_seed)] = {}

        for strategy_index, strategy in enumerate(resolved["strategies"]):
            acquired = list(map(int, initial))
            rounds = []
            seen_actual = set()
            strategy_records[str(final_seed)][strategy] = {"rounds": rounds}
            for round_index, requested_budget in enumerate(resolved["budgets"]):
                actual_budget = min(requested_budget, len(train_indices))
                newly = []
                if len(acquired) < actual_budget:
                    remaining_count = actual_budget - len(acquired)
                    acquisition_seed = selection_seed + 10_000 * (strategy_index + 1) + round_index
                    selected_ids = [unit_ids[i] for i in acquired]
                    if strategy == "random":
                        chosen_ids = select_next_units(
                            unit_ids[train_indices], selected=selected_ids, count=remaining_count,
                            strategy="random", seed=acquisition_seed,
                        )
                    elif strategy == "diversity":
                        chosen_ids = select_next_units(
                            unit_ids[train_indices], selected=selected_ids, count=remaining_count,
                            strategy="diversity", seed=acquisition_seed,
                            features=scaled[train_indices, scaled.shape[1] // 2, :],
                        )
                    else:
                        acquired_set = set(acquired)
                        remaining = np.asarray([i for i in train_indices if i not in acquired_set], dtype=int)
                        bilstm = fitted["bilstm"].predict(scaled[remaining], samples=resolved["samples"])
                        mc = fitted["mc"].predict(scaled[remaining], samples=resolved["samples"])
                        bnn = fitted["bnn"].predict(scaled[remaining], samples=resolved["samples"])
                        components = mixed_score_components(
                            bilstm["mean"], mc, bnn, np.asarray(settings["weights"])
                        )
                        chosen_ids = select_next_units(
                            unit_ids[remaining], selected=[], count=remaining_count,
                            strategy="mixed", seed=acquisition_seed, scores=components["score"],
                        )
                    index_by_id = {unit_ids[i]: int(i) for i in train_indices}
                    newly = [index_by_id[value] for value in chosen_ids]
                    acquired.extend(newly)
                    queried_y[newly] = source_y[source_rows[newly]]
                if len(acquired) != actual_budget:
                    raise RuntimeError("acquisition did not reach the planned actual budget")

                if actual_budget not in seen_actual:
                    scaler, scaled, fitted, paths = _fit_round(
                        x, queried_y, np.asarray(acquired), settings, resolved, final_seed, store,
                        strategy, actual_budget,
                    )
                    seen_actual.add(actual_budget)
                    scaler_records[(final_seed, strategy, actual_budget)] = scaler
                    model_paths[(final_seed, strategy, actual_budget)] = paths
                    preprocessing = {
                        "fit_scope": "queried center windows only", "fit_wells": roles["train_wells"],
                        "fit_units": [_unit_pair(metadata, i) for i in acquired], "scaler": scaler.to_dict(),
                    }
                    store.write_json(
                        f"preprocessing/{strategy}_budget{actual_budget}_seed{final_seed}.json", preprocessing
                    )
                record = _annotation_record(
                    metadata, queried_y, acquired, newly, requested_budget, len(train_indices)
                )
                rounds.append(record)
                store.write_json(
                    f"selections/{strategy}_budget{actual_budget}_seed{final_seed}.json", record
                )
            del fitted

    search_columns = [
        "final_seed", "method", "candidate_index", "params", "inner_fold", "tuning_seed",
        "score", "target_scores", "observed_well_targets", "best_epoch", "epochs_used",
        "actual_train_units", "actual_validation_units",
    ]
    _write_csv(store, "inner_search_results.csv", all_search_rows, search_columns)
    _write_csv(store, "weight_scan.csv", all_weight_rows, [
        "final_seed", "target_index", "weight", "raw90_equal_well_interval_score"
    ])

    lock_selection = {
        "fit_wells": roles["train_wells"], "calibration_wells": [],
        "initial_selection": initial_records, "settings": settings_by_seed,
        "strategies": strategy_records,
    }
    store.freeze(lock_selection, roles)

    # This is intentionally the first outer-test y slice in the controller.
    test_indices = np.flatnonzero(metadata["wellid"].isin(roles["test_wells"]).to_numpy())
    test_y = source_y[source_rows[test_indices]]
    test_meta = metadata.iloc[test_indices].reset_index(drop=True)
    for final_seed in resolved["seeds"]:
        settings = settings_by_seed[str(final_seed)]
        for strategy in resolved["strategies"]:
            for actual_budget in sorted({min(len(train_indices), b) for b in resolved["budgets"]}):
                scaler = scaler_records[(final_seed, strategy, actual_budget)]
                test_x = scaler.transform(x[test_indices])
                paths = model_paths[(final_seed, strategy, actual_budget)]
                point_model = load_model(store.target(paths["bilstm"]), device=resolved["device"])
                point = point_model.predict(test_x, samples=resolved["samples"])
                del point_model
                mc_model = load_model(store.target(paths["mc"]), device=resolved["device"])
                mc = mc_model.predict(test_x, samples=resolved["samples"])
                del mc_model
                bnn_model = load_model(store.target(paths["bnn"]), device=resolved["device"])
                bnn = bnn_model.predict(test_x, samples=resolved["samples"])
                del bnn_model
                m5 = fuse(mc, bnn, weight=np.asarray(settings["weights"]), ablation="full")
                arrays = {
                    "mean": np.asarray(point["mean"], dtype=np.float32),
                    "epistemic": np.asarray(m5["epistemic"], dtype=np.float32),
                    "aleatoric": np.asarray(m5["aleatoric"], dtype=np.float32),
                    "uq_mean": np.asarray(m5["mean"], dtype=np.float32),
                    "y": np.asarray(test_y),
                    "wellid": test_meta["wellid"].to_numpy(dtype=str),
                    "depth": test_meta["depth"].to_numpy(),
                    "row_id": test_meta["row_id"].to_numpy(),
                    "segment": test_meta["segment"].to_numpy(),
                    "role": np.asarray(["test"] * len(test_meta), dtype=str),
                    "targets": np.asarray(targets, dtype=str),
                    "strategy": np.asarray(strategy, dtype=str),
                    "budget": np.asarray(actual_budget, dtype=np.int64),
                    "seed": np.asarray(final_seed, dtype=np.int64),
                }
                _save_npz(
                    store, f"predictions/{strategy}_budget{actual_budget}_seed{final_seed}.npz", arrays
                )

    store.complete(expected)
    return {
        "status": "completed", "output": str(store.path), "fold": roles.get("fold"),
        "selected": settings_by_seed, "expected_files": expected + ["complete.json"],
        "outer_performance": None,
    }

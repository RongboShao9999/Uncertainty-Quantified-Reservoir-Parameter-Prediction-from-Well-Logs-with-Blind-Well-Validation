"""Validated active-learning exports from immutable outer-test caches."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .acquisition import label_savings
from .artifacts import RunStore, code_hash, digest, file_hash


def _scalar(cache, name, cast):
    value = np.asarray(cache[name])
    if value.size != 1:
        raise ValueError(f"active cache {name} must be scalar")
    return cast(value.reshape(-1)[0])


def score_active_cache(cache, *, fold):
    """Return equal-depth point errors per held-out well and target."""
    required = {"mean", "y", "wellid", "targets", "role", "strategy", "budget", "seed"}
    missing = required - set(cache)
    if missing:
        raise ValueError(f"active cache missing arrays: {sorted(missing)}")
    if not np.all(np.asarray(cache["role"]).astype(str) == "test"):
        raise ValueError("active report requires outer-test predictions only")
    y = np.asarray(cache["y"], dtype=float)
    mean = np.asarray(cache["mean"], dtype=float)
    targets = np.asarray(cache["targets"]).astype(str)
    wellids = np.asarray(cache["wellid"]).astype(str)
    if y.shape != mean.shape or y.ndim != 2 or y.shape[1] != len(targets) or len(wellids) != len(y):
        raise ValueError("active cache prediction arrays are not aligned")
    attrs = {
        "fold": int(fold),
        "seed": _scalar(cache, "seed", int),
        "strategy": _scalar(cache, "strategy", str),
        "actual_budget": _scalar(cache, "budget", int),
    }
    rows = []
    for target_index, target in enumerate(targets):
        spaces = (("log10_mD", "log10(mD)"), ("mD", "mD")) if target.upper() == "PERM" else (("fraction", "fraction"),)
        for space, unit in spaces:
            truth = y[:, target_index]
            prediction = mean[:, target_index]
            if space == "mD":
                with np.errstate(over="ignore", invalid="ignore"):
                    truth = np.power(10.0, truth)
                    prediction = np.power(10.0, prediction)
            for well in sorted(set(wellids)):
                valid = (wellids == well) & np.isfinite(truth) & np.isfinite(prediction)
                if not valid.any():
                    continue
                rows.append({
                    **attrs, "target": target, "space": space, "unit": unit, "wellid": well,
                    "mae": float(np.mean(np.abs(truth[valid] - prediction[valid]))),
                    "n": int(valid.sum()),
                })
    return pd.DataFrame(rows)


def aggregate_learning_curves(per_well):
    """Aggregate once per seed/well, reporting seed and well SD separately."""
    keys = ["strategy", "actual_budget", "target", "space", "unit"]
    rows = []
    for identity, group in per_well.groupby(keys, dropna=False, sort=True):
        record = dict(zip(keys, identity if isinstance(identity, tuple) else (identity,)))
        cells = group.groupby(["seed", "wellid"], sort=True)["mae"].mean().unstack("wellid")
        seed_means = cells.mean(axis=1)
        well_means = cells.mean(axis=0)
        record.update(
            n_wells=int(cells.shape[1]),
            n_seeds=int(cells.shape[0]),
            n_seed_well_cells=int(cells.notna().sum().sum()),
            balanced_seed_well_matrix=bool(not cells.isna().any().any()),
            mae_mean=float(seed_means.mean()),
            mae_seed_sd=float(seed_means.std(ddof=1)) if len(seed_means) > 1 else np.nan,
            mae_well_sd=float(well_means.std(ddof=1)) if len(well_means) > 1 else np.nan,
        )
        rows.append(record)
    return pd.DataFrame(rows)


def build_label_savings(per_well, thresholds, *, expected_strategies):
    """Compare observed equal-well learning curves with same-fold/seed random."""
    rows = []
    scopes = per_well[["fold", "seed", "target"]].drop_duplicates().itertuples(index=False)
    for fold, seed, target in scopes:
        threshold = float(thresholds[(int(fold), int(seed), str(target))])
        space = "log10_mD" if str(target).upper() == "PERM" else "fraction"
        scope = per_well[
            (per_well.fold == fold) & (per_well.seed == seed) & (per_well.target == target)
            & (per_well.space == space)
        ]
        reference = scope[scope.strategy == "random"].groupby("actual_budget").mae.mean().sort_index()
        for strategy in expected_strategies:
            method = scope[scope.strategy == strategy].groupby("actual_budget").mae.mean().sort_index()
            common = sorted(set(reference.index) & set(method.index))
            base = {
                "fold": int(fold), "seed": int(seed), "target": str(target), "space": space,
                "unit": "log10(mD)" if space == "log10_mD" else "fraction",
                "reference_strategy": "random", "strategy": str(strategy), "threshold": threshold,
                "observed_actual_budgets": json.dumps([float(value) for value in common]),
                "reference_achieved_budget": np.nan, "strategy_achieved_budget": np.nan,
                "saving_percent": np.nan,
            }
            if reference.empty:
                rows.append({**base, "status": "reference_absent"})
                continue
            if method.empty or not common:
                rows.append({**base, "status": "method_absent"})
                continue
            budgets = np.asarray(common, dtype=float)
            result = label_savings(
                budgets, reference.reindex(common).to_numpy(), method.reindex(common).to_numpy(), threshold
            )
            saving = result["saving_percent"]
            status = result["status"]
            if saving is not None and saving < 0:
                status = "negative_savings"
            rows.append({
                **base, "status": status,
                "reference_achieved_budget": result["reference_budget"],
                "strategy_achieved_budget": result["method_budget"],
                "saving_percent": saving,
            })
    return pd.DataFrame(rows)


def _read_identity(path, description):
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        identity = record["identity"]
        if record["sha256"] != digest(identity):
            raise ValueError
        return identity
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"incomplete or invalid {description}; no performance export") from error


def _validate_matrix(root):
    from .active import PROTOCOL_VERSION, _expected_files, _resolved_config

    root = Path(root)
    try:
        manifest = json.loads((root / "matrix_manifest.json").read_text(encoding="utf-8"))
        if manifest["matrix_kind"] != "active_learning":
            raise ValueError
        expected_folds = [int(value) for value in manifest["expected_folds"]]
        if not expected_folds or len(expected_folds) != len(set(expected_folds)):
            raise ValueError
        matrix_identity = _read_identity(root / "identity.json", "active matrix identity")
        for key in ("matrix_kind", "source", "config", "prepared", "expected_folds", "synthetic"):
            if matrix_identity[key] != manifest[key]:
                raise ValueError
        resolved = _resolved_config(manifest["config"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        if isinstance(error, ValueError) and "no performance export" in str(error):
            raise
        raise ValueError("incomplete or invalid active matrix; no performance export") from error

    current_source_hash = code_hash(Path(__file__).resolve().parent.parent)
    folds = []
    bindings = {}
    for number in expected_folds:
        folder = root / f"fold_{number}"
        required = ("identity.json", "complete.json", "locked_run.json", "split_manifest.json")
        if not all((folder / name).is_file() for name in required):
            raise ValueError(f"incomplete active outer fold {number}; no performance export")
        identity = _read_identity(folder / "identity.json", f"active outer fold {number}")
        try:
            split = json.loads((folder / "split_manifest.json").read_text(encoding="utf-8"))
            lock = json.loads((folder / "locked_run.json").read_text(encoding="utf-8"))
            roles = identity["roles"]
            if identity["protocol"] != PROTOCOL_VERSION or identity["config"] != resolved:
                raise ValueError
            if identity["source_identity"] != manifest["source"]:
                raise ValueError
            if identity["package_code_sha256"] != current_source_hash:
                raise ValueError
            if int(roles["fold"]) != number or split["roles"] != roles or split["config"] != resolved:
                raise ValueError
            if lock["roles"] != roles or lock["selection_sha256"] != digest(lock["selection"]):
                raise ValueError
            pool_size = int(split["unique_train_units"])
            expected = _expected_files(resolved, pool_size)
            if not RunStore(folder, identity).is_complete(expected):
                raise ValueError
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError(f"incomplete, stale, or corrupted active outer fold {number}; no performance export") from error
        bindings[str(number)] = {
            "identity_sha256": file_hash(folder / "identity.json"),
            "lock_sha256": file_hash(folder / "locked_run.json"),
            "complete_sha256": file_hash(folder / "complete.json"),
        }
        folds.append((number, folder, lock["selection"], pool_size))
    return manifest, resolved, folds, bindings


def _budget_definition(folds, resolved):
    records = []
    for fold, _, selection, pool_size in folds:
        for seed in resolved["seeds"]:
            strategies = selection["strategies"][str(seed)]
            for strategy in resolved["strategies"]:
                for round_record in strategies[strategy]["rounds"]:
                    records.append({
                        "fold": int(fold), "seed": int(seed), "strategy": strategy,
                        "source_pool_unique_units": int(pool_size),
                        "requested_budget": int(round_record["requested_budget"]),
                        "actual_budget": int(round_record["actual_budget"]),
                        "cumulative_unique_units": int(round_record["cumulative_unique_units"]),
                        "newly_queried_units": int(round_record["newly_queried_units"]),
                        "observed_scalar_labels": int(round_record["observed_scalar_labels"]),
                        "windows_supported": int(round_record["windows_supported"]),
                        "pool_remaining": int(round_record["pool_remaining"]),
                        "saturated": bool(round_record["saturated"]),
                    })
    return {
        "annotation_unit": "unique same-well/depth center",
        "shared_label_reuse": "one center annotation is reused by every overlapping window",
        "budget_axis": "actual cumulative unique annotations achieved; requested budgets are metadata only",
        "source_pool_definition": "deduplicated center units from outer-training wells",
        "mixed_strategy_exploration_fraction": 0.10,
        "mixed_strategy_exploration_note": "10% random exploration is applied within mixed acquisition",
        "tuning_cost_policy": "initial annotations are reused for internal tuning; hidden validation annotation overhead is zero",
        "rounds": records,
    }


def _draw_learning_curves(macro, output, *, synthetic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prefix = "SYNTHETIC SMOKE — " if synthetic else ""
    files = []
    for (target, space), group in macro.groupby(["target", "space"], sort=True):
        fig, axis = plt.subplots(figsize=(7, 4.5))
        for strategy, curve in group.groupby("strategy", sort=True):
            curve = curve.sort_values("actual_budget")
            x = curve.actual_budget.to_numpy(dtype=float)
            y = curve.mae_mean.to_numpy(dtype=float)
            sd = curve.mae_seed_sd.to_numpy(dtype=float)
            axis.plot(x, y, "o-", label=strategy)
            finite = np.isfinite(sd)
            if finite.any():
                axis.fill_between(x[finite], y[finite] - sd[finite], y[finite] + sd[finite], alpha=0.18)
        axis.set_xlabel("Actual cumulative unique same-well/depth annotations")
        axis.set_ylabel(f"Equal-well MAE ({group.unit.iloc[0]})")
        axis.set_title(f"{prefix}{target} active-learning curve ({space})")
        axis.legend(title="Line: per-seed well-macro mean\nBand: SD across final seeds", fontsize=8)
        fig.text(0.5, 0.01, "No window or seed is treated as an independent well.", ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        name = f"learning_curve_{target}_{space}.png".replace("/", "_")
        fig.savefig(output / name, dpi=180)
        plt.close(fig)
        files.append(f"figures/{name}")
    return files


def summarize_active_matrix(root, *, figures=True):
    """Validate a complete active matrix before exporting any performance."""
    root = Path(root)
    manifest, resolved, folds, bindings = _validate_matrix(root)
    summary_identity = {
        "matrix_kind": "active_learning",
        "matrix_manifest_sha256": file_hash(root / "matrix_manifest.json"),
        "matrix_identity_sha256": file_hash(root / "identity.json"),
        "completed_folds": bindings,
        "report_code_sha256": code_hash(Path(__file__).resolve().parent),
        "figures": bool(figures),
    }
    store = RunStore(root / "summary", summary_identity)
    frames = []
    thresholds = {}
    for number, folder, selection, pool_size in folds:
        actual_budgets = sorted({min(pool_size, int(value)) for value in resolved["budgets"]})
        for seed in resolved["seeds"]:
            for target, threshold in selection["settings"][str(seed)]["thresholds"].items():
                thresholds[(number, int(seed), str(target))] = float(threshold)
            for strategy in resolved["strategies"]:
                for actual_budget in actual_budgets:
                    path = folder / "predictions" / f"{strategy}_budget{actual_budget}_seed{seed}.npz"
                    with np.load(path, allow_pickle=False) as loaded:
                        cache = {name: loaded[name] for name in loaded.files}
                    if (_scalar(cache, "strategy", str) != strategy
                            or _scalar(cache, "budget", int) != actual_budget
                            or _scalar(cache, "seed", int) != seed):
                        raise ValueError(f"active cache identity mismatch in {path}; no performance export")
                    frames.append(score_active_cache(cache, fold=number))
    per_well = pd.concat(frames, ignore_index=True)
    macro = aggregate_learning_curves(per_well)
    savings = build_label_savings(per_well, thresholds, expected_strategies=resolved["strategies"])
    per_well.to_csv(store.target("learning_curve_per_well.csv"), index=False)
    macro.to_csv(store.target("learning_curve_macro.csv"), index=False)
    savings.to_csv(store.target("label_savings.csv"), index=False)
    store.write_json("budget_definition.json", _budget_definition(folds, resolved))
    store.write_json("status.json", {
        "active_learning_matrix_complete": True,
        "matrix_kind": "active_learning",
        "synthetic": bool(manifest["synthetic"]),
        "run_label": resolved["run_label"],
        "n_completed_folds": len(folds),
        "ten_experiments_complete": False,
        "uncertainty_reporting": "curves are per-seed equal-well means; seed SD and well SD are separate",
        "performance_scope": "outer-test caches validated against immutable config, lock, identity, source code, and file hashes",
    })
    expected = [
        "learning_curve_per_well.csv", "learning_curve_macro.csv", "label_savings.csv",
        "budget_definition.json", "status.json",
    ]
    if figures:
        expected.extend(_draw_learning_curves(macro, store.path / "figures", synthetic=manifest["synthetic"]))
    store.complete(expected)
    return {
        "output": str(store.path), "completed_folds": len(folds),
        "synthetic": bool(manifest["synthetic"]), "matrix_kind": "active_learning",
    }

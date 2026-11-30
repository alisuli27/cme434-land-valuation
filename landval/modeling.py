"""Model zoo, hyper-parameter tuning with spatial (block) cross-validation, SHAP and
a small model registry with versions."""
from __future__ import annotations

import itertools
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from .config import paths

# ----------------------------------------------------------------------------- models
PARAM_GRIDS: dict[str, dict[str, list]] = {
    "RandomForest": {
        "n_estimators": [300, 600],
        "max_depth": [None, 14],
        "min_samples_leaf": [1, 3],
        "max_features": [0.33, 0.6],
    },
    "XGBoost": {
        "n_estimators": [300, 700],
        "max_depth": [3, 5],
        "learning_rate": [0.03, 0.08],
        "min_child_weight": [1, 5],
        "subsample": [0.8],
        "colsample_bytree": [0.8],
    },
    "LightGBM": {
        "n_estimators": [300, 700],
        "num_leaves": [15, 31],
        "learning_rate": [0.03, 0.08],
        "min_child_samples": [10, 20],
        "subsample": [0.8],
        "colsample_bytree": [0.8],
    },
}
FAST_GRIDS = {
    "RandomForest": {"n_estimators": [60], "max_depth": [None, 10], "min_samples_leaf": [2], "max_features": [0.5]},
    "XGBoost": {"n_estimators": [80], "max_depth": [3, 5], "learning_rate": [0.1]},
    "LightGBM": {"n_estimators": [80], "num_leaves": [15, 31], "learning_rate": [0.1], "min_child_samples": [10]},
}


def make_model(name: str, params: dict, seed: int = 42):
    if name == "RandomForest":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", RandomForestRegressor(random_state=seed, n_jobs=-1, **params)),
        ])
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=seed, n_jobs=-1, tree_method="hist", **params)
    if name == "LightGBM":
        from lightgbm import LGBMRegressor
        p = dict(params)
        if p.get("subsample", 1.0) < 1.0:
            p.setdefault("subsample_freq", 1)
        return LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1, **p)
    raise ValueError(name)


def expand_grid(grid: dict[str, list]) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


# ----------------------------------------------------------------------------- spatial CV
def spatial_blocks(x: np.ndarray, y: np.ndarray, block_size: float) -> np.ndarray:
    bx = np.floor(np.asarray(x) / block_size).astype(np.int64)
    by = np.floor(np.asarray(y) / block_size).astype(np.int64)
    _, groups = np.unique(np.stack([bx, by], 1), axis=0, return_inverse=True)
    return groups.ravel()


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(np.mean(np.abs(y_pred - y_true) / np.maximum(y_true, 1e-9)) * 100),
        "r2_log": float(r2_score(np.log(y_true), np.log(np.maximum(y_pred, 1e-9)))),
    }


def _fwd(y, log):
    return np.log(y) if log else y


def _inv(y, log):
    return np.exp(y) if log else y


def spatial_cv(name: str, params: dict, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
               n_folds: int = 5, log_target: bool = True, seed: int = 42) -> tuple[dict, np.ndarray]:
    """Spatial block cross-validation. Returns metrics in TL/m2 and out-of-fold predictions."""
    k = int(min(n_folds, len(np.unique(groups))))
    if k < 2:
        raise ValueError("Need at least 2 spatial blocks for cross-validation - reduce block_size_m")
    oof = np.zeros(len(y))
    fold_r2 = []
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        m = make_model(name, params, seed)
        m.fit(X.iloc[tr], _fwd(y[tr], log_target))
        oof[te] = _inv(m.predict(X.iloc[te]), log_target)
        fold_r2.append(r2_score(y[te], oof[te]) if len(te) > 1 else np.nan)
    res = metrics(y, oof)
    res["r2_fold_std"] = float(np.nanstd(fold_r2))
    res["n_folds"] = k
    return res, oof


def tune_and_compare(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, cfg: dict,
                     fast: bool = False, models: list[str] | None = None, log=print) -> dict:
    """Grid search per model (each configuration evaluated with spatial CV)."""
    mc = cfg["modeling"]
    grids = FAST_GRIDS if fast else PARAM_GRIDS
    rows, best = [], {}
    for name in models or list(grids):
        for i, params in enumerate(expand_grid(grids[name])):
            res, oof = spatial_cv(name, params, X, y, groups, mc["n_folds"], mc["log_target"], mc["random_state"])
            rows.append({"model": name, "config": i + 1, "params": json.dumps(params), **res})
            log(f"  {name:<12} cfg {i + 1:>2}  R2={res['r2']:.3f}  RMSE={res['rmse']:.1f} TL/m2  {params}")
            if name not in best or res["rmse"] < best[name]["metrics"]["rmse"]:
                best[name] = {"params": params, "metrics": res, "oof": oof}
    tuning = pd.DataFrame(rows)
    comparison = pd.DataFrame([
        {"model": n, **{k: v for k, v in b["metrics"].items()}, "best_params": json.dumps(b["params"])}
        for n, b in best.items()
    ]).sort_values("rmse").reset_index(drop=True)
    winner = comparison.iloc[0]["model"]
    return {"tuning": tuning, "comparison": comparison, "best": best, "winner": winner}


def fit_final(name: str, params: dict, X: pd.DataFrame, y: np.ndarray, log_target: bool = True, seed: int = 42):
    m = make_model(name, params, seed)
    m.fit(X, _fwd(y, log_target))
    return m


def predict(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    X = X.reindex(columns=bundle["feature_columns"])
    return _inv(bundle["model"].predict(X), bundle["log_target"])


# ----------------------------------------------------------------------------- SHAP
def shap_analysis(bundle: dict, X: pd.DataFrame, out_dir: Path, max_rows: int = 1000) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    model = bundle["model"]
    X = X.reindex(columns=bundle["feature_columns"])
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=0)
    if isinstance(model, Pipeline):
        Xt = pd.DataFrame(model.named_steps["impute"].transform(X), columns=X.columns, index=X.index)
        est = model.named_steps["model"]
    else:
        Xt, est = X, model
    explainer = shap.TreeExplainer(est)
    sv = explainer.shap_values(Xt, check_additivity=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure()
    shap.summary_plot(sv, Xt, show=False, max_display=20)
    plt.title(f"SHAP summary - {bundle['model_name']} (log TL/m2)" if bundle["log_target"] else "SHAP summary")
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=150)
    plt.close("all")
    plt.figure()
    shap.summary_plot(sv, Xt, plot_type="bar", show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_importance_bar.png", dpi=150)
    plt.close("all")
    imp = (pd.DataFrame({"feature": Xt.columns, "mean_abs_shap": np.abs(sv).mean(0)})
           .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    imp.to_csv(out_dir.parent / "shap_importance.csv", index=False)
    # dependence plots for the top 4 features
    for f in imp["feature"].head(4):
        plt.figure()
        shap.dependence_plot(f, sv, Xt, show=False, interaction_index=None)
        plt.tight_layout()
        plt.savefig(out_dir / f"shap_dependence_{f}.png", dpi=130)
        plt.close("all")
    return imp


# ----------------------------------------------------------------------------- registry
def _registry_path(cfg) -> Path:
    return paths(cfg).models / "registry.json"


def load_registry(cfg) -> dict:
    p = _registry_path(cfg)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"current": None, "versions": []}


def save_bundle(cfg: dict, bundle: dict, notes: str = "") -> str:
    reg = load_registry(cfg)
    n = len(reg["versions"]) + 1
    version = f"v{n}"
    created = datetime.now().isoformat(timespec="seconds")
    bundle = {**bundle, "version": version, "created": created}
    fname = f"model_{version}.joblib"
    joblib.dump(bundle, paths(cfg).models / fname, compress=3)
    reg["versions"].append({
        "version": version, "created": created, "file": fname, "model_name": bundle["model_name"],
        "params": bundle["params"], "metrics": bundle["metrics"], "n_samples": bundle["n_samples"],
        "notes": notes,
    })
    reg["current"] = version
    _registry_path(cfg).write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")
    return version


def load_bundle(cfg: dict, version: str | None = None) -> dict | None:
    reg = load_registry(cfg)
    version = version or reg["current"]
    if not version:
        return None
    entry = next(v for v in reg["versions"] if v["version"] == version)
    return joblib.load(paths(cfg).models / entry["file"])

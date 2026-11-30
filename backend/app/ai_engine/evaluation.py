"""Quantamental AI - Walk-Forward Baseline Evaluation Harness (Module B, Step 3.1).

Orchestrates end-to-end walk-forward evaluation of historical baseline models over a
single asset's price series using Step 3.0 anti-leakage infrastructure.

Key design properties:
    - ``evaluate_baselines``: Builds ``FeatureDataset``, runs ``WalkForwardSplitter``
      (with ``val_size=0`` since Step 3.1 baselines perform no validation-based tuning),
      evaluates every model on identical OOS folds, preserves raw predictions, applies
      ``ForecastFloorPolicy`` explicitly, and records flooring counts/percentages.
    - ``RollingVolBaseline`` and ``RollingMeanBaseline`` receive unscaled features/targets;
      ``OLSBaseline`` and ``RidgeBaseline`` receive ``ScaledFoldData`` fitted strictly
      on training rows.
    - ``aggregate_metrics``: Computes both **pooled out-of-sample metrics** (from
      concatenated OOS targets and predictions across all folds) and **macro fold
      averages** (means of per-fold metrics), clearly distinguishing them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

import numpy as np
import pandas as pd

from app.ai_engine.baselines import (
    DEFAULT_MIN_ANNUALIZED_VOL,
    BaselinePredictor,
    ForecastFloorPolicy,
    OLSBaseline,
    RidgeBaseline,
    RollingMeanBaseline,
    RollingVolBaseline,
    apply_volatility_floor,
)
from app.ai_engine.feature_pipeline import FeatureDataset, build_volatility_features
from app.ai_engine.metrics import BaselineMetrics, mae, qlike, r_squared, rmse
from app.ai_engine.splitters import SplitMode, WalkForwardSplitter, scale_fold_features
from app.ai_engine.tree_models import (
    TunedXGBoostVolatilityRegressor,
    XGBoostVolatilityRegressor,
)
from app.core.exceptions import AIEngineException, InsufficientDataError


@runtime_checkable
class SequenceContextPredictor(Protocol):
    """Protocol for sequence models requiring causal feature-only context prior to test_indices."""

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
        """Fit on training data."""

    def predict_with_context(
        self, X_context: pd.DataFrame, test_indices: Sequence[int]
    ) -> np.ndarray:
        """Predict for ``test_indices`` using causal feature-only ``X_context``."""


def _make_default_baselines() -> List[BaselinePredictor]:
    """Return a fresh list of default baselines (new instances to avoid state sharing)."""
    return [
        RollingVolBaseline(window=21),
        RollingVolBaseline(window=63),
        RollingMeanBaseline(window=21),
        OLSBaseline(),
        RidgeBaseline(alpha=1.0),
    ]


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute R² or return NaN if test target has zero variance."""
    try:
        return r_squared(y_true, y_pred)
    except AIEngineException:
        return float("nan")


def _safe_qlike(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute normalized QLIKE or return NaN if inputs violate strict positivity."""
    try:
        return qlike(y_true, y_pred)
    except AIEngineException:
        return float("nan")


def evaluate_baselines(
    asset_prices: Union[pd.Series, pd.DataFrame],
    *,
    benchmark_prices: Optional[Union[pd.Series, pd.DataFrame]] = None,
    volumes: Optional[Union[pd.Series, pd.DataFrame]] = None,
    horizon_days: int = 21,
    train_size: int = 252,
    test_size: int = 63,
    step_size: Optional[int] = None,
    mode: SplitMode = "expanding",
    min_volatility: float = DEFAULT_MIN_ANNUALIZED_VOL,
    baselines: Optional[List[BaselinePredictor]] = None,
) -> Dict[str, List[BaselineMetrics]]:
    """Run walk-forward evaluation of historical baseline volatility models.

    Parameters
    ----------
    asset_prices:
        Adjusted closing prices for the target asset (Series or single-column DataFrame).
    benchmark_prices:
        Optional benchmark prices aligned with ``asset_prices``.
    volumes:
        Optional trading volume Series aligned with ``asset_prices``.
    horizon_days:
        Forward realized volatility horizon in trading days. Default: 21.
    train_size:
        Number of training samples per fold. Default: 252.
    test_size:
        Number of test samples per fold. Default: 63.
    step_size:
        Advance per fold. Defaults to ``test_size``.
    mode:
        ``"expanding"`` or ``"rolling"`` window. Default: ``"expanding"``.
    min_volatility:
        Explicit positive annualized volatility floor applied in post-processing
        (default: ``1e-3``, i.e. 0.1% annualized volatility). Raw predictions are
        also preserved and evaluated separately.
    baselines:
        List of ``BaselinePredictor`` instances with unique ``model_name``s.

    Returns
    -------
    Dict[str, List[BaselineMetrics]]
        Mapping from ``model_name`` to per-fold ``BaselineMetrics``.
    """
    if baselines is None:
        baselines = _make_default_baselines()

    if not baselines:
        raise AIEngineException("evaluate_baselines: baselines list must not be empty.")

    # Reject duplicate model names explicitly
    seen_names: set[str] = set()
    for b in baselines:
        if b.model_name in seen_names:
            raise AIEngineException(
                f"evaluate_baselines: duplicate model_name '{b.model_name}' in baselines list.",
                details={"duplicate_model_name": b.model_name},
            )
        seen_names.add(b.model_name)

    # Validate floor policy upfront
    floor_policy = ForecastFloorPolicy(min_volatility=min_volatility)

    dataset: FeatureDataset = build_volatility_features(
        asset_prices,
        benchmark_prices=benchmark_prices,
        volumes=volumes,
        horizon_days=horizon_days,
    )

    X: pd.DataFrame = dataset.X
    y: pd.Series = dataset.y

    splitter = WalkForwardSplitter(
        mode=mode,
        train_size=train_size,
        test_size=test_size,
        val_size=0,
        step_size=step_size,
        horizon_days=horizon_days,
    )

    results: Dict[str, List[BaselineMetrics]] = {b.model_name: [] for b in baselines}

    _feature_extractors = (
        RollingVolBaseline,
        RollingMeanBaseline,
        XGBoostVolatilityRegressor,
        TunedXGBoostVolatilityRegressor,
    )
    _regression_models = (OLSBaseline, RidgeBaseline)

    n_folds = 0
    for fold in splitter.split(X, y):
        n_folds += 1
        train_idx = fold.train_indices.tolist()
        test_idx = fold.test_indices.tolist()

        X_train_raw = X.iloc[train_idx]
        y_train_raw = y.iloc[train_idx]
        X_test_raw = X.iloc[test_idx]
        y_test_arr = np.asarray(y.iloc[test_idx], dtype=np.float64)

        scaled = scale_fold_features(X, y, fold)

        for model in baselines:
            if isinstance(model, SequenceContextPredictor):
                model.fit(X_train_raw, y_train_raw)
                # Supply feature-only causal history up to the end of the test fold;
                # never supply test or purge-period target values.
                X_context = X.iloc[: test_idx[-1] + 1]
                raw_preds = model.predict_with_context(X_context, test_idx)
            elif isinstance(model, _feature_extractors):
                model.fit(X_train_raw, y_train_raw)
                raw_preds = model.predict(X_test_raw)
            elif isinstance(model, _regression_models):
                model.fit(scaled.X_train, scaled.y_train)
                raw_preds = model.predict(scaled.X_test)
            else:
                model.fit(X_train_raw, y_train_raw)
                raw_preds = model.predict(X_test_raw)

            post = apply_volatility_floor(
                raw_preds, min_volatility=floor_policy.min_volatility
            )

            fold_metrics = BaselineMetrics(
                model_name=model.model_name,
                rmse=rmse(y_test_arr, post.predictions),
                mae_val=mae(y_test_arr, post.predictions),
                r2=_safe_r2(y_test_arr, post.predictions),
                qlike_val=_safe_qlike(y_test_arr, post.predictions),
                n_samples=len(test_idx),
                horizon_days=horizon_days,
                fold_id=fold.fold_id,
                test_start_date=str(fold.test_start_date.date()),
                test_end_date=str(fold.test_end_date.date()),
                raw_rmse=rmse(y_test_arr, post.raw_predictions),
                raw_mae=mae(y_test_arr, post.raw_predictions),
                raw_r2=_safe_r2(y_test_arr, post.raw_predictions),
                n_floored=post.n_floored,
                floored_pct=post.floored_pct,
                oos_dates=tuple(pd.Timestamp(ts).isoformat() for ts in X.index[test_idx]),
                oos_y_true=tuple(float(v) for v in y_test_arr),
                oos_y_pred_raw=tuple(float(v) for v in post.raw_predictions),
                oos_y_pred_processed=tuple(float(v) for v in post.predictions),
            )
            results[model.model_name].append(fold_metrics)

    if n_folds == 0:
        raise InsufficientDataError(
            "evaluate_baselines: no folds were generated. "
            "Increase the number of samples or reduce train_size/test_size.",
            details={"train_size": train_size, "test_size": test_size, "n_samples": len(X)},
        )

    return results


def aggregate_metrics(
    fold_results: Dict[str, List[BaselineMetrics]],
) -> pd.DataFrame:
    """Aggregate per-fold ``BaselineMetrics`` into pooled OOS and macro fold-averaged metrics.

    Verifies strict OOS observation identity across all models:
        - Complete OOS metadata (``oos_dates``, ``oos_y_true``, ``oos_y_pred_raw``,
          ``oos_y_pred_processed`` each matching ``n_samples``).
        - Consistent ``horizon_days`` and strictly ordered ``fold_id`` sequences.
        - No duplicate or overlapping OOS timestamps across folds.
        - Identical OOS date sequences and target observations across every model.

    Returns
    -------
    pd.DataFrame
        One row per model, sorted by ``pooled_rmse`` ascending.
    """
    if not fold_results:
        raise AIEngineException("aggregate_metrics: fold_results is empty.")

    reference_y: Optional[np.ndarray] = None
    reference_dates: Optional[tuple[str, ...]] = None
    reference_fold_ids: Optional[tuple[int, ...]] = None
    reference_horizon: Optional[int] = None
    rows = []

    for model_name, fold_list in fold_results.items():
        if not fold_list:
            raise AIEngineException(
                f"aggregate_metrics: model '{model_name}' has no fold results."
            )

        horizon_days = fold_list[0].horizon_days
        fold_ids = tuple(f.fold_id for f in fold_list)
        if len(fold_ids) > 1 and any(
            fold_ids[i] <= fold_ids[i - 1] for i in range(1, len(fold_ids))
        ):
            raise AIEngineException(
                f"aggregate_metrics: model '{model_name}' fold_ids are not strictly increasing: {fold_ids}."
            )

        for f in fold_list:
            if f.n_samples < 1:
                raise AIEngineException(
                    f"aggregate_metrics: model '{model_name}' fold {f.fold_id} has n_samples={f.n_samples}."
                )
            if f.horizon_days != horizon_days:
                raise AIEngineException(
                    f"aggregate_metrics: model '{model_name}' has inconsistent horizon_days "
                    f"({f.horizon_days} vs {horizon_days})."
                )
            if (
                len(f.oos_dates) != f.n_samples
                or len(f.oos_y_true) != f.n_samples
                or len(f.oos_y_pred_raw) != f.n_samples
                or len(f.oos_y_pred_processed) != f.n_samples
            ):
                raise AIEngineException(
                    f"aggregate_metrics: model '{model_name}' fold {f.fold_id} has incomplete or "
                    "mismatched OOS observation metadata/array lengths."
                )

        dates_all = tuple(d for f in fold_list for d in f.oos_dates)
        if len(set(dates_all)) != len(dates_all):
            raise AIEngineException(
                f"aggregate_metrics: model '{model_name}' contains duplicate OOS timestamps."
            )
        parsed_dates = pd.DatetimeIndex(dates_all)
        if not parsed_dates.is_monotonic_increasing:
            raise AIEngineException(
                f"aggregate_metrics: model '{model_name}' OOS timestamps are overlapping or out of order."
            )

        y_all = np.concatenate([np.asarray(f.oos_y_true, dtype=np.float64) for f in fold_list])
        raw_all = np.concatenate(
            [np.asarray(f.oos_y_pred_raw, dtype=np.float64) for f in fold_list]
        )
        proc_all = np.concatenate(
            [np.asarray(f.oos_y_pred_processed, dtype=np.float64) for f in fold_list]
        )

        if reference_horizon is None:
            reference_horizon = horizon_days
        elif horizon_days != reference_horizon:
            raise AIEngineException(
                f"aggregate_metrics: model '{model_name}' horizon_days ({horizon_days}) "
                f"does not match reference ({reference_horizon})."
            )

        if reference_fold_ids is None:
            reference_fold_ids = fold_ids
        elif fold_ids != reference_fold_ids:
            raise AIEngineException(
                f"aggregate_metrics: model '{model_name}' fold_ids {fold_ids} "
                f"do not match reference {reference_fold_ids}."
            )

        if reference_dates is None:
            reference_dates = dates_all
        elif dates_all != reference_dates:
            raise AIEngineException(
                f"aggregate_metrics: model '{model_name}' OOS dates do not match "
                "the reference model's OOS dates."
            )

        if reference_y is None:
            reference_y = y_all
        elif len(y_all) != len(reference_y) or not np.allclose(
            y_all, reference_y, rtol=1e-14, atol=1e-14
        ):
            raise AIEngineException(
                f"aggregate_metrics: model '{model_name}' OOS target observations do not match "
                "the reference model's OOS target observations."
            )

        rmse_vals = [f.rmse for f in fold_list]
        mae_vals = [f.mae_val for f in fold_list]
        r2_vals = [f.r2 for f in fold_list]
        qlike_vals = [f.qlike_val for f in fold_list]
        total_samples = sum(f.n_samples for f in fold_list)
        total_floored = sum(f.n_floored for f in fold_list)
        floored_pct = float(100.0 * total_floored / total_samples) if total_samples > 0 else 0.0

        macro_rmse = float(np.nanmean(rmse_vals))
        macro_mae = float(np.nanmean(mae_vals))
        macro_r2 = float(np.nanmean(r2_vals)) if not np.all(np.isnan(r2_vals)) else float("nan")
        macro_qlike = (
            float(np.nanmean(qlike_vals)) if not np.all(np.isnan(qlike_vals)) else float("nan")
        )

        pooled_rmse = rmse(y_all, proc_all)
        pooled_mae = mae(y_all, proc_all)
        pooled_r2 = _safe_r2(y_all, proc_all)
        pooled_qlike = _safe_qlike(y_all, proc_all)

        raw_pooled_rmse = rmse(y_all, raw_all)
        raw_pooled_mae = mae(y_all, raw_all)
        raw_pooled_r2 = _safe_r2(y_all, raw_all)

        rows.append(
            {
                "model_name": model_name,
                "pooled_rmse": pooled_rmse,
                "pooled_mae": pooled_mae,
                "pooled_r2": pooled_r2,
                "pooled_qlike": pooled_qlike,
                "raw_pooled_rmse": raw_pooled_rmse,
                "raw_pooled_mae": raw_pooled_mae,
                "raw_pooled_r2": raw_pooled_r2,
                "macro_rmse": macro_rmse,
                "macro_mae": macro_mae,
                "macro_r2": macro_r2,
                "macro_qlike": macro_qlike,
                "n_floored": total_floored,
                "floored_pct": floored_pct,
                "n_folds": len(fold_list),
                "total_samples": total_samples,
                "horizon_days": horizon_days,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values("pooled_rmse", ascending=True).reset_index(drop=True)
    return df


STAGE1_BASELINE_NAMES: Tuple[str, ...] = (
    "rolling_vol_21d",
    "rolling_vol_63d",
    "rolling_mean_21d",
    "ols",
    "ridge_alpha_1",
)
# Guardrail thresholds for Gate 3.2:
# - MAE deterioration <= +5.0% prevents RMSE wins achieved by distorting typical absolute errors.
# - Normalized QLIKE deterioration <= +0.05 prevents variance-ratio / tail calibration collapse.
DEFAULT_GATE32_MAX_MAE_DETERIORATION_PCT: float = 5.0
DEFAULT_GATE32_MAX_QLIKE_DETERIORATION: float = 0.05
_GATE32_TARGET_RTOL: float = 1e-12
_GATE32_TARGET_ATOL: float = 1e-12
_GATE32_REQUIRED_SUMMARY_COLS: Tuple[str, ...] = (
    "model_name",
    "pooled_rmse",
    "pooled_mae",
    "pooled_qlike",
    "pooled_r2",
    "floored_pct",
)


@dataclass(frozen=True)
class Gate32Report:
    """Gate 3.2 comparison summary between Stage 2 XGBoost and Phase 3.1 baselines."""

    xgb_model_name: str
    best_baseline_name: str
    baseline_names: Tuple[str, ...]
    xgb_pooled_rmse: float
    best_baseline_pooled_rmse: float
    rmse_improvement_pct: float
    primary_rmse_improved: bool
    xgb_pooled_mae: float
    best_baseline_pooled_mae: float
    mae_deterioration_pct: float
    mae_guardrail_passed: bool
    xgb_pooled_qlike: float
    best_baseline_pooled_qlike: float
    qlike_deterioration: float
    qlike_guardrail_passed: bool
    xgb_pooled_r2: float
    xgb_floored_pct: float
    fold_win_rate: float
    n_folds: int
    gate_passed: bool


def evaluate_stage2_gate(
    fold_results: Dict[str, List[BaselineMetrics]],
    summary_df: pd.DataFrame,
    *,
    xgb_model_name: str = "xgboost_tuned",
    baseline_names: Optional[Sequence[str]] = None,
    max_mae_deterioration_pct: float = DEFAULT_GATE32_MAX_MAE_DETERIORATION_PCT,
    max_qlike_deterioration: float = DEFAULT_GATE32_MAX_QLIKE_DETERIORATION,
) -> Gate32Report:
    """Evaluate Gate 3.2 criteria comparing XGBoost exclusively against Phase 3.1 baselines.

    Primary criterion:
        ``xgb_pooled_rmse < best_baseline_pooled_rmse``
    Guardrails (preventing primary RMSE pass when secondary calibration degrades;
    both guardrails compare against the same best Stage 1 baseline selected by
    ``pooled_rmse``):
        - ``mae_deterioration_pct <= max_mae_deterioration_pct`` (default +5.0%)
        - ``qlike_deterioration <= max_qlike_deterioration`` (default +0.05;
          non-finite QLIKE on either XGBoost or the comparator fails safely)
    """
    if (
        isinstance(max_mae_deterioration_pct, bool)
        or not np.isfinite(float(max_mae_deterioration_pct))
        or float(max_mae_deterioration_pct) < 0.0
    ):
        raise AIEngineException("max_mae_deterioration_pct must be finite and >= 0.")
    if (
        isinstance(max_qlike_deterioration, bool)
        or not np.isfinite(float(max_qlike_deterioration))
        or float(max_qlike_deterioration) < 0.0
    ):
        raise AIEngineException("max_qlike_deterioration must be finite and >= 0.")

    resolved_baselines = (
        STAGE1_BASELINE_NAMES if baseline_names is None else tuple(baseline_names)
    )
    if not resolved_baselines or len(set(resolved_baselines)) != len(resolved_baselines):
        raise AIEngineException(
            "evaluate_stage2_gate: baseline_names must be non-empty and unique."
        )
    if xgb_model_name in resolved_baselines:
        raise AIEngineException(
            f"evaluate_stage2_gate: '{xgb_model_name}' cannot be included in baseline_names."
        )
    for b_name in resolved_baselines:
        if b_name.startswith("xgboost"):
            raise AIEngineException(
                f"evaluate_stage2_gate: Stage 2 model '{b_name}' must not be used as a Stage 1 baseline."
            )

    missing_cols = [c for c in _GATE32_REQUIRED_SUMMARY_COLS if c not in summary_df.columns]
    if missing_cols:
        raise AIEngineException(
            f"evaluate_stage2_gate: summary_df missing required columns: {missing_cols}."
        )
    if summary_df["model_name"].duplicated().any():
        raise AIEngineException(
            "evaluate_stage2_gate: summary_df contains duplicate model_name rows."
        )

    required_models = (xgb_model_name, *resolved_baselines)
    for m_name in required_models:
        if m_name not in fold_results:
            raise AIEngineException(
                f"evaluate_stage2_gate: required model '{m_name}' missing from fold_results."
            )
        matching_rows = summary_df[summary_df["model_name"] == m_name]
        if len(matching_rows) != 1:
            raise AIEngineException(
                f"evaluate_stage2_gate: expected exactly 1 summary_df row for '{m_name}', "
                f"found {len(matching_rows)}."
            )
        row_m = matching_rows.iloc[0]
        for metric_col in ("pooled_rmse", "pooled_mae"):
            val_m = float(row_m[metric_col])
            if not np.isfinite(val_m) or val_m < 0.0:
                raise AIEngineException(
                    f"evaluate_stage2_gate: '{m_name}' has invalid {metric_col}={val_m!r}."
                )

    xgb_folds = fold_results[xgb_model_name]
    if not xgb_folds:
        raise AIEngineException(f"evaluate_stage2_gate: '{xgb_model_name}' has no folds.")

    for m_name in required_models:
        for f in fold_results[m_name]:
            if f.n_samples < 1:
                raise AIEngineException(
                    f"evaluate_stage2_gate: model '{m_name}' fold {f.fold_id} has n_samples={f.n_samples}."
                )
            if len(f.oos_dates) != f.n_samples:
                raise AIEngineException(
                    f"evaluate_stage2_gate: model '{m_name}' fold {f.fold_id} has incomplete "
                    f"oos_dates ({len(f.oos_dates)} != n_samples={f.n_samples})."
                )
            if len(f.oos_y_true) != f.n_samples:
                raise AIEngineException(
                    f"evaluate_stage2_gate: model '{m_name}' fold {f.fold_id} has incomplete "
                    f"oos_y_true ({len(f.oos_y_true)} != n_samples={f.n_samples})."
                )
            if not np.all(np.isfinite(np.asarray(f.oos_y_true, dtype=np.float64))):
                raise AIEngineException(
                    f"evaluate_stage2_gate: model '{m_name}' fold {f.fold_id} contains non-finite oos_y_true."
                )

    for b_name in resolved_baselines:
        b_folds = fold_results[b_name]
        if len(b_folds) != len(xgb_folds):
            raise AIEngineException(
                f"evaluate_stage2_gate: baseline '{b_name}' fold count ({len(b_folds)}) "
                f"does not match '{xgb_model_name}' ({len(xgb_folds)})."
            )
        for xf, bf in zip(xgb_folds, b_folds):
            if bf.fold_id != xf.fold_id:
                raise AIEngineException(
                    f"evaluate_stage2_gate: baseline '{b_name}' fold_id {bf.fold_id} "
                    f"does not match '{xgb_model_name}' fold_id {xf.fold_id}."
                )
            if bf.n_samples != xf.n_samples:
                raise AIEngineException(
                    f"evaluate_stage2_gate: baseline '{b_name}' fold {bf.fold_id} "
                    f"n_samples={bf.n_samples} != {xf.n_samples}."
                )
            if bf.horizon_days != xf.horizon_days:
                raise AIEngineException(
                    f"evaluate_stage2_gate: baseline '{b_name}' fold {bf.fold_id} "
                    f"horizon_days={bf.horizon_days} != {xf.horizon_days}."
                )
            if bf.oos_dates != xf.oos_dates:
                raise AIEngineException(
                    f"evaluate_stage2_gate: baseline '{b_name}' fold {bf.fold_id} "
                    f"oos_dates do not match '{xgb_model_name}'."
                )
            if len(bf.oos_y_true) != len(xf.oos_y_true) or not np.allclose(
                np.asarray(bf.oos_y_true, dtype=np.float64),
                np.asarray(xf.oos_y_true, dtype=np.float64),
                rtol=_GATE32_TARGET_RTOL,
                atol=_GATE32_TARGET_ATOL,
            ):
                raise AIEngineException(
                    f"evaluate_stage2_gate: baseline '{b_name}' fold {bf.fold_id} "
                    f"oos_y_true targets do not match '{xgb_model_name}'."
                )

    base_df = summary_df[summary_df["model_name"].isin(resolved_baselines)]
    best_base_row = base_df.sort_values("pooled_rmse", ascending=True).iloc[0]
    xgb_row = summary_df[summary_df["model_name"] == xgb_model_name].iloc[0]

    best_base_name = str(best_base_row["model_name"])
    best_base_rmse = float(best_base_row["pooled_rmse"])
    xgb_rmse = float(xgb_row["pooled_rmse"])
    improvement_pct = (
        100.0 * (best_base_rmse - xgb_rmse) / best_base_rmse
        if best_base_rmse > 0.0
        else 0.0
    )
    primary_rmse_improved = bool(xgb_rmse < best_base_rmse)

    best_base_mae = float(best_base_row["pooled_mae"])
    xgb_mae = float(xgb_row["pooled_mae"])
    mae_det_pct = (
        100.0 * (xgb_mae - best_base_mae) / best_base_mae
        if best_base_mae > 0.0
        else (0.0 if xgb_mae == 0.0 else float("inf"))
    )
    mae_guardrail_passed = bool(
        np.isfinite(xgb_mae) and mae_det_pct <= float(max_mae_deterioration_pct)
    )

    best_base_qlike = float(best_base_row["pooled_qlike"])
    xgb_qlike = float(xgb_row["pooled_qlike"])
    qlike_det = xgb_qlike - best_base_qlike
    qlike_guardrail_passed = bool(
        np.isfinite(xgb_qlike)
        and np.isfinite(best_base_qlike)
        and qlike_det <= float(max_qlike_deterioration)
    )

    n_folds = len(xgb_folds)
    wins = 0
    for idx in range(n_folds):
        fold_best_base_rmse = min(fold_results[b][idx].rmse for b in resolved_baselines)
        if xgb_folds[idx].rmse < fold_best_base_rmse:
            wins += 1

    gate_passed = bool(
        primary_rmse_improved and mae_guardrail_passed and qlike_guardrail_passed
    )

    return Gate32Report(
        xgb_model_name=xgb_model_name,
        best_baseline_name=best_base_name,
        baseline_names=resolved_baselines,
        xgb_pooled_rmse=xgb_rmse,
        best_baseline_pooled_rmse=best_base_rmse,
        rmse_improvement_pct=float(improvement_pct),
        primary_rmse_improved=primary_rmse_improved,
        xgb_pooled_mae=xgb_mae,
        best_baseline_pooled_mae=best_base_mae,
        mae_deterioration_pct=float(mae_det_pct),
        mae_guardrail_passed=mae_guardrail_passed,
        xgb_pooled_qlike=xgb_qlike,
        best_baseline_pooled_qlike=best_base_qlike,
        qlike_deterioration=float(qlike_det),
        qlike_guardrail_passed=qlike_guardrail_passed,
        xgb_pooled_r2=float(xgb_row["pooled_r2"]),
        xgb_floored_pct=float(xgb_row["floored_pct"]),
        fold_win_rate=float(wins / n_folds),
        n_folds=n_folds,
        gate_passed=gate_passed,
    )


STAGE3_COMPARATOR_NAMES: Tuple[str, ...] = (
    *STAGE1_BASELINE_NAMES,
    "xgboost_fixed",
    "xgboost_tuned",
)


@dataclass(frozen=True)
class Gate33Report:
    """Gate 3.3 comparison summary between Stage 3 LSTM and Stages 3.1 + 3.2."""

    lstm_model_name: str
    best_comparator_name: str
    comparator_names: Tuple[str, ...]
    lstm_pooled_rmse: float
    best_comparator_pooled_rmse: float
    rmse_improvement_pct: float
    primary_rmse_improved: bool
    lstm_pooled_mae: float
    best_comparator_pooled_mae: float
    mae_deterioration_pct: float
    mae_guardrail_passed: bool
    lstm_pooled_qlike: float
    best_comparator_pooled_qlike: float
    qlike_deterioration: float
    qlike_guardrail_passed: bool
    lstm_pooled_r2: float
    lstm_floored_pct: float
    fold_win_rate: float
    n_folds: int
    gate_passed: bool


def evaluate_stage3_gate(
    fold_results: Dict[str, List[BaselineMetrics]],
    summary_df: pd.DataFrame,
    *,
    lstm_model_name: str = "lstm_vol",
    comparator_names: Optional[Sequence[str]] = None,
    max_mae_deterioration_pct: float = DEFAULT_GATE32_MAX_MAE_DETERIORATION_PCT,
    max_qlike_deterioration: float = DEFAULT_GATE32_MAX_QLIKE_DETERIORATION,
) -> Gate33Report:
    """Evaluate Gate 3.3 comparing LSTM against all Stage 3.1 baselines and Stage 3.2 XGBoost."""
    if (
        isinstance(max_mae_deterioration_pct, bool)
        or not np.isfinite(float(max_mae_deterioration_pct))
        or float(max_mae_deterioration_pct) < 0.0
    ):
        raise AIEngineException("max_mae_deterioration_pct must be finite and >= 0.")
    if (
        isinstance(max_qlike_deterioration, bool)
        or not np.isfinite(float(max_qlike_deterioration))
        or float(max_qlike_deterioration) < 0.0
    ):
        raise AIEngineException("max_qlike_deterioration must be finite and >= 0.")

    resolved_comparators = (
        STAGE3_COMPARATOR_NAMES if comparator_names is None else tuple(comparator_names)
    )
    if not resolved_comparators or len(set(resolved_comparators)) != len(resolved_comparators):
        raise AIEngineException(
            "evaluate_stage3_gate: comparator_names must be non-empty and unique."
        )
    if lstm_model_name in resolved_comparators:
        raise AIEngineException(
            f"evaluate_stage3_gate: '{lstm_model_name}' cannot be included in comparator_names."
        )

    missing_cols = [c for c in _GATE32_REQUIRED_SUMMARY_COLS if c not in summary_df.columns]
    if missing_cols:
        raise AIEngineException(
            f"evaluate_stage3_gate: summary_df missing required columns: {missing_cols}."
        )
    if summary_df["model_name"].duplicated().any():
        raise AIEngineException(
            "evaluate_stage3_gate: summary_df contains duplicate model_name rows."
        )

    required_models = (lstm_model_name, *resolved_comparators)
    for m_name in required_models:
        if m_name not in fold_results:
            raise AIEngineException(
                f"evaluate_stage3_gate: required model '{m_name}' missing from fold_results."
            )
        matching_rows = summary_df[summary_df["model_name"] == m_name]
        if len(matching_rows) != 1:
            raise AIEngineException(
                f"evaluate_stage3_gate: expected exactly 1 summary_df row for '{m_name}', "
                f"found {len(matching_rows)}."
            )
        row_m = matching_rows.iloc[0]
        for metric_col in ("pooled_rmse", "pooled_mae"):
            val_m = float(row_m[metric_col])
            if not np.isfinite(val_m) or val_m < 0.0:
                raise AIEngineException(
                    f"evaluate_stage3_gate: '{m_name}' has invalid {metric_col}={val_m!r}."
                )

    lstm_folds = fold_results[lstm_model_name]
    if not lstm_folds:
        raise AIEngineException(f"evaluate_stage3_gate: '{lstm_model_name}' has no folds.")

    for m_name in required_models:
        for f in fold_results[m_name]:
            if (
                f.n_samples < 1
                or len(f.oos_dates) != f.n_samples
                or len(f.oos_y_true) != f.n_samples
                or len(f.oos_y_pred_processed) != f.n_samples
            ):
                raise AIEngineException(
                    f"evaluate_stage3_gate: model '{m_name}' fold {f.fold_id} has incomplete OOS metadata."
                )
            if not np.all(np.isfinite(np.asarray(f.oos_y_true, dtype=np.float64))):
                raise AIEngineException(
                    f"evaluate_stage3_gate: model '{m_name}' fold {f.fold_id} has non-finite oos_y_true."
                )
            if not np.all(np.isfinite(np.asarray(f.oos_y_pred_processed, dtype=np.float64))):
                raise AIEngineException(
                    f"evaluate_stage3_gate: model '{m_name}' fold {f.fold_id} has non-finite oos_y_pred_processed."
                )

    for c_name in resolved_comparators:
        c_folds = fold_results[c_name]
        if len(c_folds) != len(lstm_folds):
            raise AIEngineException(
                f"evaluate_stage3_gate: comparator '{c_name}' fold count does not match '{lstm_model_name}'."
            )
        for lf, cf in zip(lstm_folds, c_folds):
            if (
                cf.fold_id != lf.fold_id
                or cf.n_samples != lf.n_samples
                or cf.horizon_days != lf.horizon_days
                or cf.oos_dates != lf.oos_dates
                or not np.allclose(
                    np.asarray(cf.oos_y_true, dtype=np.float64),
                    np.asarray(lf.oos_y_true, dtype=np.float64),
                    rtol=_GATE32_TARGET_RTOL,
                    atol=_GATE32_TARGET_ATOL,
                )
            ):
                raise AIEngineException(
                    f"evaluate_stage3_gate: comparator '{c_name}' fold {cf.fold_id} OOS identity mismatch."
                )

    for m_name in required_models:
        folds_m = fold_results[m_name]
        y_all_m = np.concatenate([np.asarray(f.oos_y_true, dtype=np.float64) for f in folds_m])
        proc_all_m = np.concatenate(
            [np.asarray(f.oos_y_pred_processed, dtype=np.float64) for f in folds_m]
        )
        total_samples_m = sum(f.n_samples for f in folds_m)
        total_floored_m = sum(f.n_floored for f in folds_m)
        expected_metrics = {
            "pooled_rmse": rmse(y_all_m, proc_all_m),
            "pooled_mae": mae(y_all_m, proc_all_m),
            "pooled_r2": _safe_r2(y_all_m, proc_all_m),
            "pooled_qlike": _safe_qlike(y_all_m, proc_all_m),
            "floored_pct": float(100.0 * total_floored_m / total_samples_m)
            if total_samples_m > 0
            else 0.0,
        }
        row_m = summary_df[summary_df["model_name"] == m_name].iloc[0]
        for metric_col, expected_val in expected_metrics.items():
            summary_val = float(row_m[metric_col])
            if np.isnan(expected_val) and np.isnan(summary_val):
                continue
            if not (
                np.isfinite(expected_val)
                and np.isfinite(summary_val)
                and np.isclose(summary_val, expected_val, rtol=1e-9, atol=1e-9)
            ):
                raise AIEngineException(
                    f"evaluate_stage3_gate: summary_df {metric_col}={summary_val!r} for '{m_name}' "
                    f"is inconsistent with fold_results ({expected_val!r})."
                )

    comp_df = summary_df[summary_df["model_name"].isin(resolved_comparators)]
    best_comp_row = comp_df.sort_values("pooled_rmse", ascending=True).iloc[0]
    lstm_row = summary_df[summary_df["model_name"] == lstm_model_name].iloc[0]

    best_comp_name = str(best_comp_row["model_name"])
    best_comp_rmse = float(best_comp_row["pooled_rmse"])
    lstm_rmse = float(lstm_row["pooled_rmse"])
    improvement_pct = (
        100.0 * (best_comp_rmse - lstm_rmse) / best_comp_rmse
        if best_comp_rmse > 0.0
        else 0.0
    )
    primary_rmse_improved = bool(lstm_rmse < best_comp_rmse)

    best_comp_mae = float(best_comp_row["pooled_mae"])
    lstm_mae = float(lstm_row["pooled_mae"])
    mae_det_pct = (
        100.0 * (lstm_mae - best_comp_mae) / best_comp_mae
        if best_comp_mae > 0.0
        else (0.0 if lstm_mae == 0.0 else float("inf"))
    )
    mae_guardrail_passed = bool(
        np.isfinite(lstm_mae) and mae_det_pct <= float(max_mae_deterioration_pct)
    )

    best_comp_qlike = float(best_comp_row["pooled_qlike"])
    lstm_qlike = float(lstm_row["pooled_qlike"])
    qlike_det = lstm_qlike - best_comp_qlike
    qlike_guardrail_passed = bool(
        np.isfinite(lstm_qlike)
        and np.isfinite(best_comp_qlike)
        and qlike_det <= float(max_qlike_deterioration)
    )

    n_folds = len(lstm_folds)
    wins = sum(
        1
        for idx in range(n_folds)
        if lstm_folds[idx].rmse < min(fold_results[c][idx].rmse for c in resolved_comparators)
    )
    gate_passed = bool(
        primary_rmse_improved and mae_guardrail_passed and qlike_guardrail_passed
    )

    return Gate33Report(
        lstm_model_name=lstm_model_name,
        best_comparator_name=best_comp_name,
        comparator_names=resolved_comparators,
        lstm_pooled_rmse=lstm_rmse,
        best_comparator_pooled_rmse=best_comp_rmse,
        rmse_improvement_pct=float(improvement_pct),
        primary_rmse_improved=primary_rmse_improved,
        lstm_pooled_mae=lstm_mae,
        best_comparator_pooled_mae=best_comp_mae,
        mae_deterioration_pct=float(mae_det_pct),
        mae_guardrail_passed=mae_guardrail_passed,
        lstm_pooled_qlike=lstm_qlike,
        best_comparator_pooled_qlike=best_comp_qlike,
        qlike_deterioration=float(qlike_det),
        qlike_guardrail_passed=qlike_guardrail_passed,
        lstm_pooled_r2=float(lstm_row["pooled_r2"]),
        lstm_floored_pct=float(lstm_row["floored_pct"]),
        fold_win_rate=float(wins / n_folds),
        n_folds=n_folds,
        gate_passed=gate_passed,
    )

"""Quantamental AI - Phase 3.5 Risk Signals Integration Adapter (Module B).

Assembles strictly causal outputs from staged Phase 3 AI models into an immutable,
JSON-serializable ``RiskSignalBundle`` while maintaining complete mathematical
isolation from the Phase 2 deterministic portfolio engine:

    - Stage 3.1: ``RollingVolBaseline``, ``RollingMeanBaseline``, and
      ``ScaledBaselineAdapter`` wrapping fold-fitted ``OLSBaseline`` / ``RidgeBaseline``.
    - Stage 3.2: ``XGBoostVolatilityRegressor`` / ``TunedXGBoostVolatilityRegressor``
      plus single-row ``TreeSHAP`` local attribution.
    - Stage 3.3: ``LSTMVolatilityForecaster`` via causal ``predict_with_context()``.
    - Stage 3.4: ``GaussianHMMRegimeDetector`` via causal ``filter_with_context()``
      (never smoothed posteriors) and opt-in derived ``HMMImpliedVolatilityForecaster``.

Gate & Aggregation Integrity:
    - Stage 1 reference baselines use ``gate_passed=None`` paired with
      ``is_reference_baseline=True``.
    - Stage 2 and Stage 3 preserve actual empirical gate outcomes verbatim.
    - Stage 4 HMM uses ``gate_passed=None`` unless a separate documented gate exists.
    - Cross-model dispersion uses population standard deviation (``ddof=0``) over
      available native forecasts only, without heuristic ensemble weights.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from datetime import date
import importlib.metadata
import json
import math
import platform
from types import MappingProxyType
from typing import Any, Dict, Generic, List, Literal, Mapping, Optional, Sequence, Tuple, TypeVar, Union, cast

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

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
from app.ai_engine.evaluation import (
    DEFAULT_GATE32_MAX_MAE_DETERIORATION_PCT,
    DEFAULT_GATE32_MAX_QLIKE_DETERIORATION,
    Gate32Report,
    Gate33Report,
    SequenceContextPredictor,
)
from app.ai_engine.explainability import LocalShapExplanation, explain_single_prediction
from app.ai_engine.feature_pipeline import DEFAULT_HORIZON_DAYS, FeatureDataset
from app.ai_engine.regime_detection import (
    ConvergenceStatus,
    GaussianHMMRegimeDetector,
    HMMImpliedVolatilityForecaster,
)
from app.ai_engine.registry import ModelManifest
from app.ai_engine.splitters import ScaledFoldData
from app.ai_engine.tree_models import (
    TunedXGBoostVolatilityRegressor,
    XGBoostVolatilityRegressor,
)
from app.core.exceptions import (
    AIEngineException,
    ArtifactIntegrityError,
    DataLeakageError,
    InsufficientDataError,
    ModelConvergenceError,
)
from app.portfolio_engine.efficient_frontier import EfficientFrontierResult
from app.portfolio_engine.optimizer import OptimizationResult
from app.portfolio_engine.tangency import TangencyOptimizationResult


SlotStatus = Literal[
    "AVAILABLE",
    "UNAVAILABLE",
    "FAILED",
    "HORIZON_MISMATCH",
    "UNVERIFIED_CONVERGENCE",
    "DATA_LEAKAGE_REJECTED",
]
ModelStage = Literal[
    "STAGE_1_BASELINE",
    "STAGE_2_XGBOOST",
    "STAGE_3_LSTM",
    "STAGE_4_HMM_DERIVED",
]
AggregationPolicy = Literal["NONE", "BEST_VALIDATED_GATE"]

Phase2PortfolioResult = Union[
    OptimizationResult,
    TangencyOptimizationResult,
    EfficientFrontierResult,
]
TPortfolioResult = TypeVar(
    "TPortfolioResult",
    OptimizationResult,
    TangencyOptimizationResult,
    EfficientFrontierResult,
)


def _require_positive_int(val: Any, name: str, *, min_value: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_value:
        raise AIEngineException(f"{name} must be an integer >= {min_value}, got {val!r}.")
    return val


def _require_non_empty_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise AIEngineException(f"{name} must be a non-empty string, got {val!r}.")
    return val


def _parse_boundary_timestamp(raw: str, name: str) -> Tuple[pd.Timestamp, bool]:
    """Parse an ISO date or datetime boundary string, returning (Timestamp, is_date_only)."""
    _require_non_empty_str(raw, name)
    is_date_only = len(raw.strip()) == 10
    try:
        if is_date_only:
            parsed_d = date.fromisoformat(raw.strip())
            return pd.Timestamp(parsed_d), True
        parsed_ts = pd.Timestamp(raw)
    except Exception as exc:
        raise AIEngineException(f"{name} is not a valid ISO date/timestamp: {raw!r}.") from exc
    if pd.isna(parsed_ts):
        raise AIEngineException(f"{name} parsed to NaT: {raw!r}.")
    return parsed_ts, False


def _enforce_purge_boundary(
    signal_ts: pd.Timestamp,
    *,
    train_target_end_date: Optional[str],
    train_end_date: Optional[str],
    model_name: str,
) -> None:
    """Enforce ``signal_timestamp > train_target_end_date`` (or ``train_end_date``)."""
    boundary_raw: Optional[str] = None
    boundary_kind = ""
    if train_target_end_date is not None:
        boundary_raw = train_target_end_date
        boundary_kind = "train_target_end_date"
    elif train_end_date is not None:
        boundary_raw = train_end_date
        boundary_kind = "train_end_date"

    if boundary_raw is None:
        return

    boundary_ts, is_date_only = _parse_boundary_timestamp(boundary_raw, boundary_kind)
    lhs = signal_ts.normalize() if is_date_only else signal_ts
    rhs = boundary_ts.normalize() if is_date_only else boundary_ts
    if lhs <= rhs:
        raise DataLeakageError(
            f"RiskSignalAdapter: signal_timestamp ({signal_ts.isoformat()}) must be strictly after "
            f"{boundary_kind} ({boundary_raw}) for model '{model_name}'."
        )


def _freeze_mapping(mapping: Mapping[Any, Any]) -> MappingProxyType:
    """Return an isolated read-only ``MappingProxyType`` copy of ``mapping``."""
    return MappingProxyType(dict(mapping))


def _to_json_safe(obj: Any, *, field_path: str = "root") -> Any:
    """Convert dataclasses/MappingProxyType/numpy/pandas values to strict RFC 8259 JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: _to_json_safe(getattr(obj, f.name), field_path=f"{field_path}.{f.name}")
            for f in fields(obj)
        }
    if isinstance(obj, float):
        if not math.isfinite(obj):
            if "expected_state_durations_days" in field_path and math.isinf(obj):
                return "Infinity"
            raise AIEngineException(
                f"RiskSignalBundle.to_dict: non-finite float encountered at {field_path}: {obj!r}."
            )
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise AIEngineException(
                f"RiskSignalBundle.to_dict: non-finite numpy float at {field_path}: {val!r}."
            )
        return val
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(item, field_path=f"{field_path}[]") for item in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, field_path=f"{field_path}[]") for item in obj]
    if isinstance(obj, Mapping):
        return {
            str(k): _to_json_safe(v, field_path=f"{field_path}.{k}")
            for k, v in obj.items()
        }
    return str(obj)


def _collect_ai_dependency_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "scikit-learn", "xgboost", "shap", "torch", "hmmlearn"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


@dataclass(frozen=True)
class RiskSignalConfig:
    """Validated configuration for ``RiskSignalAdapter``."""

    horizon_days: int = DEFAULT_HORIZON_DAYS
    trading_days_per_year: int = 252
    min_volatility: float = DEFAULT_MIN_ANNUALIZED_VOL
    require_full_model_suite: bool = False
    include_hmm_implied_vol: bool = False
    include_shap_attribution: bool = True
    high_vol_alert_threshold: float = 0.50
    model_aggregation_policy: AggregationPolicy = "NONE"
    shap_top_k: int = 5

    def __post_init__(self) -> None:
        _require_positive_int(self.horizon_days, "RiskSignalConfig.horizon_days", min_value=1)
        _require_positive_int(
            self.trading_days_per_year, "RiskSignalConfig.trading_days_per_year", min_value=1
        )
        ForecastFloorPolicy(min_volatility=self.min_volatility)
        for bname, bval in (
            ("require_full_model_suite", self.require_full_model_suite),
            ("include_hmm_implied_vol", self.include_hmm_implied_vol),
            ("include_shap_attribution", self.include_shap_attribution),
        ):
            if not isinstance(bval, bool):
                raise AIEngineException(f"RiskSignalConfig.{bname} must be a bool, got {bval!r}.")
        if (
            isinstance(self.high_vol_alert_threshold, bool)
            or not isinstance(self.high_vol_alert_threshold, (int, float))
            or not math.isfinite(float(self.high_vol_alert_threshold))
            or not (0.0 < float(self.high_vol_alert_threshold) < 1.0)
        ):
            raise AIEngineException(
                "RiskSignalConfig.high_vol_alert_threshold must be a finite float in (0, 1), "
                f"got {self.high_vol_alert_threshold!r}."
            )
        if self.model_aggregation_policy not in ("NONE", "BEST_VALIDATED_GATE"):
            raise AIEngineException(
                f"RiskSignalConfig.model_aggregation_policy must be 'NONE' or 'BEST_VALIDATED_GATE', "
                f"got {self.model_aggregation_policy!r}."
            )
        _require_positive_int(self.shap_top_k, "RiskSignalConfig.shap_top_k", min_value=1)


class ScaledBaselineAdapter(BaselinePredictor):
    """Wraps an already fold-fitted ``OLSBaseline`` or ``RidgeBaseline`` with its training scaler.

    Prevents double-fitting, double-scaling, and feature-column ordering mismatches
    when evaluating Stage 1 linear baselines on raw causal ``FeatureDataset.X`` frames.
    """

    def __init__(
        self,
        predictor: Union[OLSBaseline, RidgeBaseline],
        scaler: StandardScaler,
        feature_names: Sequence[str],
        *,
        horizon_days: int = DEFAULT_HORIZON_DAYS,
        name: Optional[str] = None,
    ) -> None:
        if not isinstance(predictor, (OLSBaseline, RidgeBaseline)):
            raise AIEngineException(
                "ScaledBaselineAdapter wraps fitted OLSBaseline or RidgeBaseline models only, "
                f"got {type(predictor).__name__}."
            )
        if getattr(predictor, "_model", None) is None:
            raise AIEngineException(
                "ScaledBaselineAdapter requires an already fold-fitted OLSBaseline/RidgeBaseline."
            )
        if not isinstance(scaler, StandardScaler):
            raise AIEngineException(
                f"ScaledBaselineAdapter: expected StandardScaler, got {type(scaler).__name__}."
            )
        mean_arr = getattr(scaler, "mean_", None)
        scale_arr = getattr(scaler, "scale_", None)
        if mean_arr is None or scale_arr is None:
            raise AIEngineException(
                "ScaledBaselineAdapter: StandardScaler must already be fitted on training fold."
            )
        mean_f = np.asarray(mean_arr, dtype=np.float64)
        scale_f = np.asarray(scale_arr, dtype=np.float64)
        if (
            mean_f.ndim != 1
            or scale_f.ndim != 1
            or mean_f.shape != scale_f.shape
            or not np.all(np.isfinite(mean_f))
            or not np.all(np.isfinite(scale_f))
            or np.any(scale_f <= 0.0)
        ):
            raise AIEngineException("ScaledBaselineAdapter: invalid fitted StandardScaler parameters.")

        if isinstance(feature_names, (str, bytes)):
            raise AIEngineException("ScaledBaselineAdapter: feature_names must be a sequence of strings.")
        cols = tuple(feature_names)
        if not cols or any(not isinstance(c, str) or not c for c in cols) or len(set(cols)) != len(cols):
            raise AIEngineException(
                "ScaledBaselineAdapter: feature_names must be a non-empty sequence of unique strings."
            )
        if len(cols) != len(mean_f):
            raise AIEngineException(
                f"ScaledBaselineAdapter: feature_names length ({len(cols)}) does not match "
                f"StandardScaler dimension ({len(mean_f)})."
            )

        scaler_n_features = getattr(scaler, "n_features_in_", None)
        if scaler_n_features is not None and scaler_n_features != len(cols):
            raise AIEngineException(
                f"ScaledBaselineAdapter: StandardScaler.n_features_in_ ({scaler_n_features}) "
                f"does not match feature_names length ({len(cols)})."
            )
        scaler_feature_names = getattr(scaler, "feature_names_in_", None)
        if scaler_feature_names is not None:
            scaler_cols = tuple(str(c) for c in scaler_feature_names)
            if scaler_cols != cols:
                raise AIEngineException(
                    f"ScaledBaselineAdapter: StandardScaler.feature_names_in_ {scaler_cols!r} "
                    f"does not match expected feature_names {cols!r} (exact identity and order required)."
                )

        fitted_sklearn = getattr(predictor, "_model")
        n_features_in = getattr(fitted_sklearn, "n_features_in_", None)
        if n_features_in is None or int(n_features_in) != len(cols):
            raise AIEngineException(
                f"ScaledBaselineAdapter: fitted predictor expects {n_features_in} features, "
                f"cannot align with {len(cols)} feature_names."
            )
        model_feature_names = getattr(fitted_sklearn, "feature_names_in_", None)
        if model_feature_names is not None:
            model_cols = tuple(str(c) for c in model_feature_names)
            if model_cols != cols:
                raise AIEngineException(
                    f"ScaledBaselineAdapter: predictor feature_names_in_ {model_cols!r} "
                    f"does not match expected feature_names {cols!r} (exact identity and order required)."
                )

        _require_positive_int(horizon_days, "ScaledBaselineAdapter.horizon_days", min_value=1)
        if name is not None:
            _require_non_empty_str(name, "ScaledBaselineAdapter.name")

        self._predictor = predictor
        self._scaler = scaler
        self._feature_names = cols
        self._horizon_days = horizon_days
        self._name = name if name is not None else predictor.model_name

    @classmethod
    def from_scaled_fold(
        cls,
        predictor: Union[OLSBaseline, RidgeBaseline],
        scaled_fold: ScaledFoldData,
        *,
        horizon_days: int = DEFAULT_HORIZON_DAYS,
        name: Optional[str] = None,
    ) -> "ScaledBaselineAdapter":
        """Construct adapter directly from a ``ScaledFoldData`` container."""
        return cls(
            predictor=predictor,
            scaler=scaled_fold.scaler,
            feature_names=tuple(scaled_fold.X_train.columns.astype(str).tolist()),
            horizon_days=horizon_days,
            name=name,
        )

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def feature_names(self) -> Tuple[str, ...]:
        return self._feature_names

    @property
    def horizon_days(self) -> int:
        return self._horizon_days

    @property
    def scaler(self) -> StandardScaler:
        return self._scaler

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ScaledBaselineAdapter":
        """Reject re-fitting to prevent double-fitting or cross-fold scaler contamination."""
        raise AIEngineException(
            "ScaledBaselineAdapter wraps an already fold-fitted model and StandardScaler; "
            "fit on ScaledFoldData prior to wrapping to avoid double-fitting or double-scaling."
        )

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """Validate exact unscaled feature columns, apply fold scaler once, and predict."""
        if not isinstance(X_test, pd.DataFrame) or X_test.ndim != 2 or X_test.shape[0] == 0:
            raise AIEngineException("ScaledBaselineAdapter.predict: X_test must be a non-empty DataFrame.")
        actual_cols = tuple(X_test.columns.astype(str).tolist())
        if actual_cols != self._feature_names:
            raise AIEngineException(
                f"ScaledBaselineAdapter.predict: feature columns {actual_cols} do not match "
                f"expected exact ordering {self._feature_names}."
            )
        raw_arr = np.asarray(X_test, dtype=np.float64)
        if not np.all(np.isfinite(raw_arr)):
            raise AIEngineException("ScaledBaselineAdapter.predict: X_test contains NaN or Inf values.")

        scaler_input: Any = (
            X_test if getattr(self._scaler, "feature_names_in_", None) is not None else raw_arr
        )
        scaled_arr = np.asarray(self._scaler.transform(scaler_input), dtype=np.float64)
        X_scaled_df = pd.DataFrame(scaled_arr, index=X_test.index, columns=list(self._feature_names))
        preds = np.asarray(self._predictor.predict(X_scaled_df), dtype=np.float64).ravel()
        if len(preds) != len(X_test) or not np.all(np.isfinite(preds)):
            raise AIEngineException(
                f"ScaledBaselineAdapter.predict: '{self._name}' produced invalid prediction output."
            )
        return preds


def _require_non_bool_number(
    val: Any,
    field_name: str,
    *,
    allow_nan: bool = False,
) -> float:
    """Validate a scalar numeric float field while rejecting booleans and +/-Inf."""
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ArtifactIntegrityError(f"{field_name} must be a numeric float, got {val!r}.")
    fval = float(val)
    if math.isnan(fval):
        if not allow_nan:
            raise ArtifactIntegrityError(f"{field_name} must not be NaN.")
        return fval
    if not math.isfinite(fval):
        raise ArtifactIntegrityError(f"{field_name} must be finite, got {fval!r}.")
    return fval


def _validate_gate_report_integrity(
    report: Union[Gate32Report, Gate33Report],
    *,
    spec_model_name: str,
    expected_stage: Literal["STAGE_2_XGBOOST", "STAGE_3_LSTM"],
) -> bool:
    """Verify internal metric, guardrail, and naming consistency of a Gate 3.2/3.3 report."""
    if expected_stage == "STAGE_2_XGBOOST":
        if not isinstance(report, Gate32Report):
            raise AIEngineException(
                f"VolatilityModelSpec '{spec_model_name}': STAGE_2_XGBOOST requires "
                f"Gate32Report, got {type(report).__name__}."
            )
        label = "Gate32Report"
        report_model_name = report.xgb_model_name
        comp_name = report.best_baseline_name
        comp_names = report.baseline_names
        raw_model_rmse = report.xgb_pooled_rmse
        raw_comp_rmse = report.best_baseline_pooled_rmse
        raw_rmse_imp = report.rmse_improvement_pct
        raw_model_mae = report.xgb_pooled_mae
        raw_comp_mae = report.best_baseline_pooled_mae
        raw_mae_det = report.mae_deterioration_pct
        raw_model_qlike = report.xgb_pooled_qlike
        raw_comp_qlike = report.best_baseline_pooled_qlike
        raw_qlike_det = report.qlike_deterioration
        raw_model_r2 = report.xgb_pooled_r2
        raw_floored_pct = report.xgb_floored_pct
    else:
        if not isinstance(report, Gate33Report):
            raise AIEngineException(
                f"VolatilityModelSpec '{spec_model_name}': STAGE_3_LSTM requires "
                f"Gate33Report, got {type(report).__name__}."
            )
        label = "Gate33Report"
        report_model_name = report.lstm_model_name
        comp_name = report.best_comparator_name
        comp_names = report.comparator_names
        raw_model_rmse = report.lstm_pooled_rmse
        raw_comp_rmse = report.best_comparator_pooled_rmse
        raw_rmse_imp = report.rmse_improvement_pct
        raw_model_mae = report.lstm_pooled_mae
        raw_comp_mae = report.best_comparator_pooled_mae
        raw_mae_det = report.mae_deterioration_pct
        raw_model_qlike = report.lstm_pooled_qlike
        raw_comp_qlike = report.best_comparator_pooled_qlike
        raw_qlike_det = report.qlike_deterioration
        raw_model_r2 = report.lstm_pooled_r2
        raw_floored_pct = report.lstm_floored_pct

    if report_model_name != spec_model_name:
        raise ArtifactIntegrityError(
            f"VolatilityModelSpec '{spec_model_name}': {label} model_name "
            f"({report_model_name!r}) does not match model_name."
        )

    for bname, bval in (
        ("primary_rmse_improved", report.primary_rmse_improved),
        ("mae_guardrail_passed", report.mae_guardrail_passed),
        ("qlike_guardrail_passed", report.qlike_guardrail_passed),
        ("gate_passed", report.gate_passed),
    ):
        if not isinstance(bval, bool):
            raise ArtifactIntegrityError(f"{label}.{bname} must be bool, got {bval!r}.")

    _require_non_empty_str(comp_name, f"{label}.comparator_name")
    if (
        isinstance(comp_names, (str, bytes))
        or not isinstance(comp_names, Sequence)
        or not comp_names
        or any(not isinstance(c, str) or not c for c in comp_names)
        or len(set(comp_names)) != len(comp_names)
    ):
        raise ArtifactIntegrityError(
            f"{label} comparator list must be a non-empty sequence of unique non-empty strings."
        )
    if comp_name not in comp_names:
        raise ArtifactIntegrityError(
            f"{label}: comparator {comp_name!r} is missing from comparator sequence {comp_names!r}."
        )
    if spec_model_name in comp_names:
        raise ArtifactIntegrityError(
            f"{label}: candidate model {spec_model_name!r} cannot appear in its own comparators."
        )
    if isinstance(report, Gate32Report):
        for b in comp_names:
            if b.startswith("xgboost"):
                raise ArtifactIntegrityError(
                    f"Gate32Report: Stage 2 model {b!r} must not appear in Stage 1 baseline_names."
                )

    model_rmse = _require_non_bool_number(raw_model_rmse, f"{label}.pooled_rmse")
    comp_rmse = _require_non_bool_number(raw_comp_rmse, f"{label}.comparator_pooled_rmse")
    if model_rmse < 0.0 or comp_rmse < 0.0:
        raise ArtifactIntegrityError(
            f"{label}: pooled RMSE values must be non-negative "
            f"(model={model_rmse!r}, comparator={comp_rmse!r})."
        )
    rmse_imp_pct = _require_non_bool_number(raw_rmse_imp, f"{label}.rmse_improvement_pct")
    expected_primary = model_rmse < comp_rmse
    if report.primary_rmse_improved is not expected_primary:
        raise ArtifactIntegrityError(
            f"{label}: primary_rmse_improved={report.primary_rmse_improved} contradicts "
            f"pooled_rmse ({model_rmse!r} vs comparator {comp_rmse!r})."
        )
    expected_rmse_imp = 100.0 * (comp_rmse - model_rmse) / comp_rmse if comp_rmse > 0.0 else 0.0
    if not math.isclose(rmse_imp_pct, expected_rmse_imp, rel_tol=1e-6, abs_tol=1e-6):
        raise ArtifactIntegrityError(
            f"{label}: rmse_improvement_pct={rmse_imp_pct!r} contradicts RMSE values "
            f"(expected {expected_rmse_imp!r})."
        )

    model_mae = _require_non_bool_number(raw_model_mae, f"{label}.pooled_mae")
    comp_mae = _require_non_bool_number(raw_comp_mae, f"{label}.comparator_pooled_mae")
    if model_mae < 0.0 or comp_mae < 0.0:
        raise ArtifactIntegrityError(
            f"{label}: pooled MAE values must be non-negative "
            f"(model={model_mae!r}, comparator={comp_mae!r})."
        )
    if isinstance(raw_mae_det, bool) or not isinstance(raw_mae_det, (int, float, np.number)):
        raise ArtifactIntegrityError(
            f"{label}.mae_deterioration_pct must be numeric, got {raw_mae_det!r}."
        )
    mae_det = float(raw_mae_det)
    if comp_mae > 0.0:
        if not math.isfinite(mae_det):
            raise ArtifactIntegrityError(
                f"{label}.mae_deterioration_pct must be finite when comparator MAE > 0."
            )
        expected_mae_det = 100.0 * (model_mae - comp_mae) / comp_mae
        if not math.isclose(mae_det, expected_mae_det, rel_tol=1e-6, abs_tol=1e-6):
            raise ArtifactIntegrityError(
                f"{label}: mae_deterioration_pct={mae_det!r} contradicts MAE values "
                f"(expected {expected_mae_det!r})."
            )
    elif model_mae == 0.0:
        if not math.isfinite(mae_det) or not math.isclose(mae_det, 0.0, abs_tol=1e-12):
            raise ArtifactIntegrityError(
                f"{label}: expected mae_deterioration_pct=0.0 when both MAEs are 0.0, got {mae_det!r}."
            )
    else:
        if not (math.isinf(mae_det) and mae_det > 0.0):
            raise ArtifactIntegrityError(
                f"{label}: expected +inf mae_deterioration_pct when comparator MAE=0.0 and model MAE>0, got {mae_det!r}."
            )

    if report.mae_guardrail_passed:
        if not math.isfinite(mae_det) or mae_det > DEFAULT_GATE32_MAX_MAE_DETERIORATION_PCT + 1e-9:
            raise ArtifactIntegrityError(
                f"{label}: mae_guardrail_passed=True contradicts mae_deterioration_pct={mae_det!r} "
                f"(canonical max={DEFAULT_GATE32_MAX_MAE_DETERIORATION_PCT}%)."
            )
    elif math.isfinite(mae_det) and mae_det <= 0.0:
        raise ArtifactIntegrityError(
            f"{label}: mae_guardrail_passed=False contradicts non-deteriorating mae_deterioration_pct={mae_det!r}."
        )

    model_qlike = _require_non_bool_number(
        raw_model_qlike, f"{label}.pooled_qlike", allow_nan=True
    )
    comp_qlike = _require_non_bool_number(
        raw_comp_qlike, f"{label}.comparator_pooled_qlike", allow_nan=True
    )
    if (math.isfinite(model_qlike) and model_qlike < 0.0) or (
        math.isfinite(comp_qlike) and comp_qlike < 0.0
    ):
        raise ArtifactIntegrityError(
            f"{label}: normalized QLIKE losses must be non-negative "
            f"(model={model_qlike!r}, comparator={comp_qlike!r})."
        )
    if isinstance(raw_qlike_det, bool) or not isinstance(raw_qlike_det, (int, float, np.number)):
        raise ArtifactIntegrityError(
            f"{label}.qlike_deterioration must be numeric, got {raw_qlike_det!r}."
        )
    qlike_det = float(raw_qlike_det)
    if math.isnan(model_qlike) or math.isnan(comp_qlike):
        if not math.isnan(qlike_det):
            raise ArtifactIntegrityError(
                f"{label}: qlike_deterioration must be NaN when QLIKE is NaN, got {qlike_det!r}."
            )
        if report.qlike_guardrail_passed:
            raise ArtifactIntegrityError(
                f"{label}: qlike_guardrail_passed=True is invalid when QLIKE is NaN."
            )
    else:
        if not math.isfinite(qlike_det):
            raise ArtifactIntegrityError(
                f"{label}.qlike_deterioration must be finite when both QLIKE losses are finite."
            )
        expected_qlike_det = model_qlike - comp_qlike
        if not math.isclose(qlike_det, expected_qlike_det, rel_tol=1e-6, abs_tol=1e-6):
            raise ArtifactIntegrityError(
                f"{label}: qlike_deterioration={qlike_det!r} contradicts QLIKE values "
                f"(expected {expected_qlike_det!r})."
            )
        if report.qlike_guardrail_passed:
            if qlike_det > DEFAULT_GATE32_MAX_QLIKE_DETERIORATION + 1e-9:
                raise ArtifactIntegrityError(
                    f"{label}: qlike_guardrail_passed=True contradicts qlike_deterioration={qlike_det!r} "
                    f"(canonical max={DEFAULT_GATE32_MAX_QLIKE_DETERIORATION})."
                )
        elif qlike_det <= 0.0:
            raise ArtifactIntegrityError(
                f"{label}: qlike_guardrail_passed=False contradicts non-deteriorating qlike_deterioration={qlike_det!r}."
            )

    expected_gate_passed = (
        report.primary_rmse_improved
        and report.mae_guardrail_passed
        and report.qlike_guardrail_passed
    )
    if report.gate_passed is not expected_gate_passed:
        raise ArtifactIntegrityError(
            f"{label}: gate_passed={report.gate_passed} contradicts gate components "
            f"(primary_rmse_improved={report.primary_rmse_improved}, "
            f"mae_guardrail_passed={report.mae_guardrail_passed}, "
            f"qlike_guardrail_passed={report.qlike_guardrail_passed})."
        )

    _require_non_bool_number(raw_model_r2, f"{label}.pooled_r2", allow_nan=True)
    floored_pct = _require_non_bool_number(raw_floored_pct, f"{label}.floored_pct")
    if floored_pct < 0.0 or floored_pct > 100.0:
        raise ArtifactIntegrityError(
            f"{label}.floored_pct must lie in [0, 100], got {floored_pct!r}."
        )
    if isinstance(report.n_folds, bool) or not isinstance(report.n_folds, int) or report.n_folds < 1:
        raise ArtifactIntegrityError(f"{label}.n_folds must be integer >= 1, got {report.n_folds!r}.")
    win_rate = _require_non_bool_number(report.fold_win_rate, f"{label}.fold_win_rate")
    if win_rate < 0.0 or win_rate > 1.0:
        raise ArtifactIntegrityError(
            f"{label}.fold_win_rate must lie in [0, 1], got {win_rate!r}."
        )
    return report.gate_passed


@dataclass(frozen=True)
class VolatilityModelSpec:
    """Slot descriptor for a volatility forecasting model in ``RiskSignalAdapter``."""

    model_name: str
    stage: ModelStage
    predictor: Optional[BaselinePredictor]
    horizon_days: int = DEFAULT_HORIZON_DAYS
    gate_passed: Optional[bool] = None
    is_reference_baseline: bool = False
    is_derived: bool = False
    train_end_date: Optional[str] = None
    train_target_end_date: Optional[str] = None
    manifest: Optional[ModelManifest] = None
    gate_report: Optional[Union[Gate32Report, Gate33Report]] = None

    @property
    def gate_verified(self) -> bool:
        """Whether ``gate_passed`` is backed by a verified Stage 3.2/3.3 gate report."""
        return self.gate_report is not None and self.gate_passed is True

    @property
    def gate_pooled_rmse(self) -> Optional[float]:
        """Pooled out-of-sample RMSE from the verified Stage 3.2/3.3 gate report, if present."""
        if isinstance(self.gate_report, Gate32Report):
            return float(self.gate_report.xgb_pooled_rmse)
        if isinstance(self.gate_report, Gate33Report):
            return float(self.gate_report.lstm_pooled_rmse)
        return None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.model_name, "VolatilityModelSpec.model_name")
        if self.stage not in ("STAGE_1_BASELINE", "STAGE_2_XGBOOST", "STAGE_3_LSTM", "STAGE_4_HMM_DERIVED"):
            raise AIEngineException(f"VolatilityModelSpec: unsupported stage {self.stage!r}.")
        _require_positive_int(self.horizon_days, "VolatilityModelSpec.horizon_days", min_value=1)
        if self.gate_passed is not None and not isinstance(self.gate_passed, bool):
            raise AIEngineException(
                f"VolatilityModelSpec.gate_passed must be bool or None, got {self.gate_passed!r}."
            )
        if not isinstance(self.is_reference_baseline, bool) or not isinstance(self.is_derived, bool):
            raise AIEngineException("VolatilityModelSpec flags must be booleans.")
        if self.stage == "STAGE_1_BASELINE":
            if self.gate_passed is not None or self.gate_report is not None:
                raise AIEngineException(
                    "VolatilityModelSpec: Stage 1 reference baselines are comparators without a "
                    "separate validation gate and must use gate_passed=None and gate_report=None."
                )
            object.__setattr__(self, "is_reference_baseline", True)
        elif self.is_reference_baseline:
            raise AIEngineException(
                f"VolatilityModelSpec: is_reference_baseline=True is invalid for stage {self.stage!r}."
            )
        if self.stage == "STAGE_4_HMM_DERIVED":
            if not self.is_derived:
                raise AIEngineException(
                    "VolatilityModelSpec: STAGE_4_HMM_DERIVED must set is_derived=True."
                )
            if self.gate_report is not None or self.gate_passed is True:
                raise AIEngineException(
                    "VolatilityModelSpec: Stage 4 HMM-derived signals do not have a defined gate "
                    "report and must use gate_passed=None (or False)."
                )
        if self.stage in ("STAGE_2_XGBOOST", "STAGE_3_LSTM"):
            if self.gate_report is not None:
                verified_gate_passed = _validate_gate_report_integrity(
                    self.gate_report,
                    spec_model_name=self.model_name,
                    expected_stage=self.stage,
                )
                if self.gate_passed is None:
                    object.__setattr__(self, "gate_passed", verified_gate_passed)
                elif self.gate_passed is not verified_gate_passed:
                    raise AIEngineException(
                        f"VolatilityModelSpec '{self.model_name}': gate_passed={self.gate_passed!r} "
                        f"conflicts with {type(self.gate_report).__name__}.gate_passed={verified_gate_passed!r}."
                    )
            elif self.gate_passed is True:
                expected_cls = "Gate32Report" if self.stage == "STAGE_2_XGBOOST" else "Gate33Report"
                raise AIEngineException(
                    f"VolatilityModelSpec '{self.model_name}': {self.stage} model cannot set "
                    f"gate_passed=True without an explicitly verified {expected_cls}."
                )
        if self.predictor is not None and not isinstance(self.predictor, BaselinePredictor):
            raise AIEngineException(
                f"VolatilityModelSpec.predictor must implement BaselinePredictor, got {type(self.predictor).__name__}."
            )
        if self.predictor is not None and isinstance(self.predictor, (OLSBaseline, RidgeBaseline)):
            raise AIEngineException(
                f"VolatilityModelSpec '{self.model_name}': wrap {type(self.predictor).__name__} "
                "in ScaledBaselineAdapter with its fold StandardScaler before registration."
            )
        if (
            self.train_end_date is not None
            and self.manifest is not None
            and self.train_end_date != self.manifest.train_end_date
        ):
            raise ArtifactIntegrityError(
                f"VolatilityModelSpec '{self.model_name}': train_end_date ({self.train_end_date!r}) "
                f"mismatches manifest.train_end_date ({self.manifest.train_end_date!r})."
            )
        if self.train_end_date is not None:
            _parse_boundary_timestamp(self.train_end_date, "VolatilityModelSpec.train_end_date")
        if self.train_target_end_date is not None:
            _parse_boundary_timestamp(
                self.train_target_end_date, "VolatilityModelSpec.train_target_end_date"
            )


@dataclass(frozen=True)
class RegimeModelSpec:
    """Slot descriptor for Stage 4 Gaussian HMM regime detection."""

    model_name: str = "gaussian_hmm"
    detector: Optional[GaussianHMMRegimeDetector] = None
    gate_passed: Optional[bool] = None
    train_end_date: Optional[str] = None
    train_target_end_date: Optional[str] = None
    manifest: Optional[ModelManifest] = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.model_name, "RegimeModelSpec.model_name")
        if self.gate_passed is not None and not isinstance(self.gate_passed, bool):
            raise AIEngineException(
                f"RegimeModelSpec.gate_passed must be bool or None, got {self.gate_passed!r}."
            )
        if self.gate_passed is True:
            raise AIEngineException(
                "RegimeModelSpec: Stage 4 HMM has no separately defined empirical validation gate "
                "and cannot set gate_passed=True."
            )
        if self.detector is not None and not isinstance(self.detector, GaussianHMMRegimeDetector):
            raise AIEngineException(
                f"RegimeModelSpec.detector must be GaussianHMMRegimeDetector, got {type(self.detector).__name__}."
            )
        if (
            self.manifest is not None
            and self.manifest.stage != "STAGE_4_HMM"
        ):
            raise ArtifactIntegrityError(
                f"RegimeModelSpec manifest stage must be 'STAGE_4_HMM', got {self.manifest.stage!r}."
            )
        if (
            self.train_end_date is not None
            and self.manifest is not None
            and self.train_end_date != self.manifest.train_end_date
        ):
            raise ArtifactIntegrityError(
                f"RegimeModelSpec '{self.model_name}': train_end_date ({self.train_end_date!r}) "
                f"mismatches manifest.train_end_date ({self.manifest.train_end_date!r})."
            )
        if self.train_end_date is not None:
            _parse_boundary_timestamp(self.train_end_date, "RegimeModelSpec.train_end_date")
        if self.train_target_end_date is not None:
            _parse_boundary_timestamp(
                self.train_target_end_date, "RegimeModelSpec.train_target_end_date"
            )


@dataclass(frozen=True)
class VolatilityForecastSignal:
    """Point-in-time volatility forecast output and flooring/gate provenance."""

    model_name: str
    stage: ModelStage
    status: SlotStatus
    status_reason: Optional[str]
    horizon_days: Optional[int]
    raw_volatility: Optional[float]
    floored_volatility: Optional[float]
    was_floored: Optional[bool]
    min_volatility_floor: float
    gate_passed: Optional[bool]
    is_reference_baseline: bool
    is_derived: bool
    train_end_date: Optional[str] = None
    manifest_sha256: Optional[str] = None
    gate_verified: bool = False
    gate_pooled_rmse: Optional[float] = None

    def __post_init__(self) -> None:
        if self.gate_passed is True and not self.gate_verified:
            raise AIEngineException(
                f"VolatilityForecastSignal '{self.model_name}': gate_passed=True requires gate_verified=True "
                "from an explicitly verified Stage 3.2/3.3 gate report."
            )
        if self.gate_verified and self.stage not in ("STAGE_2_XGBOOST", "STAGE_3_LSTM"):
            raise AIEngineException(
                f"VolatilityForecastSignal '{self.model_name}': gate_verified=True is only valid for Stage 2/3."
            )
        if self.gate_pooled_rmse is not None:
            rmse_val = _require_non_bool_number(
                self.gate_pooled_rmse,
                f"VolatilityForecastSignal '{self.model_name}'.gate_pooled_rmse",
            )
            if rmse_val < 0.0:
                raise ArtifactIntegrityError(
                    f"VolatilityForecastSignal '{self.model_name}': gate_pooled_rmse must be non-negative, got {rmse_val!r}."
                )

    def to_dict(self) -> Dict[str, Any]:
        return _to_json_safe(self, field_path=f"volatility_forecasts.{self.model_name}")


@dataclass(frozen=True)
class RegimeStateSignal:
    """Strictly causal Stage 4 filtered market regime state signal."""

    model_name: str
    status: SlotStatus
    status_reason: Optional[str]
    inference_mode: Literal["FILTERED_CAUSAL"] = "FILTERED_CAUSAL"
    n_states: Optional[int] = None
    regime_labels: Optional[Tuple[str, ...]] = None
    filtered_probabilities: Optional[Mapping[str, float]] = None
    most_likely_state_index: Optional[int] = None
    most_likely_regime: Optional[str] = None
    high_volatility_probability: Optional[float] = None
    regime_entropy: Optional[float] = None
    normalized_regime_entropy: Optional[float] = None
    expected_state_durations_days: Optional[Tuple[float, ...]] = None
    convergence_status: Optional[ConvergenceStatus] = None
    gate_passed: Optional[bool] = None
    log_likelihood_per_obs: Optional[float] = None
    is_elevated_volatility_regime: Optional[bool] = None
    manifest_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        if self.gate_passed is True:
            raise AIEngineException(
                "RegimeStateSignal: Stage 4 HMM has no separately defined validation gate "
                "and cannot set gate_passed=True."
            )
        if self.regime_labels is not None:
            object.__setattr__(self, "regime_labels", tuple(self.regime_labels))
        if self.filtered_probabilities is not None:
            object.__setattr__(
                self,
                "filtered_probabilities",
                _freeze_mapping({k: float(v) for k, v in self.filtered_probabilities.items()}),
            )
        if self.expected_state_durations_days is not None:
            object.__setattr__(
                self,
                "expected_state_durations_days",
                tuple(float(d) for d in self.expected_state_durations_days),
            )

    def to_dict(self) -> Dict[str, Any]:
        return _to_json_safe(self, field_path="regime_signal")


@dataclass(frozen=True)
class VolatilityConsensusDiagnostic:
    """Cross-model dispersion (``ddof=0``) and honest gate qualification summary."""

    n_available_native_forecasts: int
    available_model_names: Tuple[str, ...]
    reference_baseline_names: Tuple[str, ...]
    forecast_min: Optional[float]
    forecast_median: Optional[float]
    forecast_max: Optional[float]
    forecast_spread: Optional[float]
    forecast_std: Optional[float]
    gate_qualified_models: Tuple[str, ...]
    recommended_reference_model: Optional[str]
    aggregation_policy: AggregationPolicy
    aggregation_note: str

    def to_dict(self) -> Dict[str, Any]:
        return _to_json_safe(self, field_path="uncertainty_summary")


@dataclass(frozen=True)
class RiskSignalProvenance:
    """Audit and reproducibility provenance attached to every ``RiskSignalBundle``."""

    asset_symbol: str
    signal_timestamp: str
    feature_cutoff_timestamp: str
    target_horizon_days: int
    trading_days_per_year: int
    data_snapshot_hash: str
    train_end_dates: Mapping[str, Optional[str]]
    gate_statuses: Mapping[str, Optional[bool]]
    uncertainty_notes: Tuple[str, ...]
    dependency_versions: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "train_end_dates",
            _freeze_mapping(dict(self.train_end_dates)),
        )
        object.__setattr__(
            self,
            "gate_statuses",
            _freeze_mapping(dict(self.gate_statuses)),
        )
        object.__setattr__(
            self,
            "uncertainty_notes",
            tuple(self.uncertainty_notes),
        )
        object.__setattr__(
            self,
            "dependency_versions",
            _freeze_mapping(dict(self.dependency_versions)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return _to_json_safe(self, field_path="provenance")


@dataclass(frozen=True)
class RiskSignalBundle:
    """Immutable, causally aligned point-in-time AI risk intelligence payload."""

    asset_symbol: str
    signal_timestamp: pd.Timestamp
    volatility_forecasts: Mapping[str, VolatilityForecastSignal]
    regime_signal: RegimeStateSignal
    uncertainty_summary: VolatilityConsensusDiagnostic
    shap_explanation: Optional[LocalShapExplanation]
    provenance: RiskSignalProvenance

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "volatility_forecasts",
            _freeze_mapping(dict(self.volatility_forecasts)),
        )
        if self.shap_explanation is not None:
            se = self.shap_explanation
            frozen_se = LocalShapExplanation(
                timestamp=se.timestamp,
                raw_prediction=float(se.raw_prediction),
                base_value=float(se.base_value),
                feature_values=cast(
                    Dict[str, float],
                    _freeze_mapping({k: float(v) for k, v in se.feature_values.items()}),
                ),
                shap_values=cast(
                    Dict[str, float],
                    _freeze_mapping({k: float(v) for k, v in se.shap_values.items()}),
                ),
                top_contributors=tuple((k, float(v)) for k, v in se.top_contributors),
                additivity_error=float(se.additivity_error),
            )
            object.__setattr__(self, "shap_explanation", frozen_se)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize bundle into strict RFC 8259 JSON-compatible dictionary."""
        payload = {
            "asset_symbol": self.asset_symbol,
            "signal_timestamp": self.signal_timestamp.isoformat(),
            "volatility_forecasts": {
                k: v.to_dict() for k, v in self.volatility_forecasts.items()
            },
            "regime_signal": self.regime_signal.to_dict(),
            "uncertainty_summary": self.uncertainty_summary.to_dict(),
            "shap_explanation": (
                _to_json_safe(self.shap_explanation, field_path="shap_explanation")
                if self.shap_explanation is not None
                else None
            ),
            "provenance": self.provenance.to_dict(),
        }
        # Validate strict JSON compliance (rejects NaN / Infinity tokens)
        json.dumps(payload, allow_nan=False)
        return payload


@dataclass(frozen=True)
class PortfolioWithRiskSignals(Generic[TPortfolioResult]):
    """Read-only sidecar pairing an unmodified Phase 2 result with advisory AI bundles."""

    portfolio_result: TPortfolioResult
    _asset_signals: Mapping[str, RiskSignalBundle]
    is_advisory_only: Literal[True] = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "_asset_signals", _freeze_mapping(self._asset_signals))

    @property
    def asset_signals(self) -> Mapping[str, RiskSignalBundle]:
        """Read-only mapping of asset/benchmark symbols to advisory ``RiskSignalBundle``s."""
        return self._asset_signals

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_advisory_only": self.is_advisory_only,
            "portfolio_result": self.portfolio_result.to_dict(),
            "asset_signals": {
                k: v.to_dict() for k, v in self._asset_signals.items()
            },
        }


def attach_advisory_risk_signals(
    portfolio_result: TPortfolioResult,
    asset_signals: Mapping[str, RiskSignalBundle],
) -> PortfolioWithRiskSignals[TPortfolioResult]:
    """Pair an already-computed Phase 2 result with read-only AI signals without mutating it."""
    if not isinstance(
        portfolio_result,
        (OptimizationResult, TangencyOptimizationResult, EfficientFrontierResult),
    ):
        raise AIEngineException(
            "attach_advisory_risk_signals: expected Phase 2 OptimizationResult, "
            f"TangencyOptimizationResult, or EfficientFrontierResult, got {type(portfolio_result).__name__}."
        )
    if not isinstance(asset_signals, Mapping) or not asset_signals:
        raise AIEngineException(
            "attach_advisory_risk_signals: asset_signals must be a non-empty mapping."
        )
    cleaned: Dict[str, RiskSignalBundle] = {}
    for sym, bundle in asset_signals.items():
        key = _require_non_empty_str(sym, "asset_signals key")
        if not isinstance(bundle, RiskSignalBundle):
            raise AIEngineException(
                f"attach_advisory_risk_signals: value for {key!r} must be RiskSignalBundle."
            )
        if bundle.asset_symbol != key:
            raise AIEngineException(
                f"attach_advisory_risk_signals: key {key!r} mismatches bundle.asset_symbol {bundle.asset_symbol!r}."
            )
        cleaned[key] = bundle
    return PortfolioWithRiskSignals(
        portfolio_result=portfolio_result,
        _asset_signals=MappingProxyType(cleaned),
    )


def _compute_consensus_diagnostic(
    forecasts: Mapping[str, VolatilityForecastSignal],
    config: RiskSignalConfig,
) -> VolatilityConsensusDiagnostic:
    """Compute ddof=0 cross-model dispersion and strictly gate-qualified recommendation.

    When ``config.model_aggregation_policy == 'BEST_VALIDATED_GATE'`` and multiple models
    carry verified ``Gate32Report`` / ``Gate33Report`` evidence with ``gate_passed is True``,
    ties are broken neutrally and deterministically by lowest verified gate ``pooled_rmse``
    and then lexicographically by ``model_name`` — with no implicit preference for later stages.
    """
    native_available: List[Tuple[VolatilityForecastSignal, float]] = [
        (sig, float(sig.floored_volatility))
        for sig in forecasts.values()
        if sig.status == "AVAILABLE" and not sig.is_derived and sig.floored_volatility is not None
    ]
    native_names = tuple(sig.model_name for sig, _ in native_available)
    ref_names = tuple(
        sig.model_name
        for sig, _ in native_available
        if sig.is_reference_baseline
    )

    n = len(native_available)
    if n == 0:
        f_min: Optional[float] = None
        f_med: Optional[float] = None
        f_max: Optional[float] = None
        f_spread: Optional[float] = None
        f_std: Optional[float] = None
    elif n == 1:
        v = native_available[0][1]
        f_min = v
        f_med = v
        f_max = v
        f_spread = 0.0
        f_std = 0.0
    else:
        vals = np.asarray([val for _, val in native_available], dtype=np.float64)
        f_min = float(np.min(vals))
        f_med = float(np.median(vals))
        f_max = float(np.max(vals))
        f_spread = float(f_max - f_min)
        f_std = float(np.std(vals, ddof=0))

    qualified_sigs: List[Tuple[VolatilityForecastSignal, float]] = [
        (sig, float(sig.gate_pooled_rmse))
        for sig, _ in native_available
        if sig.gate_passed is True and sig.gate_verified and sig.gate_pooled_rmse is not None
    ]
    gate_qualified = tuple(sig.model_name for sig, _ in qualified_sigs)
    recommended: Optional[str] = None
    if config.model_aggregation_policy == "BEST_VALIDATED_GATE" and qualified_sigs:
        best_sig, _ = min(
            qualified_sigs,
            key=lambda item: (item[1], item[0].model_name),
        )
        recommended = best_sig.model_name

    note = (
        "Dispersion statistics (ddof=0) summarize spread across available same-horizon native "
        "volatility forecasts without heuristic weights; incompatible metrics (regime "
        "probabilities, derived HMM implied volatility, and TreeSHAP attributions) are excluded. "
        "Under BEST_VALIDATED_GATE, eligibility requires verified Gate32Report/Gate33Report "
        "evidence with gate_passed=True, and multi-model ties break deterministically by lowest "
        "verified gate pooled_rmse then lexicographical model_name without stage priority."
    )
    return VolatilityConsensusDiagnostic(
        n_available_native_forecasts=n,
        available_model_names=native_names,
        reference_baseline_names=ref_names,
        forecast_min=f_min,
        forecast_median=f_med,
        forecast_max=f_max,
        forecast_spread=f_spread,
        forecast_std=f_std,
        gate_qualified_models=gate_qualified,
        recommended_reference_model=recommended,
        aggregation_policy=config.model_aggregation_policy,
        aggregation_note=note,
    )


class RiskSignalAdapter:
    """Bounded adapter assembling Stages 3.1–3.4 into causal ``RiskSignalBundle``s."""

    def __init__(self, config: Optional[RiskSignalConfig] = None) -> None:
        self._config = config or RiskSignalConfig()

    @property
    def config(self) -> RiskSignalConfig:
        return self._config

    def _validate_causal_dataset_slice(
        self, dataset: FeatureDataset, target_index: int
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
        if not isinstance(dataset, FeatureDataset):
            raise AIEngineException(
                f"RiskSignalAdapter: expected FeatureDataset, got {type(dataset).__name__}."
            )
        if dataset.horizon_days != self._config.horizon_days:
            raise AIEngineException(
                f"RiskSignalAdapter: dataset horizon_days ({dataset.horizon_days}) does not match "
                f"config.horizon_days ({self._config.horizon_days})."
            )
        if dataset.trading_days_per_year != self._config.trading_days_per_year:
            raise AIEngineException(
                f"RiskSignalAdapter: dataset trading_days_per_year ({dataset.trading_days_per_year}) "
                f"does not match config ({self._config.trading_days_per_year})."
            )
        if isinstance(target_index, bool) or not isinstance(target_index, (int, np.integer)):
            raise AIEngineException(
                f"RiskSignalAdapter: target_index must be an int, got {target_index!r}."
            )
        idx: int = int(target_index) if isinstance(target_index, np.integer) else target_index
        n_rows = len(dataset.X)
        if idx < 0 or idx >= n_rows:
            raise InsufficientDataError(
                f"RiskSignalAdapter: target_index {idx} out of bounds for len(X)={n_rows}."
            )

        X_causal = dataset.X.iloc[: idx + 1]
        if not isinstance(X_causal.index, pd.DatetimeIndex):
            raise AIEngineException("RiskSignalAdapter: FeatureDataset.X must have a DatetimeIndex.")
        if X_causal.index.hasnans:
            raise AIEngineException("RiskSignalAdapter: X_causal index contains NaT timestamps.")
        if X_causal.index.has_duplicates or not X_causal.index.is_monotonic_increasing:
            raise DataLeakageError(
                "RiskSignalAdapter: X_causal DatetimeIndex must be strictly increasing without duplicates."
            )
        arr = np.asarray(X_causal, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise AIEngineException("RiskSignalAdapter: causal feature history contains NaN or Inf.")

        signal_ts = pd.Timestamp(X_causal.index[idx])
        cutoff_ts = (
            pd.Timestamp(X_causal.index[idx - 1])
            if idx > 0
            else (signal_ts - pd.Timedelta(days=1))
        )
        X_row = X_causal.iloc[[idx]]
        return X_causal, X_row, signal_ts, cutoff_ts

    def _evaluate_volatility_slot(
        self,
        spec: VolatilityModelSpec,
        *,
        X_causal: pd.DataFrame,
        X_row: pd.DataFrame,
        target_index: int,
        signal_ts: pd.Timestamp,
    ) -> Tuple[VolatilityForecastSignal, Optional[LocalShapExplanation]]:
        cfg = self._config
        sha_val = spec.manifest.artifact_sha256 if spec.manifest is not None else None
        effective_train_end = (
            spec.train_end_date
            if spec.train_end_date is not None
            else (spec.manifest.train_end_date if spec.manifest is not None else None)
        )

        if spec.horizon_days != cfg.horizon_days:
            msg = (
                f"Model horizon_days ({spec.horizon_days}) mismatches config.horizon_days ({cfg.horizon_days})."
            )
            raise AIEngineException(f"RiskSignalAdapter '{spec.model_name}': {msg}")

        _enforce_purge_boundary(
            signal_ts,
            train_target_end_date=spec.train_target_end_date,
            train_end_date=effective_train_end,
            model_name=spec.model_name,
        )

        if spec.predictor is None:
            if cfg.require_full_model_suite:
                raise AIEngineException(
                    f"RiskSignalAdapter: required model '{spec.model_name}' is unavailable."
                )
            return (
                VolatilityForecastSignal(
                    model_name=spec.model_name,
                    stage=spec.stage,
                    status="UNAVAILABLE",
                    status_reason="Model predictor is None / not loaded.",
                    horizon_days=spec.horizon_days,
                    raw_volatility=None,
                    floored_volatility=None,
                    was_floored=None,
                    min_volatility_floor=cfg.min_volatility,
                    gate_passed=spec.gate_passed,
                    is_reference_baseline=spec.is_reference_baseline,
                    is_derived=spec.is_derived,
                    train_end_date=effective_train_end,
                    manifest_sha256=sha_val,
                    gate_verified=spec.gate_verified,
                    gate_pooled_rmse=spec.gate_pooled_rmse,
                ),
                None,
            )

        if isinstance(spec.predictor, HMMImpliedVolatilityForecaster) and not spec.is_derived:
            raise AIEngineException(
                f"RiskSignalAdapter '{spec.model_name}': HMMImpliedVolatilityForecaster must set is_derived=True."
            )

        shap_exp: Optional[LocalShapExplanation] = None
        try:
            if isinstance(spec.predictor, SequenceContextPredictor):
                raw_arr = np.asarray(
                    spec.predictor.predict_with_context(X_causal, [target_index]),
                    dtype=np.float64,
                ).ravel()
            elif isinstance(
                spec.predictor,
                (
                    RollingVolBaseline,
                    RollingMeanBaseline,
                    ScaledBaselineAdapter,
                    XGBoostVolatilityRegressor,
                    TunedXGBoostVolatilityRegressor,
                    BaselinePredictor,
                ),
            ):
                raw_arr = np.asarray(spec.predictor.predict(X_row), dtype=np.float64).ravel()
            else:
                raise AIEngineException(
                    f"Unsupported predictor type {type(spec.predictor).__name__}."
                )

            if len(raw_arr) != 1:
                raise AIEngineException(
                    f"Model '{spec.model_name}' returned {len(raw_arr)} values for single timestamp."
                )
            floored = apply_volatility_floor(raw_arr, min_volatility=cfg.min_volatility)
            raw_val = float(floored.raw_predictions[0])
            proc_val = float(floored.predictions[0])
            was_floored = floored.n_floored > 0

            if cfg.include_shap_attribution and isinstance(
                spec.predictor, (XGBoostVolatilityRegressor, TunedXGBoostVolatilityRegressor)
            ):
                xgb_est = (
                    spec.predictor.fitted_regressor
                    if isinstance(spec.predictor, TunedXGBoostVolatilityRegressor)
                    else spec.predictor
                )
                shap_exp = explain_single_prediction(
                    xgb_est,
                    X_row,
                    row_index=0,
                    top_k=cfg.shap_top_k,
                )
        except (DataLeakageError, ModelConvergenceError):
            raise
        except Exception as exc:
            if cfg.require_full_model_suite:
                raise AIEngineException(
                    f"RiskSignalAdapter: model '{spec.model_name}' failed inference: {exc}"
                ) from exc
            return (
                VolatilityForecastSignal(
                    model_name=spec.model_name,
                    stage=spec.stage,
                    status="FAILED",
                    status_reason=f"{type(exc).__name__}: {exc}",
                    horizon_days=spec.horizon_days,
                    raw_volatility=None,
                    floored_volatility=None,
                    was_floored=None,
                    min_volatility_floor=cfg.min_volatility,
                    gate_passed=spec.gate_passed,
                    is_reference_baseline=spec.is_reference_baseline,
                    is_derived=spec.is_derived,
                    train_end_date=effective_train_end,
                    manifest_sha256=sha_val,
                    gate_verified=spec.gate_verified,
                    gate_pooled_rmse=spec.gate_pooled_rmse,
                ),
                None,
            )

        return (
            VolatilityForecastSignal(
                model_name=spec.model_name,
                stage=spec.stage,
                status="AVAILABLE",
                status_reason=None,
                horizon_days=spec.horizon_days,
                raw_volatility=raw_val,
                floored_volatility=proc_val,
                was_floored=was_floored,
                min_volatility_floor=cfg.min_volatility,
                gate_passed=spec.gate_passed,
                is_reference_baseline=spec.is_reference_baseline,
                is_derived=spec.is_derived,
                train_end_date=effective_train_end,
                manifest_sha256=sha_val,
                gate_verified=spec.gate_verified,
                gate_pooled_rmse=spec.gate_pooled_rmse,
            ),
            shap_exp,
        )

    def _evaluate_regime_slot(
        self,
        spec: Optional[RegimeModelSpec],
        *,
        X_causal: pd.DataFrame,
        target_index: int,
        signal_ts: pd.Timestamp,
    ) -> RegimeStateSignal:
        cfg = self._config
        if spec is None or spec.detector is None:
            model_name = "gaussian_hmm" if spec is None else spec.model_name
            sha_val = spec.manifest.artifact_sha256 if spec is not None and spec.manifest is not None else None
            if cfg.require_full_model_suite:
                raise AIEngineException(
                    f"RiskSignalAdapter: required regime model '{model_name}' is unavailable."
                )
            return RegimeStateSignal(
                model_name=model_name,
                status="UNAVAILABLE",
                status_reason="Regime detector not provided / unavailable.",
                gate_passed=None if spec is None else spec.gate_passed,
                manifest_sha256=sha_val,
            )

        sha_val = spec.manifest.artifact_sha256 if spec.manifest is not None else None
        effective_train_end = (
            spec.train_end_date
            if spec.train_end_date is not None
            else (spec.manifest.train_end_date if spec.manifest is not None else None)
        )
        _enforce_purge_boundary(
            signal_ts,
            train_target_end_date=spec.train_target_end_date,
            train_end_date=effective_train_end,
            model_name=spec.model_name,
        )

        detector = spec.detector
        summary = detector.training_summary
        if not summary.converged or summary.convergence_status != "TOLERANCE_REACHED":
            raise ModelConvergenceError(
                f"RiskSignalAdapter: HMM '{spec.model_name}' is not genuinely converged "
                f"(status={summary.convergence_status!r}, converged={summary.converged})."
            )

        try:
            filtered = detector.filter_with_context(X_causal, [target_index])
        except (DataLeakageError, ModelConvergenceError):
            raise
        except Exception as exc:
            if cfg.require_full_model_suite:
                raise AIEngineException(
                    f"RiskSignalAdapter: HMM '{spec.model_name}' failed filtering: {exc}"
                ) from exc
            return RegimeStateSignal(
                model_name=spec.model_name,
                status="FAILED",
                status_reason=f"{type(exc).__name__}: {exc}",
                convergence_status=summary.convergence_status,
                gate_passed=spec.gate_passed,
                manifest_sha256=sha_val,
            )

        probs = np.asarray(filtered.probabilities[0], dtype=np.float64)
        if probs.shape != (summary.n_states,) or not np.all(np.isfinite(probs)):
            raise ModelConvergenceError("HMM filtered probabilities became non-finite.")

        probs_dict = {
            lbl: float(p) for lbl, p in zip(summary.regime_labels, probs)
        }
        map_idx = int(filtered.regime_indices[0])
        map_label = summary.regime_labels[map_idx]
        high_prob = float(probs[-1])
        safe_probs = np.clip(probs, 1e-15, 1.0)
        raw_entropy = float(max(0.0, -np.sum(probs * np.log(safe_probs))))
        norm_entropy = float(raw_entropy / math.log(summary.n_states))

        return RegimeStateSignal(
            model_name=spec.model_name,
            status="AVAILABLE",
            status_reason=None,
            inference_mode="FILTERED_CAUSAL",
            n_states=summary.n_states,
            regime_labels=summary.regime_labels,
            filtered_probabilities=probs_dict,
            most_likely_state_index=map_idx,
            most_likely_regime=map_label,
            high_volatility_probability=high_prob,
            regime_entropy=raw_entropy,
            normalized_regime_entropy=norm_entropy,
            expected_state_durations_days=summary.expected_durations,
            convergence_status=summary.convergence_status,
            gate_passed=spec.gate_passed,
            log_likelihood_per_obs=float(filtered.log_likelihood_per_obs),
            is_elevated_volatility_regime=high_prob >= cfg.high_vol_alert_threshold,
            manifest_sha256=sha_val,
        )

    def generate_signal_at_index(
        self,
        dataset: FeatureDataset,
        target_index: int,
        *,
        asset_symbol: str,
        volatility_models: Sequence[VolatilityModelSpec] = (),
        regime_model: Optional[RegimeModelSpec] = None,
    ) -> RiskSignalBundle:
        """Assemble a causally aligned ``RiskSignalBundle`` strictly at ``target_index``."""
        symbol = _require_non_empty_str(asset_symbol, "asset_symbol")
        X_causal, X_row, signal_ts, cutoff_ts = self._validate_causal_dataset_slice(
            dataset, target_index
        )
        normalized_idx = len(X_causal) - 1

        seen_names: set[str] = set()
        for spec in volatility_models:
            if not isinstance(spec, VolatilityModelSpec):
                raise AIEngineException(
                    f"RiskSignalAdapter: expected VolatilityModelSpec, got {type(spec).__name__}."
                )
            if spec.model_name in seen_names:
                raise AIEngineException(
                    f"RiskSignalAdapter: duplicate volatility model_name {spec.model_name!r}."
                )
            seen_names.add(spec.model_name)

        forecasts: Dict[str, VolatilityForecastSignal] = {}
        shap_explanation: Optional[LocalShapExplanation] = None
        uncertainty_notes: List[str] = []
        train_end_dates: Dict[str, Optional[str]] = {}
        gate_statuses: Dict[str, Optional[bool]] = {}

        for spec in volatility_models:
            if spec.is_derived and not self._config.include_hmm_implied_vol:
                uncertainty_notes.append(
                    f"Excluded derived signal '{spec.model_name}' because include_hmm_implied_vol=False."
                )
                continue
            sig, local_shap = self._evaluate_volatility_slot(
                spec,
                X_causal=X_causal,
                X_row=X_row,
                target_index=normalized_idx,
                signal_ts=signal_ts,
            )
            forecasts[sig.model_name] = sig
            train_end_dates[sig.model_name] = sig.train_end_date
            gate_statuses[sig.model_name] = sig.gate_passed
            if local_shap is not None and shap_explanation is None:
                shap_explanation = local_shap
            if sig.status != "AVAILABLE":
                uncertainty_notes.append(
                    f"Volatility model '{sig.model_name}' status={sig.status}: {sig.status_reason}"
                )
            elif sig.gate_passed is False:
                uncertainty_notes.append(
                    f"Model '{sig.model_name}' failed empirical stage gate (gate_passed=False)."
                )
            if sig.was_floored:
                uncertainty_notes.append(
                    f"Model '{sig.model_name}' raw prediction ({sig.raw_volatility:.6f}) was floored "
                    f"to {sig.min_volatility_floor:.6f}."
                )

        regime_sig = self._evaluate_regime_slot(
            regime_model,
            X_causal=X_causal,
            target_index=normalized_idx,
            signal_ts=signal_ts,
        )
        if regime_model is not None:
            effective_hmm_end = (
                regime_model.train_end_date
                if regime_model.train_end_date is not None
                else (regime_model.manifest.train_end_date if regime_model.manifest is not None else None)
            )
            train_end_dates[regime_sig.model_name] = effective_hmm_end
            gate_statuses[regime_sig.model_name] = regime_sig.gate_passed
        if regime_sig.status != "AVAILABLE":
            uncertainty_notes.append(
                f"Regime detector '{regime_sig.model_name}' status={regime_sig.status}: {regime_sig.status_reason}"
            )
        elif regime_sig.normalized_regime_entropy is not None:
            uncertainty_notes.append(
                f"Regime normalized entropy={regime_sig.normalized_regime_entropy:.4f} "
                f"(P(HighVol)={regime_sig.high_volatility_probability:.4f})."
            )

        if shap_explanation is not None:
            uncertainty_notes.append(
                f"TreeSHAP additivity error={shap_explanation.additivity_error:.2e}."
            )

        consensus = _compute_consensus_diagnostic(forecasts, self._config)
        provenance = RiskSignalProvenance(
            asset_symbol=symbol,
            signal_timestamp=signal_ts.isoformat(),
            feature_cutoff_timestamp=cutoff_ts.isoformat(),
            target_horizon_days=self._config.horizon_days,
            trading_days_per_year=self._config.trading_days_per_year,
            data_snapshot_hash=dataset.data_snapshot_hash,
            train_end_dates=train_end_dates,
            gate_statuses=gate_statuses,
            uncertainty_notes=tuple(uncertainty_notes),
            dependency_versions=_collect_ai_dependency_versions(),
        )

        return RiskSignalBundle(
            asset_symbol=symbol,
            signal_timestamp=signal_ts,
            volatility_forecasts=forecasts,
            regime_signal=regime_sig,
            uncertainty_summary=consensus,
            shap_explanation=shap_explanation,
            provenance=provenance,
        )

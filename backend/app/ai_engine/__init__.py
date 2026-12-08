"""Quantamental AI - AI Risk Lab Engine (Module B).

Step 3.0 Infrastructure & Anti-Leakage Core:
    - ``feature_pipeline``: Strictly causal lagged features (tau <= t-1) on log returns.
    - ``splitters``: Chronological expanding/rolling walk-forward splitters with purge gaps.
    - ``registry``: Local artifact persistence with SHA-256 integrity & manifests.

Step 3.1 Historical Baseline Models:
    - ``baselines``: RollingVolBaseline, RollingMeanBaseline, OLSBaseline, RidgeBaseline,
      and explicit ForecastFloorPolicy / apply_volatility_floor post-processing.
    - ``metrics``: RMSE, MAE, R², normalized Patton (2011) QLIKE, and BaselineMetrics.
    - ``evaluation``: Walk-forward evaluation harness (``evaluate_baselines``, ``aggregate_metrics``).

Step 3.2 XGBoost Volatility Forecasting + TreeSHAP Explainability:
    - ``tree_models``: XGBoostVolatilityRegressor (fixed), TunedXGBoostVolatilityRegressor
      (nested purged chronological tuning), and XGBoostHyperparameters.
    - ``explainability``: TreeSHAP global and local explanations with additivity checks.

Step 3.3 PyTorch LSTM Volatility Forecasting:
    - ``deep_models.lstm``: LSTMVolatilityForecaster (Option B early stopping + full outer refit),
      LSTMConfig, LSTMTrainingHistory, VolatilityLSTMNet.

Step 3.4 Gaussian HMM Market Regime Detection:
    - ``regime_detection``: GaussianHMMRegimeDetector (strictly causal forward filtering),
      HMMConfig, HMMTrainingSummary, FilteredRegimeResult, HMMImpliedVolatilityForecaster,
      evaluate_regime_walk_forward.

Step 3.5 Risk Signals Integration:
    - ``risk_signals``: Bounded RiskSignalAdapter, ScaledBaselineAdapter, immutable
      RiskSignalBundle & advisory PortfolioWithRiskSignals (Phase 2 isolated).
"""

from app.ai_engine.baselines import (
    DEFAULT_MIN_ANNUALIZED_VOL,
    BaselinePredictor,
    ForecastFloorPolicy,
    OLSBaseline,
    PostProcessedForecast,
    RidgeBaseline,
    RollingMeanBaseline,
    RollingVolBaseline,
    apply_volatility_floor,
)
from app.ai_engine.deep_models import (
    LSTMConfig,
    LSTMTrainingHistory,
    LSTMVolatilityForecaster,
    VolatilityLSTMNet,
)
from app.ai_engine.evaluation import (
    DEFAULT_GATE32_MAX_MAE_DETERIORATION_PCT,
    DEFAULT_GATE32_MAX_QLIKE_DETERIORATION,
    STAGE1_BASELINE_NAMES,
    STAGE3_COMPARATOR_NAMES,
    Gate32Report,
    Gate33Report,
    SequenceContextPredictor,
    aggregate_metrics,
    evaluate_baselines,
    evaluate_stage2_gate,
    evaluate_stage3_gate,
)
from app.ai_engine.explainability import (
    GlobalShapSummary,
    LocalShapExplanation,
    compute_global_shap,
    explain_single_prediction,
)
from app.ai_engine.feature_pipeline import (
    DEFAULT_HORIZON_DAYS,
    DEFAULT_RETURN_LAGS,
    DEFAULT_ROLLING_WINDOWS,
    FeatureDataset,
    build_volatility_features,
)
from app.ai_engine.metrics import (
    BaselineMetrics,
    mae,
    qlike,
    r_squared,
    rmse,
)
from app.ai_engine.regime_detection import (
    DEFAULT_HMM_OBSERVATION_FEATURES,
    ConvergenceStatus,
    CovarianceType,
    FilteredRegimeResult,
    GaussianHMMRegimeDetector,
    HMMConfig,
    HMMImpliedVolatilityForecaster,
    HMMTrainingSummary,
    RegimeEvaluationReport,
    RegimeFoldDiagnostics,
    evaluate_regime_walk_forward,
)
from app.ai_engine.registry import (
    ArtifactFormat,
    ModelManifest,
    ModelRegistry,
)
from app.ai_engine.risk_signals import (
    AggregationPolicy,
    ModelStage,
    PortfolioWithRiskSignals,
    RegimeModelSpec,
    RegimeStateSignal,
    RiskSignalAdapter,
    RiskSignalBundle,
    RiskSignalConfig,
    RiskSignalProvenance,
    ScaledBaselineAdapter,
    SlotStatus,
    VolatilityConsensusDiagnostic,
    VolatilityForecastSignal,
    VolatilityModelSpec,
    attach_advisory_risk_signals,
)
from app.ai_engine.splitters import (
    ScaledFoldData,
    SplitMode,
    WalkForwardSplit,
    WalkForwardSplitter,
    scale_fold_features,
)
from app.ai_engine.tree_models import (
    DEFAULT_XGBOOST_PARAM_GRID,
    TunedXGBoostVolatilityRegressor,
    XGBoostHyperparameters,
    XGBoostVolatilityRegressor,
)

__all__ = [
    "AggregationPolicy",
    "ArtifactFormat",
    "BaselineMetrics",
    "BaselinePredictor",
    "DEFAULT_GATE32_MAX_MAE_DETERIORATION_PCT",
    "DEFAULT_GATE32_MAX_QLIKE_DETERIORATION",
    "DEFAULT_HMM_OBSERVATION_FEATURES",
    "DEFAULT_HORIZON_DAYS",
    "DEFAULT_MIN_ANNUALIZED_VOL",
    "DEFAULT_RETURN_LAGS",
    "DEFAULT_ROLLING_WINDOWS",
    "DEFAULT_XGBOOST_PARAM_GRID",
    "ConvergenceStatus",
    "CovarianceType",
    "FeatureDataset",
    "FilteredRegimeResult",
    "ForecastFloorPolicy",
    "Gate32Report",
    "Gate33Report",
    "GaussianHMMRegimeDetector",
    "GlobalShapSummary",
    "HMMConfig",
    "HMMImpliedVolatilityForecaster",
    "HMMTrainingSummary",
    "LSTMConfig",
    "LSTMTrainingHistory",
    "LSTMVolatilityForecaster",
    "LocalShapExplanation",
    "ModelManifest",
    "ModelRegistry",
    "ModelStage",
    "OLSBaseline",
    "PortfolioWithRiskSignals",
    "PostProcessedForecast",
    "RegimeEvaluationReport",
    "RegimeFoldDiagnostics",
    "RegimeModelSpec",
    "RegimeStateSignal",
    "RidgeBaseline",
    "RiskSignalAdapter",
    "RiskSignalBundle",
    "RiskSignalConfig",
    "RiskSignalProvenance",
    "RollingMeanBaseline",
    "RollingVolBaseline",
    "STAGE1_BASELINE_NAMES",
    "STAGE3_COMPARATOR_NAMES",
    "ScaledBaselineAdapter",
    "ScaledFoldData",
    "SequenceContextPredictor",
    "SlotStatus",
    "SplitMode",
    "TunedXGBoostVolatilityRegressor",
    "VolatilityConsensusDiagnostic",
    "VolatilityForecastSignal",
    "VolatilityLSTMNet",
    "VolatilityModelSpec",
    "WalkForwardSplit",
    "WalkForwardSplitter",
    "XGBoostHyperparameters",
    "XGBoostVolatilityRegressor",
    "aggregate_metrics",
    "apply_volatility_floor",
    "attach_advisory_risk_signals",
    "build_volatility_features",
    "compute_global_shap",
    "evaluate_baselines",
    "evaluate_regime_walk_forward",
    "evaluate_stage2_gate",
    "evaluate_stage3_gate",
    "explain_single_prediction",
    "mae",
    "qlike",
    "r_squared",
    "rmse",
    "scale_fold_features",
]

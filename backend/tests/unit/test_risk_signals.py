"""Focused unit, numerical parity, anti-leakage, gate, and Phase 2 isolation tests for Phase 3.5.1."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from types import MappingProxyType
from typing import Dict

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from app.ai_engine import (
    BaselinePredictor,
    Gate32Report,
    Gate33Report,
    GaussianHMMRegimeDetector,
    HMMConfig,
    HMMImpliedVolatilityForecaster,
    LSTMConfig,
    LSTMVolatilityForecaster,
    OLSBaseline,
    PortfolioWithRiskSignals,
    RegimeModelSpec,
    RidgeBaseline,
    RiskSignalAdapter,
    RiskSignalBundle,
    RiskSignalConfig,
    RollingMeanBaseline,
    RollingVolBaseline,
    ScaledBaselineAdapter,
    VolatilityForecastSignal,
    VolatilityModelSpec,
    WalkForwardSplitter,
    XGBoostHyperparameters,
    XGBoostVolatilityRegressor,
    apply_volatility_floor,
    attach_advisory_risk_signals,
    build_volatility_features,
    scale_fold_features,
)
from app.ai_engine.regime_detection import HMMTrainingSummary
from app.core.exceptions import (
    AIEngineException,
    ArtifactIntegrityError,
    DataLeakageError,
    InsufficientDataError,
    ModelConvergenceError,
)
from app.portfolio_engine import (
    EfficientFrontierResult,
    FrontierPortfolio,
    OptimizationResult,
    TangencyOptimizationResult,
    calculate_expected_returns,
    calculate_sample_covariance,
    calculate_simple_returns,
    compute_efficient_frontier,
    optimize_global_minimum_variance,
    optimize_maximum_sharpe_ratio,
)


def _make_single_asset_prices(n_days: int = 440, seed: int = 351) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    vols = np.where((np.arange(n_days) % 120) < 70, 0.009, 0.025)
    rets = rng.normal(loc=0.0002, scale=vols, size=n_days)
    prices = 1500.0 * np.exp(np.cumsum(rets))
    return pd.Series(prices.tolist(), index=dates, name="RELIANCE.NS", dtype=float)


def _make_multi_asset_prices(n_days: int = 320, seed: int = 777) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    tickers = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS"]
    drifts = np.array([0.0005, 0.0004, 0.0003, 0.00045])
    cov_daily = np.array(
        [
            [0.00022, 0.00006, 0.00008, 0.00005],
            [0.00006, 0.00018, 0.00005, 0.00010],
            [0.00008, 0.00005, 0.00020, 0.00006],
            [0.00005, 0.00010, 0.00006, 0.00019],
        ]
    )
    rets = rng.multivariate_normal(drifts, cov_daily, size=n_days)
    levels = 1000.0 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(levels, index=dates, columns=tickers)


class _ConstantOrFailingPredictor(BaselinePredictor):
    def __init__(self, *, val: float = 0.2, raise_err: bool = False, name: str = "custom_pred") -> None:
        self._val = val
        self._raise_err = raise_err
        self._name = name

    @property
    def model_name(self) -> str:
        return self._name

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "_ConstantOrFailingPredictor":
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        if self._raise_err:
            raise RuntimeError("simulated runtime prediction error")
        return np.full(len(X_test), self._val, dtype=np.float64)


def test_config_and_spec_validation() -> None:
    """Validate RiskSignalConfig, VolatilityModelSpec gate semantics, and RegimeModelSpec checks."""
    with pytest.raises(AIEngineException):
        RiskSignalConfig(horizon_days=0)
    with pytest.raises(AIEngineException):
        RiskSignalConfig(horizon_days=True)  # type: ignore[arg-type]
    with pytest.raises(AIEngineException):
        RiskSignalConfig(min_volatility=0.0)
    with pytest.raises(AIEngineException):
        RiskSignalConfig(high_vol_alert_threshold=1.0)
    with pytest.raises(AIEngineException):
        RiskSignalConfig(model_aggregation_policy="WEIGHTED_AVERAGE")  # type: ignore[arg-type]

    prices = _make_single_asset_prices(n_days=260, seed=1)
    ds = build_volatility_features(prices, horizon_days=21)
    rv = RollingVolBaseline(window=21).fit(ds.X.iloc[:100], ds.y.iloc[:100])

    # Stage 1 reference baselines automatically set is_reference_baseline=True and forbid gate_passed != None
    s1 = VolatilityModelSpec("rolling_vol_21d", "STAGE_1_BASELINE", rv)
    assert s1.is_reference_baseline is True
    assert s1.gate_passed is None
    with pytest.raises(AIEngineException):
        VolatilityModelSpec("rolling_vol_21d", "STAGE_1_BASELINE", rv, gate_passed=True)
    with pytest.raises(AIEngineException):
        VolatilityModelSpec("xgb", "STAGE_2_XGBOOST", None, is_reference_baseline=True)
    with pytest.raises(AIEngineException):
        VolatilityModelSpec("hmm_iv", "STAGE_4_HMM_DERIVED", None, is_derived=False)

    # Raw OLS/Ridge without ScaledBaselineAdapter must be rejected
    ols = OLSBaseline()
    with pytest.raises(AIEngineException):
        VolatilityModelSpec("ols", "STAGE_1_BASELINE", ols)

    # Duplicate model names rejected at inference
    adapter = RiskSignalAdapter()
    with pytest.raises(AIEngineException):
        adapter.generate_signal_at_index(
            ds,
            120,
            asset_symbol="RELIANCE.NS",
            volatility_models=[s1, s1],
        )


def test_scaled_baseline_adapter_numerical_parity_and_column_checks() -> None:
    """ScaledBaselineAdapter must match ScaledFoldData predictions exactly and reject bad columns/refits."""
    prices = _make_single_asset_prices(n_days=340, seed=2)
    ds = build_volatility_features(prices, horizon_days=21)
    splitter = WalkForwardSplitter(mode="expanding", train_size=180, test_size=30, horizon_days=21)
    fold = next(splitter.split(ds.X, ds.y))
    scaled = scale_fold_features(ds.X, ds.y, fold)

    ols = OLSBaseline().fit(scaled.X_train, scaled.y_train)
    ridge = RidgeBaseline(alpha=1.0).fit(scaled.X_train, scaled.y_train)

    # Unfitted OLS or wrong model type rejected
    with pytest.raises(AIEngineException):
        ScaledBaselineAdapter(OLSBaseline(), scaled.scaler, list(ds.X.columns))
    with pytest.raises(AIEngineException):
        ScaledBaselineAdapter(RollingVolBaseline(21), scaled.scaler, list(ds.X.columns))  # type: ignore[arg-type]

    ols_adapter = ScaledBaselineAdapter.from_scaled_fold(ols, scaled, horizon_days=21)
    ridge_adapter = ScaledBaselineAdapter.from_scaled_fold(ridge, scaled, horizon_days=21)

    te_idx = fold.test_indices.tolist()
    X_raw_test = ds.X.iloc[te_idx]

    np.testing.assert_allclose(ols_adapter.predict(X_raw_test), ols.predict(scaled.X_test), atol=1e-13)
    np.testing.assert_allclose(ridge_adapter.predict(X_raw_test), ridge.predict(scaled.X_test), atol=1e-13)

    # Prevent double-fitting
    with pytest.raises(AIEngineException):
        ols_adapter.fit(ds.X.iloc[:50], ds.y.iloc[:50])

    # Reject missing, extra, and reordered columns
    with pytest.raises(AIEngineException):
        ols_adapter.predict(X_raw_test.drop(columns=[ds.feature_names[0]]))
    X_extra = X_raw_test.copy()
    X_extra["extra_col"] = 0.0
    with pytest.raises(AIEngineException):
        ols_adapter.predict(X_extra)
    X_reordered = X_raw_test[list(reversed(ds.feature_names))]
    with pytest.raises(AIEngineException):
        ols_adapter.predict(X_reordered)

    # DataFrame-fitted StandardScaler & LinearRegression enforce exact feature_names_in_ identity/order
    from sklearn.linear_model import LinearRegression

    X_tr_df = ds.X.iloc[fold.train_indices.tolist()]
    y_tr_df = ds.y.iloc[fold.train_indices.tolist()]
    df_scaler = StandardScaler().fit(X_tr_df)
    X_tr_scaled_df = pd.DataFrame(
        df_scaler.transform(X_tr_df),
        index=X_tr_df.index,
        columns=X_tr_df.columns,
    )
    ols_named = OLSBaseline()
    ols_named._model = LinearRegression().fit(X_tr_scaled_df, y_tr_df)
    ols_named_adapter = ScaledBaselineAdapter(ols_named, df_scaler, list(X_tr_df.columns))
    np.testing.assert_allclose(
        ols_named_adapter.predict(X_raw_test),
        ols_adapter.predict(X_raw_test),
        atol=1e-13,
    )
    # Reordered feature_names with identical dimension must be rejected against scaler.feature_names_in_
    with pytest.raises(AIEngineException, match="feature_names_in_"):
        ScaledBaselineAdapter(ols, df_scaler, list(reversed(list(X_tr_df.columns))))
    # Same length but wrong feature name must be rejected
    renamed_cols = ["wrong_feature_name", *list(X_tr_df.columns)[1:]]
    with pytest.raises(AIEngineException, match="feature_names_in_"):
        ScaledBaselineAdapter(ols, df_scaler, renamed_cols)
    # Matching DataFrame-fitted scaler vs mismatched model.feature_names_in_ must also fail
    df_scaler_unrestricted = StandardScaler().fit(np.asarray(X_tr_df, dtype=np.float64))
    with pytest.raises(AIEngineException, match="feature_names_in_"):
        ScaledBaselineAdapter(ols_named, df_scaler_unrestricted, list(reversed(list(X_tr_df.columns))))


def test_single_timestamp_full_suite_parity_causal_invariance_and_json() -> None:
    """Verify full Stage 1-4 parity, TreeSHAP additivity, future perturbation invariance, and strict JSON."""
    prices = _make_single_asset_prices(n_days=440, seed=3)
    ds = build_volatility_features(prices, horizon_days=21)
    splitter = WalkForwardSplitter(mode="rolling", train_size=220, test_size=40, horizon_days=21)
    fold = list(splitter.split(ds.X, ds.y))[1]
    tr_idx = fold.train_indices.tolist()
    te_idx = fold.test_indices.tolist()
    target_idx = te_idx[5]

    scaled = scale_fold_features(ds.X, ds.y, fold)
    X_tr_raw, y_tr = ds.X.iloc[tr_idx], ds.y.iloc[tr_idx]

    rv21 = RollingVolBaseline(21).fit(X_tr_raw, y_tr)
    rm21 = RollingMeanBaseline(21).fit(X_tr_raw, y_tr)
    ridge = ScaledBaselineAdapter.from_scaled_fold(
        RidgeBaseline(alpha=1.0).fit(scaled.X_train, scaled.y_train),
        scaled,
        horizon_days=21,
    )
    xgb = XGBoostVolatilityRegressor(
        params=XGBoostHyperparameters(n_estimators=40, max_depth=3, random_state=42)
    ).fit(X_tr_raw, y_tr)
    lstm = LSTMVolatilityForecaster(
        config=LSTMConfig(sequence_length=15, hidden_size=16, max_epochs=5, patience=2, random_seed=42)
    ).fit(X_tr_raw, y_tr)
    hmm = GaussianHMMRegimeDetector(
        config=HMMConfig(n_states=2, covariance_type="diag", random_seed=42)
    ).fit(X_tr_raw, y_train=y_tr)
    hmm_iv = HMMImpliedVolatilityForecaster(
        config=HMMConfig(n_states=2, covariance_type="diag", random_seed=42)
    ).fit(X_tr_raw, y_train=y_tr)

    tr_end_str = str(fold.train_end_date.date())
    tr_tgt_end_str = str(pd.Timestamp(ds.target_end_dates[tr_idx[-1]]).date())

    vol_specs = [
        VolatilityModelSpec("rolling_vol_21d", "STAGE_1_BASELINE", rv21),
        VolatilityModelSpec("rolling_mean_21d", "STAGE_1_BASELINE", rm21),
        VolatilityModelSpec(
            "ridge_alpha_1",
            "STAGE_1_BASELINE",
            ridge,
            train_end_date=tr_end_str,
            train_target_end_date=tr_tgt_end_str,
        ),
        VolatilityModelSpec(
            "xgboost_fixed",
            "STAGE_2_XGBOOST",
            xgb,
            gate_passed=False,
            train_end_date=tr_end_str,
            train_target_end_date=tr_tgt_end_str,
        ),
        VolatilityModelSpec(
            "lstm_vol",
            "STAGE_3_LSTM",
            lstm,
            gate_passed=False,
            train_end_date=tr_end_str,
            train_target_end_date=tr_tgt_end_str,
        ),
        VolatilityModelSpec(
            "hmm_implied_vol",
            "STAGE_4_HMM_DERIVED",
            hmm_iv,
            is_derived=True,
            train_end_date=tr_end_str,
            train_target_end_date=tr_tgt_end_str,
        ),
    ]
    regime_spec = RegimeModelSpec(
        detector=hmm,
        train_end_date=tr_end_str,
        train_target_end_date=tr_tgt_end_str,
    )

    cfg = RiskSignalConfig(
        horizon_days=21,
        include_hmm_implied_vol=True,
        include_shap_attribution=True,
        model_aggregation_policy="NONE",
    )
    adapter = RiskSignalAdapter(config=cfg)
    bundle = adapter.generate_signal_at_index(
        ds,
        target_idx,
        asset_symbol="RELIANCE.NS",
        volatility_models=vol_specs,
        regime_model=regime_spec,
    )
    assert isinstance(bundle, RiskSignalBundle)

    # Exact parity against standalone stage calls
    X_causal = ds.X.iloc[: target_idx + 1]
    X_row = ds.X.iloc[[target_idx]]
    assert bundle.volatility_forecasts["rolling_vol_21d"].raw_volatility == pytest.approx(
        float(rv21.predict(X_row)[0]), rel=1e-13
    )
    assert bundle.volatility_forecasts["ridge_alpha_1"].raw_volatility == pytest.approx(
        float(ridge.predict(X_row)[0]), rel=1e-13
    )
    assert bundle.volatility_forecasts["xgboost_fixed"].raw_volatility == pytest.approx(
        float(xgb.predict(X_row)[0]), rel=1e-13
    )
    assert bundle.volatility_forecasts["lstm_vol"].raw_volatility == pytest.approx(
        float(lstm.predict_with_context(X_causal, [target_idx])[0]), rel=1e-13
    )
    assert bundle.volatility_forecasts["hmm_implied_vol"].is_derived is True
    assert bundle.volatility_forecasts["hmm_implied_vol"].raw_volatility == pytest.approx(
        float(hmm_iv.predict_with_context(X_causal, [target_idx])[0]), rel=1e-13
    )

    # TreeSHAP local explanation & additivity
    assert bundle.shap_explanation is not None
    assert bundle.shap_explanation.additivity_error <= 1e-4

    # Stage 4 HMM filtered probabilities & Shannon entropy
    hmm_expected = hmm.filter_with_context(X_causal, [target_idx])
    p_exp = hmm_expected.probabilities[0]
    assert bundle.regime_signal.inference_mode == "FILTERED_CAUSAL"
    assert bundle.regime_signal.gate_passed is None
    assert bundle.regime_signal.convergence_status == "TOLERANCE_REACHED"
    assert bundle.regime_signal.high_volatility_probability == pytest.approx(float(p_exp[-1]), abs=1e-13)
    expected_entropy = float(-np.sum(p_exp * np.log(np.clip(p_exp, 1e-15, 1.0))))
    assert bundle.regime_signal.regime_entropy == pytest.approx(expected_entropy, abs=1e-12)
    assert bundle.regime_signal.normalized_regime_entropy == pytest.approx(
        expected_entropy / math.log(2), abs=1e-12
    )

    # Consensus counts native only (excludes derived hmm_implied_vol) & uses ddof=0
    native_vals = [
        float(val)
        for k in ("rolling_vol_21d", "rolling_mean_21d", "ridge_alpha_1", "xgboost_fixed", "lstm_vol")
        if (val := bundle.volatility_forecasts[k].floored_volatility) is not None
    ]
    assert bundle.uncertainty_summary.n_available_native_forecasts == 5
    assert bundle.uncertainty_summary.forecast_std == pytest.approx(float(np.std(native_vals, ddof=0)), rel=1e-12)
    assert bundle.uncertainty_summary.recommended_reference_model is None
    assert bundle.uncertainty_summary.gate_qualified_models == ()
    assert set(bundle.uncertainty_summary.reference_baseline_names) == {
        "rolling_vol_21d",
        "rolling_mean_21d",
        "ridge_alpha_1",
    }

    # Future price perturbation after target_idx leaves bundle completely invariant
    prices_shock = prices.copy()
    target_date = pd.Timestamp(ds.X.index[target_idx])
    prices_shock.loc[prices_shock.index > target_date] = prices_shock.loc[prices_shock.index > target_date] * 2.5
    ds_shock = build_volatility_features(prices_shock, horizon_days=21)
    bundle_shock = adapter.generate_signal_at_index(
        ds_shock,
        target_idx,
        asset_symbol="RELIANCE.NS",
        volatility_models=vol_specs,
        regime_model=regime_spec,
    )
    for k in bundle.volatility_forecasts:
        assert bundle.volatility_forecasts[k].floored_volatility == pytest.approx(
            bundle_shock.volatility_forecasts[k].floored_volatility, abs=1e-13
        )
    assert bundle.regime_signal.high_volatility_probability == pytest.approx(
        bundle_shock.regime_signal.high_volatility_probability, abs=1e-13
    )

    # Deep immutability of all nested mappings on RiskSignalBundle and child signals
    assert isinstance(bundle.volatility_forecasts, MappingProxyType)
    assert isinstance(bundle.regime_signal.filtered_probabilities, MappingProxyType)
    assert isinstance(bundle.provenance.train_end_dates, MappingProxyType)
    assert isinstance(bundle.provenance.gate_statuses, MappingProxyType)
    assert isinstance(bundle.provenance.dependency_versions, MappingProxyType)
    with pytest.raises(TypeError):
        bundle.volatility_forecasts["tampered"] = bundle.volatility_forecasts["rolling_vol_21d"]  # type: ignore[index]
    with pytest.raises(TypeError):
        assert bundle.regime_signal.filtered_probabilities is not None
        bundle.regime_signal.filtered_probabilities["tampered"] = 0.5  # type: ignore[index]
    with pytest.raises(TypeError):
        bundle.provenance.train_end_dates["tampered"] = "2099-01-01"  # type: ignore[index]
    with pytest.raises(TypeError):
        bundle.provenance.gate_statuses["tampered"] = True  # type: ignore[index]
    with pytest.raises(TypeError):
        bundle.provenance.dependency_versions["numpy"] = "0.0.0"  # type: ignore[index]
    assert bundle.shap_explanation is not None
    assert isinstance(bundle.shap_explanation.feature_values, MappingProxyType)
    assert isinstance(bundle.shap_explanation.shap_values, MappingProxyType)
    with pytest.raises(TypeError):
        bundle.shap_explanation.feature_values["tampered"] = 0.0  # type: ignore[index]
    with pytest.raises(TypeError):
        bundle.shap_explanation.shap_values["tampered"] = 0.0  # type: ignore[index]

    # Strict RFC 8259 JSON serializability preserves nested MappingProxyType structures as JSON objects
    as_dict = bundle.to_dict()
    encoded = json.dumps(as_dict, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["asset_symbol"] == "RELIANCE.NS"
    assert decoded["regime_signal"]["inference_mode"] == "FILTERED_CAUSAL"
    assert isinstance(decoded["volatility_forecasts"], dict)
    assert isinstance(decoded["regime_signal"]["filtered_probabilities"], dict)
    assert isinstance(decoded["provenance"]["gate_statuses"], dict)
    assert isinstance(decoded["shap_explanation"]["shap_values"], dict)


def test_purge_boundary_horizon_mismatch_and_convergence_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforce purge boundaries, horizon checks, unconverged HMM rejection, and negative flooring."""
    prices = _make_single_asset_prices(n_days=340, seed=4)
    ds = build_volatility_features(prices, horizon_days=21)
    signal_idx = 220
    signal_date_str = str(pd.Timestamp(ds.X.index[signal_idx]).date())

    adapter = RiskSignalAdapter(RiskSignalConfig(horizon_days=21, min_volatility=1e-3))

    # 1. Dataset horizon mismatch
    ds_h10 = build_volatility_features(prices, horizon_days=10)
    with pytest.raises(AIEngineException):
        adapter.generate_signal_at_index(ds_h10, 100, asset_symbol="RELIANCE.NS")

    # 2. Model horizon mismatch
    rv = RollingVolBaseline(21).fit(ds.X.iloc[:150], ds.y.iloc[:150])
    with pytest.raises(AIEngineException):
        adapter.generate_signal_at_index(
            ds,
            signal_idx,
            asset_symbol="RELIANCE.NS",
            volatility_models=[VolatilityModelSpec("rv_h10", "STAGE_1_BASELINE", rv, horizon_days=10)],
        )

    # 3. Purge boundary violation: signal_timestamp <= train_target_end_date or <= train_end_date
    with pytest.raises(DataLeakageError):
        adapter.generate_signal_at_index(
            ds,
            signal_idx,
            asset_symbol="RELIANCE.NS",
            volatility_models=[
                VolatilityModelSpec(
                    "rv",
                    "STAGE_1_BASELINE",
                    rv,
                    train_end_date=str(pd.Timestamp(ds.X.index[190]).date()),
                    train_target_end_date=signal_date_str,
                )
            ],
        )
    with pytest.raises(DataLeakageError):
        adapter.generate_signal_at_index(
            ds,
            signal_idx,
            asset_symbol="RELIANCE.NS",
            volatility_models=[
                VolatilityModelSpec(
                    "rv",
                    "STAGE_1_BASELINE",
                    rv,
                    train_end_date=signal_date_str,
                )
            ],
        )

    # 4. Unconverged HMM must fail loudly with ModelConvergenceError
    hmm = GaussianHMMRegimeDetector(HMMConfig(n_states=2, random_seed=42)).fit(ds.X.iloc[:180])
    bad_summary = HMMTrainingSummary(
        n_states=hmm.training_summary.n_states,
        observation_features=hmm.training_summary.observation_features,
        regime_labels=hmm.training_summary.regime_labels,
        state_order=hmm.training_summary.state_order,
        transmat=hmm.training_summary.transmat,
        startprob=hmm.training_summary.startprob,
        stationary_distribution=hmm.training_summary.stationary_distribution,
        expected_durations=hmm.training_summary.expected_durations,
        state_occupancy=hmm.training_summary.state_occupancy,
        unscaled_volatility_levels=hmm.training_summary.unscaled_volatility_levels,
        train_log_likelihood=hmm.training_summary.train_log_likelihood,
        n_iter=hmm.training_summary.n_iter,
        converged=False,
        convergence_status="MAX_ITERATIONS_REACHED",
    )
    monkeypatch.setattr(hmm, "_summary", bad_summary)
    with pytest.raises(ModelConvergenceError):
        adapter.generate_signal_at_index(
            ds,
            signal_idx,
            asset_symbol="RELIANCE.NS",
            regime_model=RegimeModelSpec(detector=hmm),
        )

    # 5. Raw vs floored preservation for negative forecast
    neg_pred = _ConstantOrFailingPredictor(val=-0.05, name="neg_linear")
    b_floor = adapter.generate_signal_at_index(
        ds,
        signal_idx,
        asset_symbol="RELIANCE.NS",
        volatility_models=[VolatilityModelSpec("neg_linear", "STAGE_1_BASELINE", neg_pred)],
    )
    sig_neg = b_floor.volatility_forecasts["neg_linear"]
    assert sig_neg.raw_volatility == pytest.approx(-0.05)
    assert sig_neg.floored_volatility == pytest.approx(1e-3)
    assert sig_neg.was_floored is True
    assert sig_neg.raw_volatility == pytest.approx(
        float(apply_volatility_floor(np.array([-0.05]), min_volatility=1e-3).raw_predictions[0])
    )


def _make_gate32_report(
    model_name: str,
    *,
    gate_passed: bool,
    pooled_rmse: float,
) -> Gate32Report:
    best_rmse = 0.050
    rmse_imp_pct = 100.0 * (best_rmse - pooled_rmse) / best_rmse
    primary_ok = pooled_rmse < best_rmse
    model_mae = 0.030 if gate_passed else 0.042
    best_mae = 0.035
    mae_det_pct = 100.0 * (model_mae - best_mae) / best_mae
    mae_ok = mae_det_pct <= 5.0
    model_qlike = 0.10 if gate_passed else 0.20
    best_qlike = 0.12
    qlike_det = model_qlike - best_qlike
    qlike_ok = qlike_det <= 0.05
    return Gate32Report(
        xgb_model_name=model_name,
        best_baseline_name="rolling_vol_21d",
        baseline_names=("rolling_vol_21d",),
        xgb_pooled_rmse=pooled_rmse,
        best_baseline_pooled_rmse=best_rmse,
        rmse_improvement_pct=rmse_imp_pct,
        primary_rmse_improved=primary_ok,
        xgb_pooled_mae=model_mae,
        best_baseline_pooled_mae=best_mae,
        mae_deterioration_pct=mae_det_pct,
        mae_guardrail_passed=mae_ok,
        xgb_pooled_qlike=model_qlike,
        best_baseline_pooled_qlike=best_qlike,
        qlike_deterioration=qlike_det,
        qlike_guardrail_passed=qlike_ok,
        xgb_pooled_r2=0.35 if gate_passed else 0.05,
        xgb_floored_pct=0.0,
        fold_win_rate=0.75 if gate_passed else 0.25,
        n_folds=4,
        gate_passed=primary_ok and mae_ok and qlike_ok,
    )


def _make_gate33_report(
    model_name: str,
    *,
    gate_passed: bool,
    pooled_rmse: float,
) -> Gate33Report:
    best_rmse = 0.045
    rmse_imp_pct = 100.0 * (best_rmse - pooled_rmse) / best_rmse
    primary_ok = pooled_rmse < best_rmse
    model_mae = 0.028 if gate_passed else 0.038
    best_mae = 0.032
    mae_det_pct = 100.0 * (model_mae - best_mae) / best_mae
    mae_ok = mae_det_pct <= 5.0
    model_qlike = 0.095 if gate_passed else 0.18
    best_qlike = 0.11
    qlike_det = model_qlike - best_qlike
    qlike_ok = qlike_det <= 0.05
    return Gate33Report(
        lstm_model_name=model_name,
        best_comparator_name="xgboost_default",
        comparator_names=("rolling_vol_21d", "xgboost_default"),
        lstm_pooled_rmse=pooled_rmse,
        best_comparator_pooled_rmse=best_rmse,
        rmse_improvement_pct=rmse_imp_pct,
        primary_rmse_improved=primary_ok,
        lstm_pooled_mae=model_mae,
        best_comparator_pooled_mae=best_mae,
        mae_deterioration_pct=mae_det_pct,
        mae_guardrail_passed=mae_ok,
        lstm_pooled_qlike=model_qlike,
        best_comparator_pooled_qlike=best_qlike,
        qlike_deterioration=qlike_det,
        qlike_guardrail_passed=qlike_ok,
        lstm_pooled_r2=0.38 if gate_passed else 0.04,
        lstm_floored_pct=0.0,
        fold_win_rate=0.75 if gate_passed else 0.25,
        n_folds=4,
        gate_passed=primary_ok and mae_ok and qlike_ok,
    )


def _assert_optimization_results_identical(
    a: OptimizationResult,
    b: OptimizationResult,
) -> None:
    np.testing.assert_array_equal(np.asarray(a.weights), np.asarray(b.weights))
    assert list(a.weights.index) == list(b.weights.index)
    assert a.variance == b.variance
    assert a.volatility == b.volatility
    assert a.objective_value == b.objective_value
    assert a.success == b.success
    assert a.status == b.status
    assert a.message == b.message
    assert a.iterations == b.iterations
    assert a.fallback_executed == b.fallback_executed
    assert a.metadata == b.metadata


def _assert_tangency_results_identical(
    a: TangencyOptimizationResult,
    b: TangencyOptimizationResult,
) -> None:
    np.testing.assert_array_equal(np.asarray(a.weights), np.asarray(b.weights))
    assert list(a.weights.index) == list(b.weights.index)
    assert a.expected_return == b.expected_return
    assert a.variance == b.variance
    assert a.volatility == b.volatility
    assert a.risk_free_rate == b.risk_free_rate
    assert a.sharpe_ratio == b.sharpe_ratio
    assert a.success == b.success
    assert a.status == b.status
    assert a.message == b.message
    assert a.iterations == b.iterations
    assert a.fallback_executed == b.fallback_executed
    assert a.metadata == b.metadata


def _assert_frontier_point_identical(a: FrontierPortfolio, b: FrontierPortfolio) -> None:
    np.testing.assert_array_equal(np.asarray(a.weights), np.asarray(b.weights))
    assert list(a.weights.index) == list(b.weights.index)
    assert a.target_return == b.target_return
    assert a.expected_return == b.expected_return
    assert a.variance == b.variance
    assert a.volatility == b.volatility
    assert a.is_efficient == b.is_efficient
    assert a.success == b.success
    assert a.solver_status == b.solver_status
    assert a.solver_message == b.solver_message
    assert a.iterations == b.iterations
    assert a.fallback_executed == b.fallback_executed
    assert a.classification_valid == b.classification_valid


def _assert_frontier_results_identical(
    a: EfficientFrontierResult,
    b: EfficientFrontierResult,
) -> None:
    assert a.number_of_points == b.number_of_points
    assert a.minimum_feasible_return == b.minimum_feasible_return
    assert a.maximum_feasible_return == b.maximum_feasible_return
    assert a.success == b.success
    assert a.fallback_executed == b.fallback_executed
    assert a.classification_valid == b.classification_valid
    assert a.metadata == b.metadata
    _assert_optimization_results_identical(a.gmv_portfolio, b.gmv_portfolio)
    assert len(a.portfolios) == len(b.portfolios)
    for pa, pb in zip(a.portfolios, b.portfolios):
        _assert_frontier_point_identical(pa, pb)
    assert len(a.efficient_portfolios) == len(b.efficient_portfolios)
    for pa, pb in zip(a.efficient_portfolios, b.efficient_portfolios):
        _assert_frontier_point_identical(pa, pb)
    assert len(a.inefficient_portfolios) == len(b.inefficient_portfolios)
    for pa, pb in zip(a.inefficient_portfolios, b.inefficient_portfolios):
        _assert_frontier_point_identical(pa, pb)


def test_dispersion_edge_cases_gate_honesty_and_missing_models() -> None:
    """Verify n=0, n=1, n>=2 (ddof=0) dispersion, gate honesty, BEST_VALIDATED_GATE, and unavailable/failed handling."""
    prices = _make_single_asset_prices(n_days=280, seed=5)
    ds = build_volatility_features(prices, horizon_days=21)
    idx = 150

    # n=0 available native forecasts -> all dispersion stats None; missing HMM UNAVAILABLE
    ad_gated = RiskSignalAdapter(
        RiskSignalConfig(model_aggregation_policy="BEST_VALIDATED_GATE", require_full_model_suite=False)
    )
    b0 = ad_gated.generate_signal_at_index(
        ds,
        idx,
        asset_symbol="INFY.NS",
        volatility_models=[VolatilityModelSpec("missing_m", "STAGE_2_XGBOOST", None, gate_passed=False)],
        regime_model=RegimeModelSpec(detector=None),
    )
    assert b0.volatility_forecasts["missing_m"].status == "UNAVAILABLE"
    assert b0.regime_signal.status == "UNAVAILABLE"
    assert b0.uncertainty_summary.n_available_native_forecasts == 0
    assert b0.uncertainty_summary.forecast_min is None
    assert b0.uncertainty_summary.forecast_median is None
    assert b0.uncertainty_summary.forecast_max is None
    assert b0.uncertainty_summary.forecast_spread is None
    assert b0.uncertainty_summary.forecast_std is None
    assert b0.uncertainty_summary.recommended_reference_model is None

    # n=1 available native forecast -> min=median=max=v, spread=0.0, std=0.0
    # Stage 1 reference baseline + Stage 2 failed gate + unverified Stage 3 -> recommended_reference_model MUST be None
    p_rv = _ConstantOrFailingPredictor(val=0.22, name="rv")
    p_fail_gate = _ConstantOrFailingPredictor(val=0.18, name="xgb_failed")
    p_runtime_err = _ConstantOrFailingPredictor(raise_err=True, name="broken")

    b1 = ad_gated.generate_signal_at_index(
        ds,
        idx,
        asset_symbol="INFY.NS",
        volatility_models=[VolatilityModelSpec("rv", "STAGE_1_BASELINE", p_rv)],
    )
    assert b1.uncertainty_summary.n_available_native_forecasts == 1
    assert b1.uncertainty_summary.forecast_min == pytest.approx(0.22)
    assert b1.uncertainty_summary.forecast_median == pytest.approx(0.22)
    assert b1.uncertainty_summary.forecast_max == pytest.approx(0.22)
    assert b1.uncertainty_summary.forecast_spread == pytest.approx(0.0)
    assert b1.uncertainty_summary.forecast_std == pytest.approx(0.0)
    assert b1.uncertainty_summary.gate_qualified_models == ()
    assert b1.uncertainty_summary.recommended_reference_model is None

    # n=2 native forecasts (one Stage 1 gate=None, one Stage 2 gate=False, one runtime FAILED) -> no gate qualified
    b2 = ad_gated.generate_signal_at_index(
        ds,
        idx,
        asset_symbol="INFY.NS",
        volatility_models=[
            VolatilityModelSpec("rv", "STAGE_1_BASELINE", p_rv),
            VolatilityModelSpec("xgb_failed", "STAGE_2_XGBOOST", p_fail_gate, gate_passed=False),
            VolatilityModelSpec("broken", "STAGE_3_LSTM", p_runtime_err, gate_passed=None),
        ],
    )
    assert b2.volatility_forecasts["broken"].status == "FAILED"
    assert b2.uncertainty_summary.n_available_native_forecasts == 2
    assert b2.uncertainty_summary.forecast_spread == pytest.approx(0.04)
    assert b2.uncertainty_summary.forecast_std == pytest.approx(0.02)  # population std ddof=0 of [0.18, 0.22]

    # Rejected manual gate_passed=True without verified Gate32Report/Gate33Report evidence
    assert b2.uncertainty_summary.recommended_reference_model is None
    p_pass = _ConstantOrFailingPredictor(val=0.20, name="xgb_passed")
    with pytest.raises(AIEngineException, match="Gate32Report"):
        VolatilityModelSpec("xgb_passed", "STAGE_2_XGBOOST", p_pass, gate_passed=True)
    with pytest.raises(AIEngineException, match="Gate33Report"):
        VolatilityModelSpec("lstm_passed", "STAGE_3_LSTM", p_pass, gate_passed=True)
    with pytest.raises(AIEngineException):
        VolatilityModelSpec("hmm_iv", "STAGE_4_HMM_DERIVED", p_pass, gate_passed=True, is_derived=True)
    with pytest.raises(AIEngineException):
        RegimeModelSpec(gate_passed=True)

    # Verified Gate32Report with gate_passed=True unlocks BEST_VALIDATED_GATE
    g32_pass = _make_gate32_report("xgb_passed", gate_passed=True, pooled_rmse=0.041)
    b3 = ad_gated.generate_signal_at_index(
        ds,
        idx,
        asset_symbol="INFY.NS",
        volatility_models=[
            VolatilityModelSpec("rv", "STAGE_1_BASELINE", p_rv),
            VolatilityModelSpec(
                "xgb_passed",
                "STAGE_2_XGBOOST",
                p_pass,
                gate_report=g32_pass,
            ),
        ],
    )
    assert b3.volatility_forecasts["xgb_passed"].gate_passed is True
    assert b3.volatility_forecasts["xgb_passed"].gate_verified is True
    assert b3.uncertainty_summary.gate_qualified_models == ("xgb_passed",)
    assert b3.uncertainty_summary.recommended_reference_model == "xgb_passed"

    # require_full_model_suite=True fails loudly on missing or failed models
    ad_strict = RiskSignalAdapter(RiskSignalConfig(require_full_model_suite=True))
    with pytest.raises(AIEngineException):
        ad_strict.generate_signal_at_index(
            ds,
            idx,
            asset_symbol="INFY.NS",
            volatility_models=[VolatilityModelSpec("missing_m", "STAGE_2_XGBOOST", None)],
        )
    with pytest.raises(AIEngineException):
        ad_strict.generate_signal_at_index(
            ds,
            idx,
            asset_symbol="INFY.NS",
            volatility_models=[VolatilityModelSpec("broken", "STAGE_2_XGBOOST", p_runtime_err)],
        )


def test_gate_provenance_integrity_and_neutral_tie_breaking() -> None:
    """Verify Gate32Report/Gate33Report checks and neutral RMSE/lexicographical tie-breaking."""
    prices = _make_single_asset_prices(n_days=280, seed=19)
    ds = build_volatility_features(prices, horizon_days=21)
    idx = 150

    p_xgb = _ConstantOrFailingPredictor(val=0.21, name="xgb_alpha")
    p_lstm = _ConstantOrFailingPredictor(val=0.22, name="lstm_beta")

    # Wrong report stage / mismatched model name / conflicting manual gate_passed rejected
    g32_wrong_name = _make_gate32_report("other_xgb", gate_passed=True, pooled_rmse=0.04)
    g33_wrong_stage = _make_gate33_report("xgb_alpha", gate_passed=True, pooled_rmse=0.04)
    g32_failed = _make_gate32_report("xgb_alpha", gate_passed=False, pooled_rmse=0.06)

    with pytest.raises(ArtifactIntegrityError):
        VolatilityModelSpec("xgb_alpha", "STAGE_2_XGBOOST", p_xgb, gate_report=g32_wrong_name)
    with pytest.raises(AIEngineException):
        VolatilityModelSpec("xgb_alpha", "STAGE_2_XGBOOST", p_xgb, gate_report=g33_wrong_stage)
    with pytest.raises(AIEngineException):
        VolatilityModelSpec(
            "xgb_alpha",
            "STAGE_2_XGBOOST",
            p_xgb,
            gate_passed=True,
            gate_report=g32_failed,
        )

    adapter = RiskSignalAdapter(RiskSignalConfig(model_aggregation_policy="BEST_VALIDATED_GATE"))

    # Case 1: Stage 2 has lower verified pooled_rmse -> Stage 2 wins (no later-stage bias)
    bundle_xgb_better = adapter.generate_signal_at_index(
        ds,
        idx,
        asset_symbol="INFY.NS",
        volatility_models=[
            VolatilityModelSpec(
                "xgb_alpha",
                "STAGE_2_XGBOOST",
                p_xgb,
                gate_report=_make_gate32_report("xgb_alpha", gate_passed=True, pooled_rmse=0.038),
            ),
            VolatilityModelSpec(
                "lstm_beta",
                "STAGE_3_LSTM",
                p_lstm,
                gate_report=_make_gate33_report("lstm_beta", gate_passed=True, pooled_rmse=0.041),
            ),
        ],
    )
    assert bundle_xgb_better.uncertainty_summary.recommended_reference_model == "xgb_alpha"

    # Case 2: Stage 3 has lower verified pooled_rmse -> Stage 3 wins neutrally
    bundle_lstm_better = adapter.generate_signal_at_index(
        ds,
        idx,
        asset_symbol="INFY.NS",
        volatility_models=[
            VolatilityModelSpec(
                "xgb_alpha",
                "STAGE_2_XGBOOST",
                p_xgb,
                gate_report=_make_gate32_report("xgb_alpha", gate_passed=True, pooled_rmse=0.044),
            ),
            VolatilityModelSpec(
                "lstm_beta",
                "STAGE_3_LSTM",
                p_lstm,
                gate_report=_make_gate33_report("lstm_beta", gate_passed=True, pooled_rmse=0.039),
            ),
        ],
    )
    assert bundle_lstm_better.uncertainty_summary.recommended_reference_model == "lstm_beta"

    # Case 3: Exact RMSE tie broken lexicographically by model_name regardless of stage or order
    bundle_tie = adapter.generate_signal_at_index(
        ds,
        idx,
        asset_symbol="INFY.NS",
        volatility_models=[
            VolatilityModelSpec(
                "b_xgb_model",
                "STAGE_2_XGBOOST",
                p_xgb,
                gate_report=_make_gate32_report("b_xgb_model", gate_passed=True, pooled_rmse=0.040),
            ),
            VolatilityModelSpec(
                "a_lstm_model",
                "STAGE_3_LSTM",
                p_lstm,
                gate_report=_make_gate33_report("a_lstm_model", gate_passed=True, pooled_rmse=0.040),
            ),
        ],
    )
    assert bundle_tie.uncertainty_summary.recommended_reference_model == "a_lstm_model"

    bundle_tie_rev_names = adapter.generate_signal_at_index(
        ds,
        idx,
        asset_symbol="INFY.NS",
        volatility_models=[
            VolatilityModelSpec(
                "b_lstm_model",
                "STAGE_3_LSTM",
                p_lstm,
                gate_report=_make_gate33_report("b_lstm_model", gate_passed=True, pooled_rmse=0.040),
            ),
            VolatilityModelSpec(
                "a_xgb_model",
                "STAGE_2_XGBOOST",
                p_xgb,
                gate_report=_make_gate32_report("a_xgb_model", gate_passed=True, pooled_rmse=0.040),
            ),
        ],
    )
    assert bundle_tie_rev_names.uncertainty_summary.recommended_reference_model == "a_xgb_model"


def test_contradictory_gate_reports_rejected_adversarially() -> None:
    """Reject manually constructed contradictory Gate32Report/Gate33Report objects and failed-report selection."""
    prices = _make_single_asset_prices(n_days=280, seed=29)
    ds = build_volatility_features(prices, horizon_days=21)
    idx = 150
    p_xgb = _ConstantOrFailingPredictor(val=0.20, name="xgb_adv")
    p_lstm = _ConstantOrFailingPredictor(val=0.21, name="lstm_adv")

    g32_valid = _make_gate32_report("xgb_adv", gate_passed=True, pooled_rmse=0.040)
    g33_valid = _make_gate33_report("lstm_adv", gate_passed=True, pooled_rmse=0.039)
    assert g32_valid.gate_passed and g33_valid.gate_passed

    # Contradictory Gate32Report variants (same model_name & type, invalid internals)
    g32_fail_primary = replace(
        g32_valid,
        xgb_pooled_rmse=0.055,
        rmse_improvement_pct=100.0 * (0.050 - 0.055) / 0.050,
        primary_rmse_improved=False,
        gate_passed=True,
    )
    g32_lie_primary_bool = replace(
        g32_valid,
        xgb_pooled_rmse=0.055,
        rmse_improvement_pct=100.0 * (0.050 - 0.055) / 0.050,
        primary_rmse_improved=True,
        gate_passed=True,
    )
    g32_fail_mae = replace(
        g32_valid,
        xgb_pooled_mae=0.040,
        mae_deterioration_pct=100.0 * (0.040 - 0.035) / 0.035,
        mae_guardrail_passed=False,
        gate_passed=True,
    )
    g32_forge_mae_guardrail = replace(
        g32_valid,
        xgb_pooled_mae=0.040,
        mae_deterioration_pct=100.0 * (0.040 - 0.035) / 0.035,
        mae_guardrail_passed=True,
        gate_passed=True,
    )
    g32_fail_qlike = replace(
        g32_valid,
        xgb_pooled_qlike=0.20,
        qlike_deterioration=0.08,
        qlike_guardrail_passed=False,
        gate_passed=True,
    )
    g32_forge_qlike_guardrail = replace(
        g32_valid,
        xgb_pooled_qlike=0.20,
        qlike_deterioration=0.08,
        qlike_guardrail_passed=True,
        gate_passed=True,
    )
    g32_nan_qlike_pass = replace(
        g32_valid,
        xgb_pooled_qlike=float("nan"),
        qlike_deterioration=float("nan"),
        qlike_guardrail_passed=True,
        gate_passed=True,
    )
    g32_false_despite_all_true = replace(g32_valid, gate_passed=False)
    g32_neg_rmse = replace(
        g32_valid,
        xgb_pooled_rmse=-0.01,
        rmse_improvement_pct=100.0 * (0.050 - (-0.01)) / 0.050,
    )
    g32_inf_rmse = replace(g32_valid, xgb_pooled_rmse=float("inf"))
    g32_nan_rmse = replace(g32_valid, xgb_pooled_rmse=float("nan"))
    g32_bad_rmse_pct = replace(g32_valid, rmse_improvement_pct=99.0)
    g32_bad_baseline = replace(g32_valid, baseline_names=("rolling_vol_21d", "xgboost_fixed"))

    for bad_g32 in (
        g32_fail_primary,
        g32_lie_primary_bool,
        g32_fail_mae,
        g32_forge_mae_guardrail,
        g32_fail_qlike,
        g32_forge_qlike_guardrail,
        g32_nan_qlike_pass,
        g32_false_despite_all_true,
        g32_neg_rmse,
        g32_inf_rmse,
        g32_nan_rmse,
        g32_bad_rmse_pct,
        g32_bad_baseline,
    ):
        with pytest.raises(ArtifactIntegrityError):
            VolatilityModelSpec("xgb_adv", "STAGE_2_XGBOOST", p_xgb, gate_report=bad_g32)

    # Contradictory Gate33Report variants (same model_name & type, invalid internals)
    g33_fail_primary = replace(
        g33_valid,
        lstm_pooled_rmse=0.049,
        rmse_improvement_pct=100.0 * (0.045 - 0.049) / 0.045,
        primary_rmse_improved=False,
        gate_passed=True,
    )
    g33_lie_primary_bool = replace(
        g33_valid,
        lstm_pooled_rmse=0.049,
        rmse_improvement_pct=100.0 * (0.045 - 0.049) / 0.045,
        primary_rmse_improved=True,
        gate_passed=True,
    )
    g33_forge_mae_guardrail = replace(
        g33_valid,
        lstm_pooled_mae=0.036,
        mae_deterioration_pct=100.0 * (0.036 - 0.032) / 0.032,
        mae_guardrail_passed=True,
        gate_passed=True,
    )
    g33_forge_qlike_guardrail = replace(
        g33_valid,
        lstm_pooled_qlike=0.20,
        qlike_deterioration=0.09,
        qlike_guardrail_passed=True,
        gate_passed=True,
    )
    g33_nan_qlike_pass = replace(
        g33_valid,
        best_comparator_pooled_qlike=float("nan"),
        qlike_deterioration=float("nan"),
        qlike_guardrail_passed=True,
        gate_passed=True,
    )
    g33_false_despite_all_true = replace(g33_valid, gate_passed=False)
    g33_neg_rmse = replace(
        g33_valid,
        lstm_pooled_rmse=-0.005,
        rmse_improvement_pct=100.0 * (0.045 - (-0.005)) / 0.045,
    )
    g33_bad_mae_pct = replace(g33_valid, mae_deterioration_pct=-50.0)
    g33_self_comp = replace(
        g33_valid,
        comparator_names=("rolling_vol_21d", "xgboost_default", "lstm_adv"),
    )

    for bad_g33 in (
        g33_fail_primary,
        g33_lie_primary_bool,
        g33_forge_mae_guardrail,
        g33_forge_qlike_guardrail,
        g33_nan_qlike_pass,
        g33_false_despite_all_true,
        g33_neg_rmse,
        g33_bad_mae_pct,
        g33_self_comp,
    ):
        with pytest.raises(ArtifactIntegrityError):
            VolatilityModelSpec("lstm_adv", "STAGE_3_LSTM", p_lstm, gate_report=bad_g33)

    # VolatilityForecastSignal also rejects negative/non-finite gate_pooled_rmse
    with pytest.raises(ArtifactIntegrityError):
        VolatilityForecastSignal(
            model_name="xgb_adv",
            stage="STAGE_2_XGBOOST",
            status="AVAILABLE",
            status_reason=None,
            horizon_days=21,
            raw_volatility=0.2,
            floored_volatility=0.2,
            was_floored=False,
            min_volatility_floor=1e-3,
            gate_passed=True,
            is_reference_baseline=False,
            is_derived=False,
            gate_verified=True,
            gate_pooled_rmse=-0.01,
        )

    # Genuine failed reports (including NaN-QLIKE failure or guardrail failure despite lower RMSE)
    # must NEVER qualify for BEST_VALIDATED_GATE even when their RMSE beats comparators
    g32_nan_qlike_fail = replace(
        g32_valid,
        xgb_pooled_rmse=0.025,
        rmse_improvement_pct=100.0 * (0.050 - 0.025) / 0.050,
        primary_rmse_improved=True,
        xgb_pooled_qlike=float("nan"),
        qlike_deterioration=float("nan"),
        qlike_guardrail_passed=False,
        gate_passed=False,
    )
    g33_mae_guardrail_fail = replace(
        g33_valid,
        lstm_pooled_rmse=0.020,
        rmse_improvement_pct=100.0 * (0.045 - 0.020) / 0.045,
        primary_rmse_improved=True,
        lstm_pooled_mae=0.040,
        mae_deterioration_pct=100.0 * (0.040 - 0.032) / 0.032,
        mae_guardrail_passed=False,
        gate_passed=False,
    )
    adapter = RiskSignalAdapter(RiskSignalConfig(model_aggregation_policy="BEST_VALIDATED_GATE"))
    bundle_failed_only = adapter.generate_signal_at_index(
        ds,
        idx,
        asset_symbol="INFY.NS",
        volatility_models=[
            VolatilityModelSpec("xgb_adv", "STAGE_2_XGBOOST", p_xgb, gate_report=g32_nan_qlike_fail),
            VolatilityModelSpec("lstm_adv", "STAGE_3_LSTM", p_lstm, gate_report=g33_mae_guardrail_fail),
        ],
    )
    assert bundle_failed_only.volatility_forecasts["xgb_adv"].gate_passed is False
    assert bundle_failed_only.volatility_forecasts["lstm_adv"].gate_passed is False
    assert bundle_failed_only.uncertainty_summary.gate_qualified_models == ()
    assert bundle_failed_only.uncertainty_summary.recommended_reference_model is None


def test_phase2_optimizer_outputs_invariant_with_advisory_risk_signals() -> None:
    """Phase 2 GMV, Tangency, and Efficient Frontier must match field-by-field across no/complete/partial/failed AI."""
    price_df = _make_multi_asset_prices(n_days=300, seed=99)
    simple_rets = calculate_simple_returns(price_df)
    assert isinstance(simple_rets, pd.DataFrame)
    exp_rets = calculate_expected_returns(simple_rets, trading_days_per_year=252)
    assert isinstance(exp_rets, pd.Series)
    cov_mat = calculate_sample_covariance(simple_rets, trading_days_per_year=252)

    # 1. Baseline deterministic Phase 2 computations (no AI signals)
    gmv_baseline = optimize_global_minimum_variance(cov_mat)
    tan_baseline = optimize_maximum_sharpe_ratio(exp_rets, cov_mat, risk_free_rate=0.065)
    ef_baseline = compute_efficient_frontier(exp_rets, cov_mat, n_points=10)

    adapter = RiskSignalAdapter(RiskSignalConfig(horizon_days=21, require_full_model_suite=False))

    # 2. Complete advisory AI signals (all native + regime AVAILABLE)
    complete_signals: Dict[str, RiskSignalBundle] = {}
    partial_signals: Dict[str, RiskSignalBundle] = {}
    failed_signals: Dict[str, RiskSignalBundle] = {}
    failing_pred = _ConstantOrFailingPredictor(raise_err=True, name="failing_slot")

    for sym in price_df.columns:
        ds_sym = build_volatility_features(price_df[sym], horizon_days=21)
        rv_sym = RollingVolBaseline(21).fit(ds_sym.X.iloc[:150], ds_sym.y.iloc[:150])
        hmm_sym = GaussianHMMRegimeDetector(HMMConfig(n_states=2, random_seed=42)).fit(
            ds_sym.X.iloc[:150]
        )
        sig_idx = len(ds_sym.X) - 1
        complete_signals[sym] = adapter.generate_signal_at_index(
            ds_sym,
            sig_idx,
            asset_symbol=sym,
            volatility_models=[VolatilityModelSpec("rolling_vol_21d", "STAGE_1_BASELINE", rv_sym)],
            regime_model=RegimeModelSpec(detector=hmm_sym),
        )
        partial_signals[sym] = adapter.generate_signal_at_index(
            ds_sym,
            sig_idx,
            asset_symbol=sym,
            volatility_models=[
                VolatilityModelSpec("rolling_vol_21d", "STAGE_1_BASELINE", rv_sym),
                VolatilityModelSpec("missing_xgb", "STAGE_2_XGBOOST", None),
            ],
            regime_model=RegimeModelSpec(detector=None),
        )
        failed_signals[sym] = adapter.generate_signal_at_index(
            ds_sym,
            sig_idx,
            asset_symbol=sym,
            volatility_models=[
                VolatilityModelSpec("failing_xgb", "STAGE_2_XGBOOST", failing_pred),
            ],
            regime_model=RegimeModelSpec(detector=None),
        )

    assert partial_signals["RELIANCE.NS"].volatility_forecasts["missing_xgb"].status == "UNAVAILABLE"
    assert failed_signals["RELIANCE.NS"].volatility_forecasts["failing_xgb"].status == "FAILED"

    for label, bundle_map in (
        ("complete", complete_signals),
        ("partial", partial_signals),
        ("failed", failed_signals),
    ):
        gmv_now = optimize_global_minimum_variance(cov_mat)
        tan_now = optimize_maximum_sharpe_ratio(exp_rets, cov_mat, risk_free_rate=0.065)
        ef_now = compute_efficient_frontier(exp_rets, cov_mat, n_points=10)

        paired_gmv = attach_advisory_risk_signals(gmv_now, bundle_map)
        paired_tan = attach_advisory_risk_signals(tan_now, bundle_map)
        paired_ef = attach_advisory_risk_signals(ef_now, bundle_map)

        assert isinstance(paired_gmv, PortfolioWithRiskSignals), label
        assert paired_gmv.is_advisory_only
        with pytest.raises(TypeError):
            paired_gmv.asset_signals["NEW"] = bundle_map["RELIANCE.NS"]  # type: ignore[index]

        _assert_optimization_results_identical(gmv_baseline, paired_gmv.portfolio_result)
        _assert_tangency_results_identical(tan_baseline, paired_tan.portfolio_result)
        _assert_frontier_results_identical(ef_baseline, paired_ef.portfolio_result)
        json.dumps(paired_tan.to_dict(), allow_nan=False)

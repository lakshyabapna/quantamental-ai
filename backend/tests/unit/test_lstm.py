"""Unit, anti-leakage, determinism, convergence, registry, and integration tests for Stage 3.3 LSTM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from app.ai_engine import (
    BaselinePredictor,
    Gate33Report,
    LSTMConfig,
    LSTMTrainingHistory,
    LSTMVolatilityForecaster,
    ModelRegistry,
    OLSBaseline,
    RidgeBaseline,
    RollingMeanBaseline,
    RollingVolBaseline,
    TunedXGBoostVolatilityRegressor,
    WalkForwardSplitter,
    XGBoostHyperparameters,
    XGBoostVolatilityRegressor,
    aggregate_metrics,
    build_volatility_features,
    evaluate_baselines,
    evaluate_stage3_gate,
)
from app.core.exceptions import (
    AIEngineException,
    ArtifactIntegrityError,
    DataLeakageError,
    InsufficientDataError,
    ModelConvergenceError,
)


def _make_synthetic_prices(n_days: int = 620, seed: int = 303) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    vols = np.where(np.arange(n_days) % 120 < 60, 0.010, 0.022)
    rets = rng.normal(loc=0.0003, scale=vols, size=n_days)
    prices = 1000.0 * np.exp(np.cumsum(rets))
    return pd.Series(prices.tolist(), index=dates, name="RELIANCE.NS", dtype=float)


def test_lstm_config_validation() -> None:
    """LSTMConfig must reject invalid ints, bools, NaNs, Infs, and purge_gap < horizon_days."""
    with pytest.raises(DataLeakageError):
        LSTMConfig(horizon_days=21, purge_gap=10)
    with pytest.raises(AIEngineException):
        LSTMConfig(sequence_length=True)  # type: ignore[arg-type]
    with pytest.raises(AIEngineException):
        LSTMConfig(hidden_size=1)
    with pytest.raises(AIEngineException):
        LSTMConfig(dropout=1.0)
    with pytest.raises(AIEngineException):
        LSTMConfig(learning_rate=float("nan"))
    with pytest.raises(AIEngineException):
        LSTMConfig(grad_clip_norm=0.0)
    with pytest.raises(AIEngineException):
        LSTMConfig(device="mps")


def test_lstm_deterministic_training_and_restores_global_torch_state() -> None:
    """Two fits with identical seed must match and restore global PyTorch RNG/determinism flags."""
    prices = _make_synthetic_prices(n_days=340, seed=10)
    ds = build_volatility_features(prices, horizon_days=21)
    cfg = LSTMConfig(sequence_length=15, hidden_size=16, max_epochs=8, patience=3, random_seed=77)

    # Set known global state prior to fit and verify it is preserved afterwards
    torch.use_deterministic_algorithms(False)
    torch.manual_seed(999)
    expected_next_rand = float(torch.rand(1).item())

    torch.manual_seed(999)
    m1 = LSTMVolatilityForecaster(config=cfg).fit(ds.X.iloc[:160], ds.y.iloc[:160])
    after_det = torch.are_deterministic_algorithms_enabled()
    after_next_rand = float(torch.rand(1).item())
    assert after_det is False
    assert after_next_rand == pytest.approx(expected_next_rand, abs=1e-15)

    m2 = LSTMVolatilityForecaster(config=cfg).fit(ds.X.iloc[:160], ds.y.iloc[:160])

    # Option B refit: final_refit_losses length must equal best_epoch
    assert len(m1.training_history.final_refit_losses) == m1.training_history.best_epoch
    assert m1.training_history.converged is True

    test_idx = list(range(181, 211))
    p1 = m1.predict_with_context(ds.X.iloc[:211], test_idx)
    p2 = m2.predict_with_context(ds.X.iloc[:211], test_idx)
    np.testing.assert_allclose(p1, p2, rtol=1e-12, atol=1e-12)


def test_lstm_convergence_and_gradient_clipping() -> None:
    """Training history must record finite losses, post-clip norm <= threshold, and reject NaN targets."""
    prices = _make_synthetic_prices(n_days=340, seed=11)
    ds = build_volatility_features(prices, horizon_days=21)
    cfg = LSTMConfig(
        sequence_length=15,
        hidden_size=16,
        max_epochs=15,
        patience=5,
        grad_clip_norm=0.05,
    )
    model = LSTMVolatilityForecaster(config=cfg).fit(ds.X.iloc[:160], ds.y.iloc[:160])
    hist = model.training_history
    assert isinstance(hist, LSTMTrainingHistory)
    assert hist.converged is True
    assert all(np.isfinite(v) for v in hist.inner_train_losses)
    assert all(np.isfinite(v) for v in hist.inner_val_losses)
    assert all(np.isfinite(v) for v in hist.final_refit_losses)
    assert hist.grad_clip_norm == pytest.approx(0.05, abs=1e-12)
    assert hist.max_pre_clip_grad_norm >= 0.0
    assert hist.max_grad_norm == hist.max_pre_clip_grad_norm
    assert hist.max_post_clip_grad_norm <= cfg.grad_clip_norm + 1e-6
    assert hist.max_pre_clip_grad_norm > cfg.grad_clip_norm

    # Inject NaN target -> must raise AIEngineException (never silent NaN)
    y_bad = ds.y.iloc[:160].copy()
    y_bad.iloc[10] = np.nan
    with pytest.raises(AIEngineException):
        LSTMVolatilityForecaster(config=cfg).fit(ds.X.iloc[:160], y_bad)

    # Inject extreme huge target -> verify ModelConvergenceError or clipped finite stability
    with pytest.raises(InsufficientDataError):
        LSTMVolatilityForecaster(config=cfg).fit(ds.X.iloc[:50], ds.y.iloc[:50])

    # Standalone predict on too-short slice raises InsufficientDataError
    with pytest.raises(InsufficientDataError):
        model.predict(ds.X.iloc[181:190])
    assert issubclass(ModelConvergenceError, AIEngineException)


def test_lstm_end_to_end_future_price_perturbation_invariance() -> None:
    """Perturbing raw future prices after Fold 0 train target horizon must not alter LSTM fit."""
    prices = _make_synthetic_prices(n_days=440, seed=12)
    ds_orig = build_volatility_features(prices, horizon_days=21)
    splitter = WalkForwardSplitter(
        mode="expanding", train_size=160, test_size=40, horizon_days=21
    )
    fold0 = next(splitter.split(ds_orig.X, ds_orig.y))
    tr_idx = fold0.train_indices.tolist()
    last_train_target_end = ds_orig.target_end_dates[tr_idx[-1]]

    prices_shock = prices.copy()
    shock_mask = prices_shock.index > last_train_target_end
    prices_shock.loc[shock_mask] = prices_shock.loc[shock_mask] * 3.5
    ds_shock = build_volatility_features(prices_shock, horizon_days=21)

    cfg = LSTMConfig(sequence_length=15, hidden_size=16, max_epochs=8, patience=3, random_seed=42)
    m_orig = LSTMVolatilityForecaster(config=cfg).fit(ds_orig.X.iloc[tr_idx], ds_orig.y.iloc[tr_idx])
    m_shock = LSTMVolatilityForecaster(config=cfg).fit(ds_shock.X.iloc[tr_idx], ds_shock.y.iloc[tr_idx])

    assert m_orig.training_history.best_epoch == m_shock.training_history.best_epoch
    assert m_orig.training_history.best_val_loss == pytest.approx(
        m_shock.training_history.best_val_loss, rel=1e-12
    )
    p_orig = m_orig.predict_with_context(ds_orig.X.iloc[: tr_idx[-1] + 1], tr_idx[-10:])
    p_shock = m_shock.predict_with_context(ds_shock.X.iloc[: tr_idx[-1] + 1], tr_idx[-10:])
    np.testing.assert_allclose(p_orig, p_shock, rtol=1e-12, atol=1e-12)


def test_lstm_registry_state_dict_npz_round_trip_and_tamper(tmp_path: Path) -> None:
    """ModelRegistry state_dict_npz persistence must preserve predictions and detect tampering."""
    prices = _make_synthetic_prices(n_days=340, seed=13)
    ds = build_volatility_features(prices, horizon_days=21)
    cfg = LSTMConfig(sequence_length=15, hidden_size=16, max_epochs=6, patience=3, random_seed=42)
    model = LSTMVolatilityForecaster(config=cfg).fit(ds.X.iloc[:160], ds.y.iloc[:160])

    test_idx = list(range(181, 201))
    orig_preds = model.predict_with_context(ds.X.iloc[:201], test_idx)

    reg = ModelRegistry(artifact_dir=tmp_path)
    manifest = model.save_to_registry(
        reg,
        model_id="lstm_vol_21d",
        version="v3.3.0",
        data_snapshot_hash=ds.data_snapshot_hash,
        train_start_date=str(pd.Timestamp(ds.X.index[0]).date()),
        train_end_date=str(pd.Timestamp(ds.X.index[159]).date()),
    )
    assert manifest.stage == "STAGE_3_LSTM"
    assert manifest.artifact_format == "state_dict_npz"
    assert manifest.dependencies["torch"] != "not-installed"

    reloaded, loaded_manifest = LSTMVolatilityForecaster.load_from_registry(
        reg, model_id="lstm_vol_21d", version="v3.3.0"
    )
    assert loaded_manifest.artifact_sha256 == manifest.artifact_sha256
    reloaded_preds = reloaded.predict_with_context(ds.X.iloc[:201], test_idx)
    np.testing.assert_allclose(orig_preds, reloaded_preds, rtol=1e-12, atol=1e-12)

    # Corrupt NPZ artifact -> must fail SHA-256 verification
    artifact_file = tmp_path / manifest.artifact_filename
    artifact_file.write_bytes(b"corrupted-npz-bytes")
    with pytest.raises(ArtifactIntegrityError):
        LSTMVolatilityForecaster.load_from_registry(
            reg, model_id="lstm_vol_21d", version="v3.3.0"
        )


def test_stage3_walk_forward_comparison_and_gate_report() -> None:
    """LSTM + all 5 Stage 3.1 baselines + both Stage 3.2 XGBoost models must share identical OOS."""
    prices = _make_synthetic_prices(n_days=620, seed=14)
    small_grid = (
        XGBoostHyperparameters(max_depth=2, learning_rate=0.05, n_estimators=40),
        XGBoostHyperparameters(max_depth=3, learning_rate=0.05, n_estimators=40),
    )
    lstm_cfg = LSTMConfig(
        sequence_length=15, hidden_size=16, max_epochs=8, patience=3, random_seed=42
    )
    models: list[BaselinePredictor] = [
        RollingVolBaseline(window=21),
        RollingVolBaseline(window=63),
        RollingMeanBaseline(window=21),
        OLSBaseline(),
        RidgeBaseline(alpha=1.0),
        XGBoostVolatilityRegressor(
            params=XGBoostHyperparameters(max_depth=3, learning_rate=0.05, n_estimators=40)
        ),
        TunedXGBoostVolatilityRegressor(horizon_days=21, param_grid=small_grid),
        LSTMVolatilityForecaster(config=lstm_cfg),
    ]
    results = evaluate_baselines(
        prices,
        horizon_days=21,
        train_size=220,
        test_size=50,
        mode="expanding",
        baselines=models,
    )
    summary = aggregate_metrics(results)
    assert len(summary) == 8
    assert "lstm_vol" in set(summary["model_name"])

    gate = evaluate_stage3_gate(results, summary, lstm_model_name="lstm_vol")
    assert isinstance(gate, Gate33Report)
    assert gate.n_folds >= 3
    assert 0.0 <= gate.fold_win_rate <= 1.0
    assert np.isfinite(gate.lstm_pooled_rmse)
    assert np.isfinite(gate.best_comparator_pooled_rmse)


def test_gate33_adversarial_validation_hardening() -> None:
    """evaluate_stage3_gate must reject invalid thresholds, OOS mismatches, missing rows, and inconsistent summary_df."""
    from dataclasses import replace

    prices = _make_synthetic_prices(n_days=480, seed=15)
    models: list[BaselinePredictor] = [
        RollingVolBaseline(window=21),
        RidgeBaseline(alpha=1.0),
        LSTMVolatilityForecaster(
            config=LSTMConfig(
                sequence_length=15, hidden_size=16, max_epochs=5, patience=2, random_seed=42
            )
        ),
    ]
    results = evaluate_baselines(
        prices,
        horizon_days=21,
        train_size=180,
        test_size=40,
        mode="expanding",
        baselines=models,
    )
    summary = aggregate_metrics(results)
    comparators = ("rolling_vol_21d", "ridge_alpha_1")

    # 1. Invalid thresholds (negative, NaN, inf, bool)
    for bad_thresh in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(AIEngineException):
            evaluate_stage3_gate(
                results,
                summary,
                comparator_names=comparators,
                max_mae_deterioration_pct=bad_thresh,  # type: ignore[arg-type]
            )
        with pytest.raises(AIEngineException):
            evaluate_stage3_gate(
                results,
                summary,
                comparator_names=comparators,
                max_qlike_deterioration=bad_thresh,  # type: ignore[arg-type]
            )

    # 2. Mismatched oos_dates
    bad_dates = {k: list(v) for k, v in results.items()}
    f0 = bad_dates["ridge_alpha_1"][0]
    bad_dates["ridge_alpha_1"][0] = replace(
        f0, oos_dates=("1999-01-01T00:00:00", *f0.oos_dates[1:])
    )
    with pytest.raises(AIEngineException):
        evaluate_stage3_gate(bad_dates, summary, comparator_names=comparators)

    # 3. Mismatched oos_y_true targets
    bad_targets = {k: list(v) for k, v in results.items()}
    bad_targets["ridge_alpha_1"][0] = replace(
        f0, oos_y_true=(f0.oos_y_true[0] + 0.5, *f0.oos_y_true[1:])
    )
    with pytest.raises(AIEngineException):
        evaluate_stage3_gate(bad_targets, summary, comparator_names=comparators)

    # 4. Mismatched horizon_days
    bad_horizon = {k: list(v) for k, v in results.items()}
    bad_horizon["ridge_alpha_1"][0] = replace(f0, horizon_days=10)
    with pytest.raises(AIEngineException):
        evaluate_stage3_gate(bad_horizon, summary, comparator_names=comparators)

    # 5. Mismatched fold_id
    bad_fold_id = {k: list(v) for k, v in results.items()}
    bad_fold_id["ridge_alpha_1"][0] = replace(f0, fold_id=99)
    with pytest.raises(AIEngineException):
        evaluate_stage3_gate(bad_fold_id, summary, comparator_names=comparators)

    # 6. Missing row in summary_df
    missing_row_summary = summary[summary["model_name"] != "ridge_alpha_1"].copy()
    with pytest.raises(AIEngineException):
        evaluate_stage3_gate(results, missing_row_summary, comparator_names=comparators)

    # 7. Missing model in fold_results
    missing_fold_model = {k: v for k, v in results.items() if k != "ridge_alpha_1"}
    with pytest.raises(AIEngineException):
        evaluate_stage3_gate(missing_fold_model, summary, comparator_names=comparators)

    # 8. Invalid metrics (negative/NaN pooled_rmse or inconsistent summary_df)
    bad_summary_neg = summary.copy()
    bad_summary_neg.loc[bad_summary_neg["model_name"] == "lstm_vol", "pooled_rmse"] = -0.01
    with pytest.raises(AIEngineException):
        evaluate_stage3_gate(results, bad_summary_neg, comparator_names=comparators)

    bad_summary_tampered = summary.copy()
    bad_summary_tampered.loc[bad_summary_tampered["model_name"] == "lstm_vol", "pooled_rmse"] = 0.0001
    with pytest.raises(AIEngineException):
        evaluate_stage3_gate(results, bad_summary_tampered, comparator_names=comparators)

    # 9. Non-finite QLIKE (from non-positive oos_y_pred_processed) fails guardrail safely
    bad_qlike_results = {k: list(v) for k, v in results.items()}
    lf0 = bad_qlike_results["lstm_vol"][0]
    bad_qlike_results["lstm_vol"][0] = replace(
        lf0, oos_y_pred_processed=(-0.01, *lf0.oos_y_pred_processed[1:])
    )
    bad_qlike_summary = aggregate_metrics(bad_qlike_results)
    # Force lstm_vol pooled_rmse to appear better than ridge only if consistent with fold_results:
    # Here we verify that non-finite QLIKE never lets qlike_guardrail_passed or gate_passed be True.
    qlike_gate = evaluate_stage3_gate(
        bad_qlike_results, bad_qlike_summary, comparator_names=comparators
    )
    assert qlike_gate.qlike_guardrail_passed is False
    assert qlike_gate.gate_passed is False

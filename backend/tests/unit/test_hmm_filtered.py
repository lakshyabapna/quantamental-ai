"""Unit, numerical, convergence, registry, walk-forward, and anti-leakage tests for Stage 4 Gaussian HMM."""

from __future__ import annotations

import json
from pathlib import Path

from hmmlearn.hmm import GaussianHMM
import numpy as np
import pandas as pd
import pytest

from app.ai_engine import (
    BaselinePredictor,
    ConvergenceStatus,
    FilteredRegimeResult,
    GaussianHMMRegimeDetector,
    HMMConfig,
    HMMImpliedVolatilityForecaster,
    HMMTrainingSummary,
    LSTMConfig,
    LSTMVolatilityForecaster,
    ModelRegistry,
    OLSBaseline,
    RegimeEvaluationReport,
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
    evaluate_regime_walk_forward,
)
from app.ai_engine.regime_detection import (
    _compute_stationary_distribution,
    _forward_filter_log_space,
)
from app.core.exceptions import (
    AIEngineException,
    ArtifactIntegrityError,
    DataLeakageError,
    InsufficientDataError,
    ModelConvergenceError,
)


def _make_regime_switching_prices(n_days: int = 620, seed: int = 404) -> pd.Series:
    """Generate a synthetic two-regime (low-vol / high-vol) daily price series."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    vols = np.where((np.arange(n_days) % 140) < 80, 0.008, 0.028)
    rets = rng.normal(loc=0.0002, scale=vols, size=n_days)
    prices = 1000.0 * np.exp(np.cumsum(rets))
    return pd.Series(prices.tolist(), index=dates, name="NIFTY50", dtype=float)


def test_hmm_config_validation() -> None:
    """HMMConfig must reject invalid n_states, covariance_type, features, and numeric bounds."""
    with pytest.raises(AIEngineException):
        HMMConfig(n_states=1)
    with pytest.raises(AIEngineException):
        HMMConfig(n_states=4)
    with pytest.raises(AIEngineException):
        HMMConfig(n_states=True)  # type: ignore[arg-type]
    with pytest.raises(AIEngineException):
        HMMConfig(covariance_type="invalid")  # type: ignore[arg-type]
    with pytest.raises(AIEngineException):
        HMMConfig(observation_features=())
    with pytest.raises(AIEngineException):
        HMMConfig(min_covar=0.0)
    with pytest.raises(AIEngineException):
        HMMConfig(min_state_occupancy=0.5)


def test_hmm_deterministic_fit_and_post_hoc_state_sorting() -> None:
    """Identical seed must be deterministic and sort states from Low to High Volatility."""
    prices = _make_regime_switching_prices(n_days=420, seed=101)
    ds = build_volatility_features(prices, horizon_days=21)
    cfg = HMMConfig(n_states=2, covariance_type="diag", random_seed=42)

    m1 = GaussianHMMRegimeDetector(config=cfg).fit(ds.X.iloc[:240], y_train=ds.y.iloc[:240])
    m2 = GaussianHMMRegimeDetector(config=cfg).fit(ds.X.iloc[:240], y_train=ds.y.iloc[:240])

    s1 = m1.training_summary
    s2 = m2.training_summary
    assert isinstance(s1, HMMTrainingSummary)
    assert s1.converged is True
    assert s1.regime_labels == ("Low Volatility", "High Volatility")
    assert all("Bull" not in lbl and "Bear" not in lbl for lbl in s1.regime_labels)
    assert s1.unscaled_volatility_levels[0] < s1.unscaled_volatility_levels[1]
    np.testing.assert_allclose(s1.transmat, s2.transmat, atol=1e-12)
    np.testing.assert_allclose(s1.startprob, s2.startprob, atol=1e-12)
    assert np.allclose(np.sum(s1.startprob), 1.0, atol=1e-12)
    assert np.allclose(np.sum(s1.transmat, axis=1), 1.0, atol=1e-12)

    r1 = m1.filter_probabilities(ds.X.iloc[240:300])
    r2 = m2.filter_probabilities(ds.X.iloc[240:300])
    np.testing.assert_allclose(r1.probabilities, r2.probabilities, atol=1e-12)


def test_forward_filter_matches_hand_calculated_two_state() -> None:
    """Log-space forward filter must match exact hand-calculated 2-state recursion."""
    X = np.array([[0.0], [2.0]], dtype=np.float64)
    pi = np.array([0.7, 0.3], dtype=np.float64)
    A = np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float64)
    means = np.array([[0.0], [2.0]], dtype=np.float64)
    covars = np.array([[1.0], [1.0]], dtype=np.float64)

    probs, ll = _forward_filter_log_space(X, pi, A, means, covars, "diag")

    # Hand-calculated t=0: b0(0) = N(0|0,1), b1(0) = N(0|2,1)
    c_norm = 1.0 / np.sqrt(2.0 * np.pi)
    b0 = np.array([c_norm * np.exp(0.0), c_norm * np.exp(-2.0)])
    a0_unnorm = pi * b0
    c0 = float(np.sum(a0_unnorm))
    a0 = a0_unnorm / c0

    # t=1: b0(2) = N(2|0,1), b1(2) = N(2|2,1)
    b1 = np.array([c_norm * np.exp(-2.0), c_norm * np.exp(0.0)])
    a1_unnorm = (a0 @ A) * b1
    c1 = float(np.sum(a1_unnorm))
    a1 = a1_unnorm / c1

    expected = np.vstack([a0, a1])
    np.testing.assert_allclose(probs, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.sum(probs, axis=1), 1.0, atol=1e-14)
    assert ll == pytest.approx(np.log(c0) + np.log(c1), rel=1e-12)


def test_hmm_three_state_configuration() -> None:
    """3-state HMM must label Low, Moderate / Transitional, High Volatility with valid transitions."""
    prices = _make_regime_switching_prices(n_days=500, seed=102)
    ds = build_volatility_features(prices, horizon_days=21)
    cfg = HMMConfig(n_states=3, covariance_type="diag", min_state_occupancy=0.005, random_seed=42)
    model = GaussianHMMRegimeDetector(config=cfg).fit(ds.X.iloc[:300])
    s = model.training_summary
    assert s.regime_labels == ("Low Volatility", "Moderate / Transitional", "High Volatility")
    assert s.unscaled_volatility_levels[0] <= s.unscaled_volatility_levels[1] <= s.unscaled_volatility_levels[2]
    assert np.allclose(np.sum(s.transmat, axis=1), 1.0, atol=1e-12)
    assert all(d > 0.0 for d in s.expected_durations)


def test_hmm_missing_insufficient_and_degenerate_rejected() -> None:
    """Reject NaN/Inf, unsorted indices, insufficient data, and degenerate collapsed models."""
    prices = _make_regime_switching_prices(n_days=320, seed=103)
    ds = build_volatility_features(prices, horizon_days=21)
    cfg = HMMConfig(n_states=2, min_train_samples=60)

    X_bad = ds.X.iloc[:120].copy()
    X_bad.iloc[5, 0] = np.nan
    with pytest.raises(AIEngineException):
        GaussianHMMRegimeDetector(config=cfg).fit(X_bad)

    X_unsorted = ds.X.iloc[:120].iloc[::-1]
    with pytest.raises(DataLeakageError):
        GaussianHMMRegimeDetector(config=cfg).fit(X_unsorted)

    with pytest.raises(InsufficientDataError):
        GaussianHMMRegimeDetector(config=cfg).fit(ds.X.iloc[:40])

    # Constant feature matrix causes degenerate state occupancy -> ModelConvergenceError
    X_const = ds.X.iloc[:100].copy()
    X_const["ret_lag_1"] = 0.0
    X_const["vol_21"] = 0.15
    with pytest.raises(ModelConvergenceError):
        GaussianHMMRegimeDetector(config=cfg).fit(X_const)


def test_adding_future_observations_does_not_alter_filtered_probabilities() -> None:
    """Causal filtered P(S_t | y_{1:t}) must be invariant to appending future observations (unlike smoothed)."""
    prices = _make_regime_switching_prices(n_days=480, seed=104)
    ds = build_volatility_features(prices, horizon_days=21)
    cfg = HMMConfig(n_states=2, covariance_type="diag", random_seed=42)
    model = GaussianHMMRegimeDetector(config=cfg).fit(ds.X.iloc[:200])

    X_short = ds.X.iloc[200:260]
    X_long = ds.X.iloc[200:340].copy()
    # Inject a dramatic future volatility shock after row 60
    X_long.loc[X_long.index[60:], "vol_21"] = 0.95
    X_long.loc[X_long.index[60:], "ret_lag_1"] = -0.12

    res_short = model.filter_probabilities(X_short)
    res_long = model.filter_probabilities(X_long)
    assert isinstance(res_short, FilteredRegimeResult)
    np.testing.assert_allclose(
        res_short.probabilities, res_long.probabilities[:60], rtol=1e-13, atol=1e-13
    )

    # Contrast: hmmlearn.predict_proba() is SMOOTHED P(S_t | y_{1:T}) and DOES shift at t < T
    assert model._scaler_mean is not None and model._scaler_scale is not None
    assert model._startprob is not None and model._transmat is not None
    assert model._means is not None and model._covars is not None
    ref_hmm = GaussianHMM(n_components=2, covariance_type="diag")
    ref_hmm.startprob_ = model._startprob
    ref_hmm.transmat_ = model._transmat
    ref_hmm.means_ = model._means
    ref_hmm.covars_ = model._covars
    X_s_scaled = (np.asarray(X_short[list(cfg.observation_features)]) - model._scaler_mean) / model._scaler_scale
    X_l_scaled = (np.asarray(X_long[list(cfg.observation_features)]) - model._scaler_mean) / model._scaler_scale
    smooth_short = ref_hmm.predict_proba(X_s_scaled)
    smooth_long = ref_hmm.predict_proba(X_l_scaled)[:60]
    # Smoothed posterior at t=59 changes due to the shock at t=60, whereas filtered did NOT
    assert not np.allclose(smooth_short[-1], smooth_long[-1], atol=1e-6)


def test_future_price_perturbation_and_state_label_invariance() -> None:
    """Perturbing raw prices after Fold 0 train target horizon must not alter HMM fit or state labels."""
    prices = _make_regime_switching_prices(n_days=460, seed=105)
    ds_orig = build_volatility_features(prices, horizon_days=21)
    splitter = WalkForwardSplitter(
        mode="expanding", train_size=200, test_size=40, horizon_days=21
    )
    fold0 = next(splitter.split(ds_orig.X, ds_orig.y))
    tr_idx = fold0.train_indices.tolist()
    last_train_target_end = ds_orig.target_end_dates[tr_idx[-1]]

    prices_shock = prices.copy()
    shock_mask = prices_shock.index > last_train_target_end
    prices_shock.loc[shock_mask] = prices_shock.loc[shock_mask] * 3.0
    ds_shock = build_volatility_features(prices_shock, horizon_days=21)

    cfg = HMMConfig(n_states=2, covariance_type="diag", random_seed=42)
    m_orig = GaussianHMMRegimeDetector(config=cfg).fit(
        ds_orig.X.iloc[tr_idx], y_train=ds_orig.y.iloc[tr_idx]
    )
    m_shock = GaussianHMMRegimeDetector(config=cfg).fit(
        ds_shock.X.iloc[tr_idx], y_train=ds_shock.y.iloc[tr_idx]
    )

    assert m_orig.training_summary.state_order == m_shock.training_summary.state_order
    assert m_orig.training_summary.regime_labels == m_shock.training_summary.regime_labels
    np.testing.assert_allclose(
        m_orig.training_summary.transmat, m_shock.training_summary.transmat, atol=1e-12
    )
    assert m_orig.training_summary.state_forward_volatilities == pytest.approx(
        m_shock.training_summary.state_forward_volatilities, rel=1e-12
    )


def test_hmm_registry_state_dict_npz_round_trip_and_tamper(tmp_path: Path) -> None:
    """STAGE_4_HMM state_dict_npz persistence must preserve filtered probabilities and detect tampering."""
    prices = _make_regime_switching_prices(n_days=420, seed=106)
    ds = build_volatility_features(prices, horizon_days=21)
    cfg = HMMConfig(n_states=2, covariance_type="diag", random_seed=42)
    model = GaussianHMMRegimeDetector(config=cfg).fit(ds.X.iloc[:240], y_train=ds.y.iloc[:240])
    orig_res = model.filter_probabilities(ds.X.iloc[240:300])

    reg = ModelRegistry(artifact_dir=tmp_path)
    manifest = model.save_to_registry(
        reg,
        model_id="hmm_regime_2state",
        version="v3.4.0",
        data_snapshot_hash=ds.data_snapshot_hash,
        train_start_date=str(pd.Timestamp(ds.X.index[0]).date()),
        train_end_date=str(pd.Timestamp(ds.X.index[239]).date()),
    )
    assert manifest.stage == "STAGE_4_HMM"
    assert manifest.artifact_format == "state_dict_npz"
    assert manifest.dependencies["hmmlearn"] != "not-installed"

    reloaded, loaded_manifest = GaussianHMMRegimeDetector.load_from_registry(
        reg, model_id="hmm_regime_2state", version="v3.4.0"
    )
    assert loaded_manifest.artifact_sha256 == manifest.artifact_sha256
    reloaded_res = reloaded.filter_probabilities(ds.X.iloc[240:300])
    np.testing.assert_allclose(orig_res.probabilities, reloaded_res.probabilities, rtol=1e-12, atol=1e-12)

    (tmp_path / manifest.artifact_filename).write_bytes(b"corrupted-hmm-npz")
    with pytest.raises(ArtifactIntegrityError):
        GaussianHMMRegimeDetector.load_from_registry(
            reg, model_id="hmm_regime_2state", version="v3.4.0"
        )


def test_hmm_walk_forward_regime_evaluation_and_derived_vol_comparison() -> None:
    """Verify walk-forward regime diagnostics and identical-OOS derived implied-vol comparison."""
    prices = _make_regime_switching_prices(n_days=620, seed=107)
    cfg = HMMConfig(n_states=2, covariance_type="diag", random_seed=42)
    report = evaluate_regime_walk_forward(
        prices,
        config=cfg,
        horizon_days=21,
        train_size=220,
        test_size=50,
        mode="expanding",
    )
    assert isinstance(report, RegimeEvaluationReport)
    assert report.n_folds >= 3
    assert np.isfinite(report.pooled_log_likelihood_per_obs)
    assert report.volatility_separation > 0.0
    assert 0.0 <= report.high_vol_brier <= 1.0
    assert 0.0 < report.mean_persistence <= 1.0

    # Optional derived regime-implied volatility comparison on identical OOS dates & targets
    small_grid = (
        XGBoostHyperparameters(max_depth=2, learning_rate=0.05, n_estimators=40),
        XGBoostHyperparameters(max_depth=3, learning_rate=0.05, n_estimators=40),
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
        LSTMVolatilityForecaster(
            config=LSTMConfig(sequence_length=15, hidden_size=16, max_epochs=6, patience=2, random_seed=42)
        ),
        HMMImpliedVolatilityForecaster(config=cfg),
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
    assert len(summary) == 9
    assert "hmm_implied_vol" in set(summary["model_name"])


def test_rolling_and_expanding_context_propagation() -> None:
    """Verify explicit training-start context for expanding and rolling windows plus test_indices validation."""
    prices = _make_regime_switching_prices(n_days=520, seed=108)
    ds = build_volatility_features(prices, horizon_days=21)
    cfg = HMMConfig(n_states=2, covariance_type="diag", random_seed=42)

    # Rolling splitter: fold 1 has tr_idx[0] > 0
    splitter = WalkForwardSplitter(mode="rolling", train_size=200, test_size=40, horizon_days=21)
    folds = list(splitter.split(ds.X, ds.y))
    fold1 = folds[1]
    tr_idx = fold1.train_indices.tolist()
    te_idx = fold1.test_indices.tolist()
    assert tr_idx[0] > 0

    model = GaussianHMMRegimeDetector(config=cfg).fit(ds.X.iloc[tr_idx], y_train=ds.y.iloc[tr_idx])
    X_ctx = ds.X.iloc[: te_idx[-1] + 1]

    # Rolling explicit start matches standalone filtering from tr_idx[0]
    res_explicit = model.filter_with_context(X_ctx, te_idx, context_start_index=tr_idx[0])
    res_auto = model.filter_with_context(X_ctx, te_idx)
    standalone = model.filter_probabilities(ds.X.iloc[tr_idx[0] : te_idx[-1] + 1])
    rel_idx = [i - tr_idx[0] for i in te_idx]
    np.testing.assert_allclose(res_explicit.probabilities, standalone.probabilities[rel_idx], atol=1e-13)
    np.testing.assert_allclose(res_auto.probabilities, res_explicit.probabilities, atol=1e-13)

    # Expanding parity: context_start_index=0
    fold0 = folds[0]
    m0 = GaussianHMMRegimeDetector(config=cfg).fit(
        ds.X.iloc[fold0.train_indices.tolist()], y_train=ds.y.iloc[fold0.train_indices.tolist()]
    )
    te0 = fold0.test_indices.tolist()
    res0 = m0.filter_with_context(ds.X.iloc[: te0[-1] + 1], te0, context_start_index=0)
    full0 = m0.filter_probabilities(ds.X.iloc[: te0[-1] + 1])
    np.testing.assert_allclose(res0.probabilities, full0.probabilities[te0], atol=1e-13)

    # Terminal training belief propagated by transmat equals prior before first purge emission
    assert model._transmat is not None
    train_only_res = model.filter_probabilities(ds.X.iloc[tr_idx])
    propagated_prior = train_only_res.probabilities[-1] @ model._transmat
    np.testing.assert_allclose(np.sum(propagated_prior), 1.0, atol=1e-14)
    # Single-step manual update at first purge row matches causal filter at tr_idx[-1] + 1
    first_purge_idx = tr_idx[-1] + 1
    assert model._scaler_mean is not None and model._scaler_scale is not None
    assert model._means is not None and model._covars is not None
    from app.ai_engine.regime_detection import _compute_log_emissions
    x_p = (np.asarray(ds.X.iloc[[first_purge_idx]][list(cfg.observation_features)]) - model._scaler_mean) / model._scaler_scale
    b_p = np.exp(_compute_log_emissions(x_p, model._means, model._covars, cfg.covariance_type))[0]
    expected_p = (propagated_prior * b_p) / float(np.sum(propagated_prior * b_p))
    actual_p = model.filter_with_context(X_ctx, [first_purge_idx], context_start_index=tr_idx[0]).probabilities[0]
    np.testing.assert_allclose(actual_p, expected_p, rtol=1e-12, atol=1e-12)

    # OOS log-likelihood is strictly for requested test_indices (not training+purge)
    assert res_explicit.log_likelihood != pytest.approx(standalone.log_likelihood, abs=1e-3)
    assert len(res_explicit.probabilities) == len(te_idx)

    # Future perturbation after te_idx[-1] leaves filter_with_context identical
    X_future = ds.X.copy()
    X_future.loc[X_future.index[te_idx[-1] + 1 :], "vol_21"] = 0.99
    res_future = model.filter_with_context(X_future, te_idx, context_start_index=tr_idx[0])
    np.testing.assert_allclose(res_explicit.probabilities, res_future.probabilities, atol=1e-13)
    assert res_explicit.log_likelihood == pytest.approx(res_future.log_likelihood, rel=1e-13)

    # Invalid test_indices rejected
    with pytest.raises(AIEngineException):
        model.filter_with_context(X_ctx, [])
    with pytest.raises(AIEngineException):
        model.filter_with_context(X_ctx, [te_idx[0], te_idx[0]])
    with pytest.raises(AIEngineException):
        model.filter_with_context(X_ctx, [te_idx[1], te_idx[0]])
    with pytest.raises(InsufficientDataError):
        model.filter_with_context(X_ctx, [len(X_ctx)])


def test_hmm_convergence_status_and_max_iter_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify TOLERANCE_REACHED acceptance and rejection of MAX_ITERATIONS_REACHED / FAILED."""
    prices = _make_regime_switching_prices(n_days=420, seed=109)
    ds = build_volatility_features(prices, horizon_days=21)
    cfg = HMMConfig(n_states=2, n_iter=200, tol=1e-4, random_seed=42)
    model = GaussianHMMRegimeDetector(config=cfg).fit(ds.X.iloc[:240])
    assert model.training_summary.convergence_status == "TOLERANCE_REACHED"
    assert model.training_summary.converged is True

    # Simulate hmmlearn monitor_.converged=True due to iter == n_iter WITHOUT tol convergence
    from hmmlearn.hmm import GaussianHMM as _GHMM

    orig_fit = _GHMM.fit

    def _fit_max_iter_not_tol(self: _GHMM, X: np.ndarray, lengths: object = None) -> _GHMM:
        res = orig_fit(self, X, lengths)
        self.monitor_.history.clear()
        self.monitor_.history.extend([-500.0, -490.0])  # delta = 10.0 >= tol
        self.monitor_.iter = self.monitor_.n_iter
        return res

    monkeypatch.setattr(_GHMM, "fit", _fit_max_iter_not_tol)
    with pytest.raises(ModelConvergenceError, match="MAX_ITERATIONS_REACHED"):
        GaussianHMMRegimeDetector(config=cfg).fit(ds.X.iloc[:240])

    # Non-finite likelihood history -> status=FAILED
    def _fit_non_finite_history(self: _GHMM, X: np.ndarray, lengths: object = None) -> _GHMM:
        res = orig_fit(self, X, lengths)
        self.monitor_.history.clear()
        self.monitor_.history.extend([-500.0, float("nan")])
        return res

    monkeypatch.setattr(_GHMM, "fit", _fit_non_finite_history)
    with pytest.raises(ModelConvergenceError, match="FAILED"):
        GaussianHMMRegimeDetector(config=cfg).fit(ds.X.iloc[:240])


def test_stationary_distribution_sign_orientation_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify stationary eigenvector sign resolution, pi @ A == pi invariant, and invalid rejection."""
    # Asymmetric 2-state matrix
    a2 = np.array([[0.95, 0.05], [0.20, 0.80]], dtype=np.float64)
    pi2 = _compute_stationary_distribution(a2)
    np.testing.assert_allclose(pi2, np.array([0.8, 0.2]), atol=1e-12)
    np.testing.assert_allclose(pi2 @ a2, pi2, atol=1e-12)

    # Valid 3-state matrix
    a3 = np.array(
        [[0.90, 0.08, 0.02], [0.15, 0.70, 0.15], [0.05, 0.15, 0.80]], dtype=np.float64
    )
    pi3 = _compute_stationary_distribution(a3)
    assert np.all(pi3 >= 0.0)
    assert np.sum(pi3) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(pi3 @ a3, pi3, atol=1e-12)

    # Negated eigenvector orientation must still produce valid positive stationary distribution
    orig_eig = np.linalg.eig

    def _negated_eig(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vals, vecs = orig_eig(mat)
        return vals, -vecs

    monkeypatch.setattr(np.linalg, "eig", _negated_eig)
    pi2_neg = _compute_stationary_distribution(a2)
    np.testing.assert_allclose(pi2_neg, np.array([0.8, 0.2]), atol=1e-12)
    monkeypatch.undo()

    # Numerically invalid transition matrix (non-unit row sum / no unit eigenvalue)
    bad_mat = np.array([[0.5, 0.1], [0.2, 0.3]], dtype=np.float64)
    with pytest.raises(ModelConvergenceError):
        _compute_stationary_distribution(bad_mat)


def test_context_boundary_adversarial_and_rolling_persistence(tmp_path: Path) -> None:
    """Adversarial Check 1: enforce training boundary with explicit/auto/reloaded rolling context."""
    prices = _make_regime_switching_prices(n_days=520, seed=110)
    ds = build_volatility_features(prices, horizon_days=21)
    cfg = HMMConfig(n_states=2, covariance_type="diag", random_seed=42)

    splitter = WalkForwardSplitter(mode="rolling", train_size=200, test_size=40, horizon_days=21)
    fold1 = list(splitter.split(ds.X, ds.y))[1]
    tr_idx = fold1.train_indices.tolist()
    te_idx = fold1.test_indices.tolist()
    assert tr_idx[0] > 0

    model = GaussianHMMRegimeDetector(config=cfg).fit(ds.X.iloc[tr_idx], y_train=ds.y.iloc[tr_idx])
    X_ctx = ds.X.iloc[: te_idx[-1] + 1]

    # Explicit context_start_index before training start boundary must be rejected
    with pytest.raises(DataLeakageError):
        model.filter_with_context(X_ctx, te_idx, context_start_index=0)
    with pytest.raises(DataLeakageError):
        model.filter_with_context(X_ctx, te_idx, context_start_index=tr_idx[0] - 1)

    # Explicit context_start_index LATER than fitted training boundary must also be rejected
    # (initializing startprob_ mid-series would omit earlier observations and distort probabilities)
    with pytest.raises(DataLeakageError):
        model.filter_with_context(X_ctx, te_idx, context_start_index=tr_idx[0] + 1)
    with pytest.raises(DataLeakageError):
        model.filter_with_context(X_ctx, te_idx, context_start_index=te_idx[0])

    # Expanding-window model must reject context_start_index > 0 (later than index 0 boundary)
    fold0 = list(splitter.split(ds.X, ds.y))[0]
    m_exp = GaussianHMMRegimeDetector(config=cfg).fit(
        ds.X.iloc[fold0.train_indices.tolist()], y_train=ds.y.iloc[fold0.train_indices.tolist()]
    )
    te0 = fold0.test_indices.tolist()
    X_ctx0 = ds.X.iloc[: te0[-1] + 1]
    with pytest.raises(DataLeakageError):
        m_exp.filter_with_context(X_ctx0, te0, context_start_index=1)
    with pytest.raises(DataLeakageError):
        m_exp.filter_with_context(X_ctx0, te0, context_start_index=te0[0])
    # Exact boundary still works cleanly for expanding window
    np.testing.assert_allclose(
        m_exp.filter_with_context(X_ctx0, te0, context_start_index=0).probabilities,
        m_exp.filter_with_context(X_ctx0, te0).probabilities,
        atol=1e-13,
    )

    # Test indices before training boundary must be rejected
    with pytest.raises(DataLeakageError):
        model.filter_with_context(X_ctx, [tr_idx[0] - 1])

    # Dropping DatetimeIndex on X_context must not bypass boundary validation
    X_no_dates = X_ctx.reset_index(drop=True)
    with pytest.raises(DataLeakageError):
        model.filter_with_context(X_no_dates, te_idx)

    # Dropped exact training start row resolves to first available valid timestamp >= _train_start_timestamp
    X_missing_exact = X_ctx.drop(index=X_ctx.index[tr_idx[0]])
    te_shifted = [i - 1 for i in te_idx]
    res_missing = model.filter_with_context(X_missing_exact, te_shifted)
    res_missing_explicit = model.filter_with_context(
        X_missing_exact, te_shifted, context_start_index=tr_idx[0]
    )
    expected_shifted = model.filter_probabilities(X_missing_exact.iloc[tr_idx[0] :])
    rel_shifted = [i - tr_idx[0] for i in te_shifted]
    np.testing.assert_allclose(
        res_missing.probabilities, expected_shifted.probabilities[rel_shifted], atol=1e-13
    )
    np.testing.assert_allclose(
        res_missing_explicit.probabilities, res_missing.probabilities, atol=1e-13
    )
    # Explicit start later than the first available valid row on missing-boundary-row must fail
    with pytest.raises(DataLeakageError):
        model.filter_with_context(X_missing_exact, te_shifted, context_start_index=tr_idx[0] + 1)

    # numpy array test_indices must work cleanly
    res_np = model.filter_with_context(X_ctx, fold1.test_indices)
    np.testing.assert_allclose(res_np.probabilities, model.filter_with_context(X_ctx, te_idx).probabilities, atol=1e-13)

    # Registry round-trip preserves rolling training boundary
    reg = ModelRegistry(artifact_dir=tmp_path)
    model.save_to_registry(
        reg,
        model_id="hmm_rolling",
        version="v3.4.0",
        data_snapshot_hash=ds.data_snapshot_hash,
        train_start_date=str(pd.Timestamp(ds.X.index[tr_idx[0]]).date()),
        train_end_date=str(pd.Timestamp(ds.X.index[tr_idx[-1]]).date()),
    )
    reloaded, _ = GaussianHMMRegimeDetector.load_from_registry(
        reg, model_id="hmm_rolling", version="v3.4.0"
    )
    with pytest.raises(DataLeakageError):
        reloaded.filter_with_context(X_ctx, te_idx, context_start_index=0)
    np.testing.assert_allclose(
        reloaded.filter_with_context(X_ctx, te_idx).probabilities,
        res_np.probabilities,
        atol=1e-12,
    )

    # Rolling walk-forward evaluation & derived baseline integration
    roll_report = evaluate_regime_walk_forward(
        prices, config=cfg, horizon_days=21, train_size=200, test_size=40, mode="rolling"
    )
    assert roll_report.n_folds >= 2
    roll_eval = evaluate_baselines(
        prices,
        horizon_days=21,
        train_size=200,
        test_size=40,
        mode="rolling",
        baselines=[RollingVolBaseline(window=21), HMMImpliedVolatilityForecaster(config=cfg)],
    )
    roll_summary = aggregate_metrics(roll_eval)
    assert set(roll_summary["model_name"]) == {"rolling_vol_21d", "hmm_implied_vol"}


def test_hmm_convergence_summary_invariants_and_registry_adversarial(tmp_path: Path) -> None:
    """Adversarial Check 2: enforce summary consistency and reject missing/malformed/unconverged artifacts."""
    prices = _make_regime_switching_prices(n_days=420, seed=111)
    ds = build_volatility_features(prices, horizon_days=21)
    cfg = HMMConfig(n_states=2, covariance_type="diag", random_seed=42)
    model = GaussianHMMRegimeDetector(config=cfg).fit(ds.X.iloc[:240], y_train=ds.y.iloc[:240])
    s_orig = model.training_summary

    # HMMTrainingSummary invariants: converged must match convergence_status
    for bad_status in ("MAX_ITERATIONS_REACHED", "FAILED"):
        status_typed: ConvergenceStatus = bad_status
        with pytest.raises(ModelConvergenceError):
            HMMTrainingSummary(
                n_states=s_orig.n_states,
                observation_features=s_orig.observation_features,
                regime_labels=s_orig.regime_labels,
                state_order=s_orig.state_order,
                transmat=s_orig.transmat,
                startprob=s_orig.startprob,
                stationary_distribution=s_orig.stationary_distribution,
                expected_durations=s_orig.expected_durations,
                state_occupancy=s_orig.state_occupancy,
                unscaled_volatility_levels=s_orig.unscaled_volatility_levels,
                train_log_likelihood=s_orig.train_log_likelihood,
                n_iter=s_orig.n_iter,
                converged=True,
                convergence_status=status_typed,
            )
    with pytest.raises(ModelConvergenceError):
        HMMTrainingSummary(
            n_states=s_orig.n_states,
            observation_features=s_orig.observation_features,
            regime_labels=s_orig.regime_labels,
            state_order=s_orig.state_order,
            transmat=s_orig.transmat,
            startprob=s_orig.startprob,
            stationary_distribution=s_orig.stationary_distribution,
            expected_durations=s_orig.expected_durations,
            state_occupancy=s_orig.state_occupancy,
            unscaled_volatility_levels=s_orig.unscaled_volatility_levels,
            train_log_likelihood=s_orig.train_log_likelihood,
            n_iter=s_orig.n_iter,
            converged=False,
            convergence_status="TOLERANCE_REACHED",
        )

    # Full registry round-trip preserves convergence metadata & training diagnostics
    reg = ModelRegistry(artifact_dir=tmp_path)
    t_start = str(pd.Timestamp(ds.X.index[0]).date())
    t_end = str(pd.Timestamp(ds.X.index[239]).date())
    manifest = model.save_to_registry(
        reg,
        model_id="hmm_valid",
        version="v3.4.0",
        data_snapshot_hash=ds.data_snapshot_hash,
        train_start_date=t_start,
        train_end_date=t_end,
    )
    reloaded, _ = GaussianHMMRegimeDetector.load_from_registry(
        reg, model_id="hmm_valid", version="v3.4.0"
    )
    s_load = reloaded.training_summary
    assert s_load.converged is True
    assert s_load.convergence_status == s_orig.convergence_status == "TOLERANCE_REACHED"
    assert s_load.n_iter == s_orig.n_iter
    assert s_load.train_log_likelihood == pytest.approx(s_orig.train_log_likelihood, rel=1e-13)
    assert s_load.state_order == s_orig.state_order
    assert s_load.regime_labels == s_orig.regime_labels
    assert s_load.state_occupancy == pytest.approx(s_orig.state_occupancy, rel=1e-12)
    assert s_load.unscaled_volatility_levels == pytest.approx(
        s_orig.unscaled_volatility_levels, rel=1e-12
    )
    assert s_load.state_forward_volatilities == pytest.approx(
        s_orig.state_forward_volatilities, rel=1e-12
    )
    np.testing.assert_allclose(s_load.stationary_distribution, s_orig.stationary_distribution, atol=1e-12)

    raw_payload, _ = reg.load_artifact("hmm_valid", "v3.4.0")
    assert isinstance(raw_payload, dict)

    def _save_raw(ver: str, mutated: dict[str, np.ndarray], *, seed: int = 42, stage: str = "STAGE_4_HMM") -> None:
        reg.save_artifact(
            mutated,
            model_id="hmm_adv",
            version=ver,
            stage=stage,
            artifact_format="state_dict_npz",
            hyperparameters=cfg.to_dict(),
            random_seed=seed,
            data_snapshot_hash=ds.data_snapshot_hash,
            train_start_date=t_start,
            train_end_date=t_end,
        )

    # 1) Missing required convergence/diagnostic keys must fail safely
    for missing_key in (
        "converged_",
        "convergence_status_utf8",
        "n_iter_",
        "train_log_likelihood_",
        "state_occupancy_",
        "stationary_distribution_",
        "unscaled_volatility_levels_",
    ):
        p_miss = {k: v for k, v in raw_payload.items() if k != missing_key}
        ver = f"miss_{missing_key}"
        _save_raw(ver, p_miss)
        with pytest.raises(ArtifactIntegrityError):
            GaussianHMMRegimeDetector.load_from_registry(reg, model_id="hmm_adv", version=ver)

    # 2) Unconverged artifact (MAX_ITERATIONS_REACHED / converged=False) must be rejected
    p_maxiter = dict(raw_payload)
    p_maxiter["converged_"] = np.asarray([False], dtype=np.bool_)
    p_maxiter["convergence_status_utf8"] = np.frombuffer(b"MAX_ITERATIONS_REACHED", dtype=np.uint8).copy()
    _save_raw("unconv_maxiter", p_maxiter)
    with pytest.raises(ModelConvergenceError):
        GaussianHMMRegimeDetector.load_from_registry(reg, model_id="hmm_adv", version="unconv_maxiter")

    # 3) Inconsistent converged=True + MAX_ITERATIONS_REACHED must be rejected
    p_incons = dict(raw_payload)
    p_incons["converged_"] = np.asarray([True], dtype=np.bool_)
    p_incons["convergence_status_utf8"] = np.frombuffer(b"MAX_ITERATIONS_REACHED", dtype=np.uint8).copy()
    _save_raw("incons_conv", p_incons)
    with pytest.raises(ArtifactIntegrityError):
        GaussianHMMRegimeDetector.load_from_registry(reg, model_id="hmm_adv", version="incons_conv")

    # 4) Malformed/misleading regime labels ("Bull"/"Bear") must be rejected
    p_bullbear = dict(raw_payload)
    p_bullbear["regime_labels_utf8"] = np.frombuffer(
        json.dumps(["Bull Market", "Bear Market"]).encode("utf-8"), dtype=np.uint8
    ).copy()
    _save_raw("bad_labels", p_bullbear)
    with pytest.raises(ArtifactIntegrityError):
        GaussianHMMRegimeDetector.load_from_registry(reg, model_id="hmm_adv", version="bad_labels")

    # 5) Negative startprob, mismatched stationary_distribution, out-of-range n_iter, wrong stage
    p_neg_pi = dict(raw_payload)
    p_neg_pi["startprob_"] = np.array([-0.5, 1.5], dtype=np.float64)
    _save_raw("neg_pi", p_neg_pi)
    with pytest.raises(ArtifactIntegrityError):
        GaussianHMMRegimeDetector.load_from_registry(reg, model_id="hmm_adv", version="neg_pi")

    p_bad_stat = dict(raw_payload)
    p_bad_stat["stationary_distribution_"] = np.array([0.5, 0.5], dtype=np.float64)
    _save_raw("bad_stat", p_bad_stat)
    with pytest.raises(ArtifactIntegrityError):
        GaussianHMMRegimeDetector.load_from_registry(reg, model_id="hmm_adv", version="bad_stat")

    p_bad_iter = dict(raw_payload)
    p_bad_iter["n_iter_"] = np.asarray([cfg.n_iter + 5], dtype=np.int64)
    _save_raw("bad_iter", p_bad_iter)
    with pytest.raises(ArtifactIntegrityError):
        GaussianHMMRegimeDetector.load_from_registry(reg, model_id="hmm_adv", version="bad_iter")

    _save_raw("wrong_stage", dict(raw_payload), stage="STAGE_3_LSTM")
    with pytest.raises(ArtifactIntegrityError):
        GaussianHMMRegimeDetector.load_from_registry(reg, model_id="hmm_adv", version="wrong_stage")

    assert manifest.stage == "STAGE_4_HMM"

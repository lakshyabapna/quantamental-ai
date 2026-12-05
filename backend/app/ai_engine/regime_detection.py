"""Quantamental AI - Stage 4 Gaussian HMM Market Regime Detection (Module B, Step 3.4).

Implements a strictly causal Gaussian Hidden Markov Model (Gaussian HMM) for
financial market volatility regime detection:
    - Default 2-state configuration (``"Low Volatility"``, ``"High Volatility"``),
      configurable to 3 states (``"Low Volatility"``, ``"Moderate / Transitional"``,
      ``"High Volatility"``). Does NOT claim directional Bull/Bear predictions.
    - Strictly causal log-space forward filtering ``P(S_t | y_1, ..., y_t)``;
      never uses retrospective smoothed posteriors ``P(S_t | y_1:T)`` for
      historical inference or backtesting.
    - Train-only ``StandardScaler``, deterministic EM initialization, post-hoc
      canonical state sorting using training parameters only, and explicit
      numerical/convergence checks.
    - Walk-forward evaluation with primary regime diagnostics (OOS log-likelihood,
      conditional forward volatility separation, AUROC, Brier score, occupancy,
      persistence, switch rate) and optional training-calibrated derived
      regime-implied volatility comparison on identical OOS dates and targets.
    - Hardened numeric-only ``ModelRegistry`` persistence via ``state_dict_npz``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
import json
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union, cast

from hmmlearn.hmm import GaussianHMM
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from app.ai_engine.baselines import BaselinePredictor
from app.ai_engine.feature_pipeline import FeatureDataset, build_volatility_features
from app.ai_engine.registry import ModelManifest, ModelRegistry
from app.ai_engine.splitters import SplitMode, WalkForwardSplitter
from app.core.exceptions import (
    AIEngineException,
    ArtifactIntegrityError,
    DataLeakageError,
    InsufficientDataError,
    ModelConvergenceError,
)


CovarianceType = Literal["diag", "full", "tied", "spherical"]
ConvergenceStatus = Literal["TOLERANCE_REACHED", "MAX_ITERATIONS_REACHED", "FAILED"]
DEFAULT_HMM_OBSERVATION_FEATURES: Tuple[str, ...] = ("ret_lag_1", "vol_21")

_REGIME_LABELS_BY_STATES: Dict[int, Tuple[str, ...]] = {
    2: ("Low Volatility", "High Volatility"),
    3: ("Low Volatility", "Moderate / Transitional", "High Volatility"),
}


@dataclass(frozen=True)
class HMMConfig:
    """Validated configuration for ``GaussianHMMRegimeDetector``."""

    n_states: int = 2
    covariance_type: CovarianceType = "diag"
    observation_features: Tuple[str, ...] = DEFAULT_HMM_OBSERVATION_FEATURES
    n_iter: int = 200
    tol: float = 1e-4
    min_covar: float = 1e-4
    min_train_samples: int = 60
    min_state_occupancy: float = 0.01
    random_seed: int = 42

    def __post_init__(self) -> None:
        if isinstance(self.n_states, bool) or self.n_states not in (2, 3):
            raise AIEngineException(
                f"HMMConfig: n_states must be 2 or 3, got {self.n_states!r}."
            )
        if self.covariance_type not in ("diag", "full", "tied", "spherical"):
            raise AIEngineException(
                f"HMMConfig: unsupported covariance_type {self.covariance_type!r}."
            )
        if (
            not isinstance(self.observation_features, tuple)
            or not self.observation_features
            or any(not isinstance(c, str) or not c for c in self.observation_features)
            or len(set(self.observation_features)) != len(self.observation_features)
        ):
            raise AIEngineException(
                "HMMConfig: observation_features must be a non-empty tuple of unique strings."
            )
        for name, val, min_v in (
            ("n_iter", self.n_iter, 10),
            ("min_train_samples", self.min_train_samples, 30),
            ("random_seed", self.random_seed, 0),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < min_v:
                raise AIEngineException(
                    f"HMMConfig: {name} must be an integer >= {min_v}, got {val!r}."
                )
        for flt_name, flt_val in (
            ("tol", self.tol),
            ("min_covar", self.min_covar),
            ("min_state_occupancy", self.min_state_occupancy),
        ):
            if (
                isinstance(flt_val, bool)
                or not isinstance(flt_val, (int, float))
                or not np.isfinite(float(flt_val))
                or float(flt_val) <= 0.0
            ):
                raise AIEngineException(
                    f"HMMConfig: {flt_name} must be a finite float > 0, got {flt_val!r}."
                )
        if float(self.min_state_occupancy) >= 1.0 / float(self.n_states):
            raise AIEngineException(
                f"HMMConfig: min_state_occupancy ({self.min_state_occupancy}) must be < {1.0 / self.n_states:.4f}."
            )

    @property
    def regime_labels(self) -> Tuple[str, ...]:
        return _REGIME_LABELS_BY_STATES[self.n_states]

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["observation_features"] = list(self.observation_features)
        return data


@dataclass(frozen=True)
class HMMTrainingSummary:
    """Canonical post-hoc sorted HMM parameters and convergence diagnostics."""

    n_states: int
    observation_features: Tuple[str, ...]
    regime_labels: Tuple[str, ...]
    state_order: Tuple[int, ...]
    transmat: np.ndarray
    startprob: np.ndarray
    stationary_distribution: np.ndarray
    expected_durations: Tuple[float, ...]
    state_occupancy: Tuple[float, ...]
    unscaled_volatility_levels: Tuple[float, ...]
    train_log_likelihood: float
    n_iter: int
    converged: bool
    convergence_status: ConvergenceStatus = "TOLERANCE_REACHED"
    state_forward_volatilities: Optional[Tuple[float, ...]] = None

    def __post_init__(self) -> None:
        if self.convergence_status not in ("TOLERANCE_REACHED", "MAX_ITERATIONS_REACHED", "FAILED"):
            raise AIEngineException(
                f"HMMTrainingSummary: invalid convergence_status {self.convergence_status!r}."
            )
        if not isinstance(self.converged, bool):
            raise AIEngineException(
                f"HMMTrainingSummary: converged must be a bool, got {self.converged!r}."
            )
        expected_converged = self.convergence_status == "TOLERANCE_REACHED"
        if self.converged != expected_converged:
            raise ModelConvergenceError(
                f"HMMTrainingSummary: converged={self.converged} is inconsistent with "
                f"convergence_status={self.convergence_status!r}."
            )
        if isinstance(self.n_iter, bool) or not isinstance(self.n_iter, int) or self.n_iter < 0:
            raise AIEngineException(
                f"HMMTrainingSummary: n_iter must be a non-negative int, got {self.n_iter!r}."
            )
        if not np.isfinite(float(self.train_log_likelihood)):
            raise ModelConvergenceError(
                f"HMMTrainingSummary: train_log_likelihood must be finite, got {self.train_log_likelihood!r}."
            )


@dataclass(frozen=True)
class FilteredRegimeResult:
    """Strictly causal filtered regime probabilities P(S_t | y_{1:t})."""

    probabilities: np.ndarray
    regime_indices: np.ndarray
    regime_labels: Tuple[str, ...]
    log_likelihood: float
    log_likelihood_per_obs: float
    timestamps: Optional[pd.DatetimeIndex] = None


@dataclass(frozen=True)
class RegimeFoldDiagnostics:
    """Out-of-sample regime evaluation diagnostics for a single walk-forward fold."""

    fold_id: int
    n_samples: int
    test_start_date: str
    test_end_date: str
    oos_log_likelihood_per_obs: float
    low_vol_mean_fwd_vol: float
    high_vol_mean_fwd_vol: float
    volatility_separation: float
    high_vol_auroc: float
    high_vol_brier: float
    switch_rate_per_100: float
    mean_persistence: float
    state_occupancy: Tuple[float, ...]


@dataclass(frozen=True)
class RegimeEvaluationReport:
    """Aggregated walk-forward regime diagnostics for Stage 4 Gaussian HMM."""

    n_states: int
    n_folds: int
    total_oos_samples: int
    pooled_log_likelihood_per_obs: float
    low_vol_mean_fwd_vol: float
    high_vol_mean_fwd_vol: float
    volatility_separation: float
    high_vol_auroc: float
    high_vol_brier: float
    switch_rate_per_100: float
    mean_persistence: float
    pooled_state_occupancy: Tuple[float, ...]
    fold_diagnostics: Tuple[RegimeFoldDiagnostics, ...]
    implied_vol_note: str = (
        "Any regime-implied volatility forecast is a derived training-calibrated expectation, "
        "not a native HMM point forecast."
    )


def _validate_observation_df(
    X: pd.DataFrame,
    obs_cols: Tuple[str, ...],
    caller: str,
) -> np.ndarray:
    if not isinstance(X, pd.DataFrame):
        raise AIEngineException(f"{caller}: expected pd.DataFrame, got {type(X).__name__}.")
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise AIEngineException(f"{caller}: X must be a non-empty 2-D DataFrame.")
    missing = [c for c in obs_cols if c not in X.columns]
    if missing:
        raise AIEngineException(f"{caller}: missing required observation columns: {missing}.")
    if isinstance(X.index, pd.DatetimeIndex):
        if X.index.hasnans:
            raise AIEngineException(f"{caller}: X DatetimeIndex contains NaT timestamps.")
        if X.index.has_duplicates or not X.index.is_monotonic_increasing:
            raise DataLeakageError(
                f"{caller}: X DatetimeIndex must be strictly increasing without duplicates."
            )
    arr = np.asarray(X.loc[:, list(obs_cols)], dtype=np.float64)
    if np.any(~np.isfinite(arr)):
        raise AIEngineException(f"{caller}: observation features contain NaN or Inf values.")
    return arr


def _extract_covars_2d_or_3d(
    covars: np.ndarray,
    cov_type: CovarianceType,
    n_states: int,
    n_features: int,
) -> np.ndarray:
    """Normalize hmmlearn covariance representation for validation and persistence."""
    arr = np.asarray(covars, dtype=np.float64)
    if cov_type == "diag":
        if arr.ndim == 3 and arr.shape == (n_states, n_features, n_features):
            arr = np.diagonal(arr, axis1=1, axis2=2).copy()
        if arr.shape != (n_states, n_features):
            raise ModelConvergenceError(
                f"Invalid diag covariance shape {arr.shape}; expected {(n_states, n_features)}."
            )
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ModelConvergenceError("GaussianHMM diag covariances must be finite and > 0.")
        return arr

    if cov_type == "spherical":
        if arr.ndim == 3 and arr.shape == (n_states, n_features, n_features):
            arr = arr[:, 0, 0].copy()
        elif arr.ndim == 2 and arr.shape == (n_states, n_features):
            arr = arr[:, 0].copy()
        if arr.shape != (n_states,):
            raise ModelConvergenceError(
                f"Invalid spherical covariance shape {arr.shape}; expected {(n_states,)}."
            )
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ModelConvergenceError("GaussianHMM spherical covariances must be finite and > 0.")
        return arr

    if cov_type == "tied":
        if arr.shape != (n_features, n_features):
            raise ModelConvergenceError(
                f"Invalid tied covariance shape {arr.shape}; expected {(n_features, n_features)}."
            )
        if not np.all(np.isfinite(arr)):
            raise ModelConvergenceError("GaussianHMM tied covariance contains non-finite values.")
        try:
            np.linalg.cholesky(0.5 * (arr + arr.T))
        except np.linalg.LinAlgError as exc:
            raise ModelConvergenceError("GaussianHMM tied covariance is not positive-definite.") from exc
        return arr

    # full
    if arr.shape != (n_states, n_features, n_features):
        raise ModelConvergenceError(
            f"Invalid full covariance shape {arr.shape}; expected {(n_states, n_features, n_features)}."
        )
    if not np.all(np.isfinite(arr)):
        raise ModelConvergenceError("GaussianHMM full covariances contain non-finite values.")
    for k in range(n_states):
        try:
            np.linalg.cholesky(0.5 * (arr[k] + arr[k].T))
        except np.linalg.LinAlgError as exc:
            raise ModelConvergenceError(
                f"GaussianHMM full covariance for state {k} is not positive-definite."
            ) from exc
    return arr


def _compute_log_emissions(
    X_scaled: np.ndarray,
    means: np.ndarray,
    covars: np.ndarray,
    cov_type: CovarianceType,
) -> np.ndarray:
    """Compute exact Gaussian log-emission matrix [T, K] without accessing future rows."""
    n_samples, n_features = X_scaled.shape
    n_states = means.shape[0]
    log_b = np.empty((n_samples, n_states), dtype=np.float64)
    const = -0.5 * n_features * math.log(2.0 * math.pi)

    if cov_type == "diag":
        for k in range(n_states):
            var_k = covars[k]
            diff = X_scaled - means[k]
            log_det = float(np.sum(np.log(var_k)))
            quad = np.sum((diff * diff) / var_k, axis=1)
            log_b[:, k] = const - 0.5 * (log_det + quad)
    elif cov_type == "spherical":
        for k in range(n_states):
            var_k = float(covars[k])
            diff = X_scaled - means[k]
            log_det = n_features * math.log(var_k)
            quad = np.sum(diff * diff, axis=1) / var_k
            log_b[:, k] = const - 0.5 * (log_det + quad)
    else:
        for k in range(n_states):
            cov_k = covars if cov_type == "tied" else covars[k]
            sym_k = 0.5 * (cov_k + cov_k.T)
            chol = np.linalg.cholesky(sym_k)
            log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
            diff = X_scaled - means[k]
            solved = np.linalg.solve(chol, diff.T).T
            quad = np.sum(solved * solved, axis=1)
            log_b[:, k] = const - 0.5 * (log_det + quad)

    if np.any(~np.isfinite(log_b)):
        raise ModelConvergenceError("GaussianHMM log-emission probabilities became non-finite.")
    return log_b


def _forward_filter_log_space(
    X_scaled: np.ndarray,
    startprob: np.ndarray,
    transmat: np.ndarray,
    means: np.ndarray,
    covars: np.ndarray,
    cov_type: CovarianceType,
) -> Tuple[np.ndarray, float]:
    """Run strictly causal scaled forward recursion in log-space returning P(S_t | y_{1:t})."""
    log_b = _compute_log_emissions(X_scaled, means, covars, cov_type)
    n_samples, n_states = log_b.shape

    log_pi = np.log(np.clip(startprob, 1e-300, 1.0))
    log_a = np.log(np.clip(transmat, 1e-300, 1.0))

    probs = np.empty((n_samples, n_states), dtype=np.float64)
    total_ll = 0.0

    # t = 0
    log_alpha = log_pi + log_b[0]
    log_c = float(logsumexp(log_alpha))
    if not np.isfinite(log_c):
        raise ModelConvergenceError("Forward filter encountered non-finite normalization at t=0.")
    log_alpha = log_alpha - log_c
    total_ll += log_c
    p0 = np.exp(log_alpha)
    probs[0] = p0 / float(np.sum(p0))

    # t = 1 .. T - 1
    for t in range(1, n_samples):
        # log_pred[j] = logsumexp_i(log_alpha[i] + log_A[i, j])
        log_pred = logsumexp(log_alpha[:, None] + log_a, axis=0)
        log_alpha = log_pred + log_b[t]
        log_c = float(logsumexp(log_alpha))
        if not np.isfinite(log_c):
            raise ModelConvergenceError(
                f"Forward filter encountered non-finite normalization at t={t}."
            )
        log_alpha = log_alpha - log_c
        total_ll += log_c
        pt = np.exp(log_alpha)
        probs[t] = pt / float(np.sum(pt))

    if np.any(~np.isfinite(probs)):
        raise ModelConvergenceError("Forward filter produced non-finite state probabilities.")
    return probs, float(total_ll)


def _compute_stationary_distribution(
    transmat: np.ndarray,
    *,
    tol: float = 1e-8,
) -> np.ndarray:
    """Compute and verify stationary distribution pi_inf satisfying pi_inf @ A = pi_inf."""
    if transmat.ndim != 2 or transmat.shape[0] != transmat.shape[1] or transmat.shape[0] == 0:
        raise ModelConvergenceError(f"Invalid transition matrix shape {transmat.shape}.")
    if not np.all(np.isfinite(transmat)) or np.any(transmat < -1e-12):
        raise ModelConvergenceError("Transition matrix contains non-finite or negative entries.")

    eigvals, eigvecs = np.linalg.eig(transmat.T)
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    if not np.isfinite(eigvals[idx]) or abs(complex(eigvals[idx]) - 1.0) > 1e-6:
        raise ModelConvergenceError(
            f"Transition matrix has no unit eigenvalue (closest={eigvals[idx]!r})."
        )

    raw_vec = eigvecs[:, idx]
    if float(np.max(np.abs(np.imag(raw_vec)))) > 1e-8:
        raise ModelConvergenceError("Stationary eigenvector has non-negligible imaginary component.")

    vec = np.real(raw_vec).astype(np.float64)
    # Resolve arbitrary eigenvector sign before validating non-negativity
    vec_sum = float(np.sum(vec))
    if vec_sum < 0.0:
        vec = -vec
    elif vec_sum == 0.0:
        max_pos = int(np.argmax(np.abs(vec)))
        if vec[max_pos] < 0.0:
            vec = -vec

    if not np.all(np.isfinite(vec)) or float(np.min(vec)) < -1e-12:
        raise ModelConvergenceError(
            f"Stationary eigenvector has invalid negative/non-finite entries (min={np.min(vec)!r})."
        )
    vec = np.maximum(vec, 0.0)
    total = float(np.sum(vec))
    if total <= 0.0 or not np.isfinite(total):
        raise ModelConvergenceError("Stationary eigenvector sum is non-positive or non-finite.")

    pi_stat = vec / total
    residual = float(np.max(np.abs(pi_stat @ transmat - pi_stat)))
    if not np.isfinite(residual) or residual > tol:
        raise ModelConvergenceError(
            f"Stationary distribution residual {residual:.2e} exceeds tolerance {tol:.2e}."
        )
    return pi_stat


class GaussianHMMRegimeDetector:
    """Causal Gaussian HMM for volatility regime detection with train-only state labeling."""

    def __init__(
        self,
        config: Optional[HMMConfig] = None,
        *,
        name: str = "gaussian_hmm",
    ) -> None:
        self._config = config or HMMConfig()
        self._name = name
        self._scaler_mean: Optional[np.ndarray] = None
        self._scaler_scale: Optional[np.ndarray] = None
        self._startprob: Optional[np.ndarray] = None
        self._transmat: Optional[np.ndarray] = None
        self._means: Optional[np.ndarray] = None
        self._covars: Optional[np.ndarray] = None
        self._train_start_timestamp: Optional[pd.Timestamp] = None
        self._summary: Optional[HMMTrainingSummary] = None

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def config(self) -> HMMConfig:
        return self._config

    @property
    def training_summary(self) -> HMMTrainingSummary:
        if self._summary is None:
            raise AIEngineException("GaussianHMMRegimeDetector: model is not fitted.")
        return self._summary

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: Optional[pd.Series] = None,
    ) -> "GaussianHMMRegimeDetector":
        """Fit scaler + GaussianHMM on ``X_train``, sort states post-hoc, and optionally calibrate forward vol."""
        cfg = self._config
        X_raw = _validate_observation_df(
            X_train, cfg.observation_features, "GaussianHMMRegimeDetector.fit"
        )
        min_req = max(cfg.min_train_samples, cfg.n_states * 30)
        if len(X_raw) < min_req:
            raise InsufficientDataError(
                f"GaussianHMMRegimeDetector.fit requires at least {min_req} rows, got {len(X_raw)}."
            )

        y_arr: Optional[np.ndarray] = None
        if y_train is not None:
            if not isinstance(y_train, pd.Series):
                raise AIEngineException(
                    f"GaussianHMMRegimeDetector.fit: y_train must be pd.Series, got {type(y_train).__name__}."
                )
            if len(y_train) != len(X_train) or not X_train.index.equals(y_train.index):
                raise DataLeakageError(
                    "GaussianHMMRegimeDetector.fit: X_train and y_train indices must match exactly."
                )
            y_arr = np.asarray(y_train, dtype=np.float64)
            if y_arr.ndim != 1 or np.any(~np.isfinite(y_arr)):
                raise AIEngineException("GaussianHMMRegimeDetector.fit: y_train has non-finite values.")

        scaler = StandardScaler()
        X_scaled = np.asarray(scaler.fit_transform(X_raw), dtype=np.float64)
        scaler_mean = np.asarray(scaler.mean_, dtype=np.float64)
        scaler_scale = np.asarray(scaler.scale_, dtype=np.float64)

        hmm = GaussianHMM(
            n_components=cfg.n_states,
            covariance_type=cfg.covariance_type,
            n_iter=cfg.n_iter,
            tol=cfg.tol,
            min_covar=cfg.min_covar,
            random_state=cfg.random_seed,
        )
        hmm.fit(X_scaled)

        raw_history = getattr(hmm.monitor_, "history", ())
        history = [float(v) for v in raw_history]
        n_iter_done = int(getattr(hmm.monitor_, "iter", 0))
        if not history or any(not np.isfinite(v) for v in history):
            raise ModelConvergenceError(
                "GaussianHMM produced empty or non-finite log-likelihood history (status=FAILED)."
            )
        if len(history) < 2:
            status: ConvergenceStatus = (
                "MAX_ITERATIONS_REACHED" if n_iter_done >= cfg.n_iter else "FAILED"
            )
            raise ModelConvergenceError(
                f"GaussianHMM failed to achieve tolerance convergence (status={status}, n_iter={n_iter_done})."
            )
        last_delta = float(history[-1] - history[-2])
        # Verify genuine tolerance achievement rather than hmmlearn's monitor_.converged
        # (which returns True on iter == n_iter even if tolerance was not met).
        # Allow tiny negative numerical EM plateau jitter (> -max(cfg.tol, 1e-3)) when
        # stopped before max_iter, while rejecting max-iteration exhaustion and divergence.
        neg_jitter_floor = -max(cfg.tol, 1e-3)
        if last_delta >= cfg.tol:
            status = "MAX_ITERATIONS_REACHED" if n_iter_done >= cfg.n_iter else "FAILED"
            raise ModelConvergenceError(
                f"GaussianHMM did not satisfy tolerance={cfg.tol} (status={status}, "
                f"n_iter={n_iter_done}/{cfg.n_iter}, last_delta={last_delta:.6e})."
            )
        if last_delta < neg_jitter_floor:
            raise ModelConvergenceError(
                f"GaussianHMM log-likelihood diverged (status=FAILED, "
                f"n_iter={n_iter_done}/{cfg.n_iter}, last_delta={last_delta:.6e})."
            )
        convergence_status: ConvergenceStatus = "TOLERANCE_REACHED"

        raw_start = np.asarray(hmm.startprob_, dtype=np.float64)
        raw_trans = np.asarray(hmm.transmat_, dtype=np.float64)
        raw_means = np.asarray(hmm.means_, dtype=np.float64)
        raw_covars = _extract_covars_2d_or_3d(
            np.asarray(hmm.covars_, dtype=np.float64),
            cfg.covariance_type,
            cfg.n_states,
            len(cfg.observation_features),
        )

        if (
            np.any(~np.isfinite(raw_start))
            or np.any(~np.isfinite(raw_trans))
            or np.any(~np.isfinite(raw_means))
            or not np.allclose(np.sum(raw_start), 1.0, atol=1e-6)
            or not np.allclose(np.sum(raw_trans, axis=1), 1.0, atol=1e-6)
        ):
            raise ModelConvergenceError(
                "GaussianHMM produced invalid or unnormalized parameters."
            )

        # Post-hoc canonical state sorting strictly from training parameters:
        # primary key = unscaled mean of volatility feature (or trace of unscaled covariance).
        unscaled_means = raw_means * scaler_scale[None, :] + scaler_mean[None, :]
        vol_cols = [
            i for i, c in enumerate(cfg.observation_features) if c.startswith("vol_")
        ]
        ret_idx = (
            cfg.observation_features.index("ret_lag_1")
            if "ret_lag_1" in cfg.observation_features
            else 0
        )

        def _state_sort_key(k: int) -> Tuple[float, float, int]:
            if vol_cols:
                primary_vol = float(unscaled_means[k, vol_cols[0]])
            elif cfg.covariance_type == "diag":
                primary_vol = float(np.sum(raw_covars[k] * (scaler_scale**2)))
            elif cfg.covariance_type == "spherical":
                primary_vol = float(raw_covars[k] * np.sum(scaler_scale**2))
            elif cfg.covariance_type == "tied":
                primary_vol = float(np.sum(np.diag(raw_covars) * (scaler_scale**2)))
            else:
                primary_vol = float(np.sum(np.diag(raw_covars[k]) * (scaler_scale**2)))

            if cfg.covariance_type == "diag":
                ret_var = float(raw_covars[k, ret_idx] * (scaler_scale[ret_idx] ** 2))
            elif cfg.covariance_type == "spherical":
                ret_var = float(raw_covars[k] * (scaler_scale[ret_idx] ** 2))
            elif cfg.covariance_type == "tied":
                ret_var = float(raw_covars[ret_idx, ret_idx] * (scaler_scale[ret_idx] ** 2))
            else:
                ret_var = float(raw_covars[k, ret_idx, ret_idx] * (scaler_scale[ret_idx] ** 2))
            return (primary_vol, ret_var, k)

        order = tuple(sorted(range(cfg.n_states), key=_state_sort_key))
        order_idx = np.asarray(order, dtype=np.int64)

        sorted_start = raw_start[order_idx].copy()
        sorted_trans = raw_trans[np.ix_(order_idx, order_idx)].copy()
        sorted_means = raw_means[order_idx].copy()
        if cfg.covariance_type == "tied":
            sorted_covars = raw_covars.copy()
        else:
            sorted_covars = raw_covars[order_idx].copy()

        train_probs, train_ll = _forward_filter_log_space(
            X_scaled,
            sorted_start,
            sorted_trans,
            sorted_means,
            sorted_covars,
            cfg.covariance_type,
        )
        train_states = np.argmax(train_probs, axis=1)
        occupancy = tuple(
            float(np.mean(train_states == k)) for k in range(cfg.n_states)
        )
        if any(occ < cfg.min_state_occupancy for occ in occupancy):
            raise ModelConvergenceError(
                f"GaussianHMM collapsed into degenerate state occupancy {occupancy} "
                f"(min_state_occupancy={cfg.min_state_occupancy})."
            )

        state_fwd_vols: Optional[Tuple[float, ...]] = None
        if y_arr is not None:
            calibrated: List[float] = []
            for k in range(cfg.n_states):
                weights = train_probs[:, k]
                w_sum = float(np.sum(weights))
                if w_sum <= 1e-12:
                    calibrated.append(float(np.mean(y_arr)))
                else:
                    calibrated.append(float(np.sum(weights * y_arr) / w_sum))
            state_fwd_vols = tuple(calibrated)

        durations = tuple(
            float(1.0 / (1.0 - sorted_trans[k, k])) if sorted_trans[k, k] < 1.0 - 1e-12 else float("inf")
            for k in range(cfg.n_states)
        )
        stationary = _compute_stationary_distribution(sorted_trans)
        vol_levels = tuple(float(_state_sort_key(k)[0]) for k in order)

        self._scaler_mean = scaler_mean
        self._scaler_scale = scaler_scale
        self._startprob = sorted_start
        self._transmat = sorted_trans
        self._means = sorted_means
        self._covars = sorted_covars
        self._train_start_timestamp = (
            pd.Timestamp(X_train.index[0]) if isinstance(X_train.index, pd.DatetimeIndex) else None
        )
        self._summary = HMMTrainingSummary(
            n_states=cfg.n_states,
            observation_features=cfg.observation_features,
            regime_labels=cfg.regime_labels,
            state_order=order,
            transmat=sorted_trans,
            startprob=sorted_start,
            stationary_distribution=stationary,
            expected_durations=durations,
            state_occupancy=occupancy,
            unscaled_volatility_levels=vol_levels,
            train_log_likelihood=float(train_ll),
            n_iter=n_iter_done,
            converged=True,
            convergence_status=convergence_status,
            state_forward_volatilities=state_fwd_vols,
        )
        return self

    def _ensure_fitted(self) -> None:
        if (
            self._scaler_mean is None
            or self._scaler_scale is None
            or self._startprob is None
            or self._transmat is None
            or self._means is None
            or self._covars is None
            or self._summary is None
        ):
            raise AIEngineException("GaussianHMMRegimeDetector: call fit() before inference.")

    def filter_probabilities(self, X: pd.DataFrame) -> FilteredRegimeResult:
        """Compute strictly causal filtered probabilities P(S_t | y_{1:t}) for every row in ``X``."""
        self._ensure_fitted()
        assert self._scaler_mean is not None
        assert self._scaler_scale is not None
        assert self._startprob is not None
        assert self._transmat is not None
        assert self._means is not None
        assert self._covars is not None

        cfg = self._config
        X_raw = _validate_observation_df(
            X, cfg.observation_features, "GaussianHMMRegimeDetector.filter_probabilities"
        )
        X_scaled = (X_raw - self._scaler_mean) / self._scaler_scale
        probs, total_ll = _forward_filter_log_space(
            X_scaled,
            self._startprob,
            self._transmat,
            self._means,
            self._covars,
            cfg.covariance_type,
        )
        indices = np.argmax(probs, axis=1).astype(np.int64)
        labels = tuple(cfg.regime_labels[int(idx)] for idx in indices)
        timestamps = X.index if isinstance(X.index, pd.DatetimeIndex) else None
        return FilteredRegimeResult(
            probabilities=probs,
            regime_indices=indices,
            regime_labels=labels,
            log_likelihood=float(total_ll),
            log_likelihood_per_obs=float(total_ll / len(X_raw)),
            timestamps=timestamps,
        )

    def filter_with_context(
        self,
        X_context: pd.DataFrame,
        test_indices: Union[Sequence[int], np.ndarray],
        *,
        context_start_index: Optional[Union[int, np.integer]] = None,
    ) -> FilteredRegimeResult:
        """Propagate causal forward filter from training start over ``X_context`` and slice ``test_indices``."""
        self._ensure_fitted()
        assert self._scaler_mean is not None and self._scaler_scale is not None
        assert self._startprob is not None and self._transmat is not None
        assert self._means is not None and self._covars is not None

        if not isinstance(X_context, pd.DataFrame) or X_context.ndim != 2 or X_context.shape[0] == 0 or X_context.shape[1] == 0:
            raise AIEngineException(
                "GaussianHMMRegimeDetector.filter_with_context: X_context must be a non-empty 2-D DataFrame."
            )

        raw_indices = list(test_indices)
        if not raw_indices:
            raise AIEngineException("GaussianHMMRegimeDetector.filter_with_context: test_indices is empty.")
        idx_list: List[int] = []
        for raw_i in raw_indices:
            if isinstance(raw_i, bool) or not isinstance(raw_i, (int, np.integer)):
                raise AIEngineException(
                    f"GaussianHMMRegimeDetector.filter_with_context: test_indices must be integers, got {raw_i!r}."
                )
            idx_list.append(int(raw_i))

        if any(idx_list[i] <= idx_list[i - 1] for i in range(1, len(idx_list))):
            raise AIEngineException(
                "GaussianHMMRegimeDetector.filter_with_context: test_indices must be unique and strictly increasing."
            )
        if idx_list[0] < 0 or idx_list[-1] >= len(X_context):
            raise InsufficientDataError(
                f"test_indices [{idx_list[0]}..{idx_list[-1]}] out of bounds for len(X_context)={len(X_context)}."
            )

        ctx_index = X_context.index[: idx_list[-1] + 1]
        if isinstance(ctx_index, pd.DatetimeIndex):
            if ctx_index.hasnans:
                raise AIEngineException(
                    "GaussianHMMRegimeDetector.filter_with_context: X_context DatetimeIndex contains NaT timestamps."
                )
            if ctx_index.has_duplicates or not ctx_index.is_monotonic_increasing:
                raise DataLeakageError(
                    "GaussianHMMRegimeDetector.filter_with_context: X_context DatetimeIndex must be strictly increasing without duplicates."
                )
        elif self._train_start_timestamp is not None:
            raise DataLeakageError(
                "GaussianHMMRegimeDetector.filter_with_context: X_context must preserve a DatetimeIndex "
                "to validate the fitted training boundary."
            )

        if self._train_start_timestamp is not None:
            assert isinstance(ctx_index, pd.DatetimeIndex)
            first_test_ts = pd.Timestamp(ctx_index[idx_list[0]])
            if first_test_ts < self._train_start_timestamp:
                raise DataLeakageError(
                    f"First requested test index ({idx_list[0]}, {first_test_ts.date()}) precedes fitted "
                    f"training start boundary ({self._train_start_timestamp.date()})."
                )
            expected_start = int(ctx_index.searchsorted(self._train_start_timestamp, side="left"))
            if expected_start > idx_list[0]:
                raise DataLeakageError(
                    f"Training start boundary ({self._train_start_timestamp.date()}) is after first test index ({idx_list[0]})."
                )
        else:
            expected_start = 0

        if context_start_index is not None:
            if isinstance(context_start_index, bool) or not isinstance(context_start_index, (int, np.integer)):
                raise AIEngineException("context_start_index must be an integer.")
            start_idx = int(context_start_index)
            if start_idx < 0 or start_idx > idx_list[0]:
                raise AIEngineException(
                    f"context_start_index ({start_idx}) must satisfy 0 <= start <= test_indices[0] ({idx_list[0]})."
                )
            if self._train_start_timestamp is not None:
                assert isinstance(ctx_index, pd.DatetimeIndex)
                start_ts = pd.Timestamp(ctx_index[start_idx])
                if start_idx < expected_start:
                    raise DataLeakageError(
                        f"context_start_index ({start_idx}, {start_ts.date()}) precedes fitted "
                        f"training start boundary ({self._train_start_timestamp.date()})."
                    )
                if start_idx > expected_start:
                    expected_ts = pd.Timestamp(ctx_index[expected_start])
                    raise DataLeakageError(
                        f"context_start_index ({start_idx}, {start_ts.date()}) starts later than the fitted "
                        f"training boundary ({expected_start}, {expected_ts.date()}); initializing from "
                        "startprob_ mid-series would omit earlier observations and corrupt the causal filter."
                    )
        else:
            start_idx = expected_start

        # Slice strictly [start_idx .. idx_list[-1]] so no observation after the last requested index is read.
        causal_ctx = X_context.iloc[start_idx : idx_list[-1] + 1]
        X_raw = _validate_observation_df(
            causal_ctx,
            self._config.observation_features,
            "GaussianHMMRegimeDetector.filter_with_context",
        )
        X_scaled = (X_raw - self._scaler_mean) / self._scaler_scale
        log_b = _compute_log_emissions(
            X_scaled, self._means, self._covars, self._config.covariance_type
        )
        log_pi = np.log(np.clip(self._startprob, 1e-300, 1.0))
        log_a = np.log(np.clip(self._transmat, 1e-300, 1.0))

        n_ctx = len(X_scaled)
        n_states = self._config.n_states
        probs = np.empty((n_ctx, n_states), dtype=np.float64)
        step_lls = np.empty(n_ctx, dtype=np.float64)

        log_alpha = log_pi + log_b[0]
        log_c = float(logsumexp(log_alpha))
        if not np.isfinite(log_c):
            raise ModelConvergenceError("Forward filter encountered non-finite normalization at context start.")
        log_alpha = log_alpha - log_c
        step_lls[0] = log_c
        p0 = np.exp(log_alpha)
        probs[0] = p0 / float(np.sum(p0))

        for t in range(1, n_ctx):
            log_pred = logsumexp(log_alpha[:, None] + log_a, axis=0)
            log_alpha = log_pred + log_b[t]
            log_c = float(logsumexp(log_alpha))
            if not np.isfinite(log_c):
                raise ModelConvergenceError(f"Forward filter encountered non-finite normalization at step {t}.")
            log_alpha = log_alpha - log_c
            step_lls[t] = log_c
            pt = np.exp(log_alpha)
            probs[t] = pt / float(np.sum(pt))

        rel_indices = [i - start_idx for i in idx_list]
        probs_slice = probs[rel_indices]
        indices_slice = np.argmax(probs_slice, axis=1).astype(np.int64)
        labels_slice = tuple(self._config.regime_labels[int(idx)] for idx in indices_slice)
        timestamps_slice = (
            X_context.index[idx_list] if isinstance(X_context.index, pd.DatetimeIndex) else None
        )
        oos_ll = float(np.sum(step_lls[rel_indices]))
        return FilteredRegimeResult(
            probabilities=probs_slice,
            regime_indices=indices_slice,
            regime_labels=labels_slice,
            log_likelihood=oos_ll,
            log_likelihood_per_obs=float(oos_ll / len(rel_indices)),
            timestamps=timestamps_slice,
        )

    def predict_regime(self, X: pd.DataFrame) -> np.ndarray:
        """Return strictly causal MAP regime indices for ``X``."""
        return self.filter_probabilities(X).regime_indices

    def save_to_registry(
        self,
        registry: ModelRegistry,
        *,
        model_id: str,
        version: str,
        data_snapshot_hash: str,
        train_start_date: str,
        train_end_date: str,
    ) -> ModelManifest:
        """Persist fitted HMM parameters and scaler stats via numeric-only ``state_dict_npz``."""
        self._ensure_fitted()
        assert self._scaler_mean is not None
        assert self._scaler_scale is not None
        assert self._startprob is not None
        assert self._transmat is not None
        assert self._means is not None
        assert self._covars is not None
        assert self._summary is not None

        if not self._summary.converged or self._summary.convergence_status != "TOLERANCE_REACHED":
            raise ModelConvergenceError(
                f"Cannot persist unconverged HMM model (status={self._summary.convergence_status!r})."
            )

        payload: Dict[str, np.ndarray] = {
            "startprob_": self._startprob,
            "transmat_": self._transmat,
            "means_": self._means,
            "covars_": self._covars,
            "scaler_mean_": self._scaler_mean,
            "scaler_scale_": self._scaler_scale,
            "state_order_": np.asarray(self._summary.state_order, dtype=np.int64),
            "stationary_distribution_": self._summary.stationary_distribution,
            "state_occupancy_": np.asarray(self._summary.state_occupancy, dtype=np.float64),
            "unscaled_volatility_levels_": np.asarray(
                self._summary.unscaled_volatility_levels, dtype=np.float64
            ),
            "train_log_likelihood_": np.asarray(
                [self._summary.train_log_likelihood], dtype=np.float64
            ),
            "n_iter_": np.asarray([self._summary.n_iter], dtype=np.int64),
            "converged_": np.asarray([self._summary.converged], dtype=np.bool_),
            "convergence_status_utf8": np.frombuffer(
                self._summary.convergence_status.encode("utf-8"),
                dtype=np.uint8,
            ).copy(),
            "feature_names_utf8": np.frombuffer(
                json.dumps(list(self._config.observation_features)).encode("utf-8"),
                dtype=np.uint8,
            ).copy(),
            "regime_labels_utf8": np.frombuffer(
                json.dumps(list(self._config.regime_labels)).encode("utf-8"),
                dtype=np.uint8,
            ).copy(),
        }
        if self._summary.state_forward_volatilities is not None:
            payload["state_forward_volatilities_"] = np.asarray(
                self._summary.state_forward_volatilities, dtype=np.float64
            )
        if self._train_start_timestamp is not None:
            payload["train_start_timestamp_utf8"] = np.frombuffer(
                self._train_start_timestamp.isoformat().encode("utf-8"),
                dtype=np.uint8,
            ).copy()

        return registry.save_artifact(
            payload,
            model_id=model_id,
            version=version,
            stage="STAGE_4_HMM",
            artifact_format="state_dict_npz",
            hyperparameters=self._config.to_dict(),
            random_seed=self._config.random_seed,
            data_snapshot_hash=data_snapshot_hash,
            train_start_date=train_start_date,
            train_end_date=train_end_date,
        )

    @classmethod
    def load_from_registry(
        cls,
        registry: ModelRegistry,
        *,
        model_id: str,
        version: str,
        name: str = "gaussian_hmm",
    ) -> Tuple["GaussianHMMRegimeDetector", ModelManifest]:
        """Load and validate ``STAGE_4_HMM`` ``state_dict_npz`` artifact from ``ModelRegistry``."""
        loaded, manifest = registry.load_artifact(model_id, version)
        if manifest.stage != "STAGE_4_HMM":
            raise ArtifactIntegrityError(
                f"Expected stage 'STAGE_4_HMM', got {manifest.stage!r}."
            )
        if manifest.artifact_format != "state_dict_npz" or not isinstance(loaded, dict):
            raise ArtifactIntegrityError(
                f"Expected state_dict_npz dict artifact, got {manifest.artifact_format!r}."
            )
        if not isinstance(manifest.hyperparameters, dict):
            raise ArtifactIntegrityError("Manifest hyperparameters must be a dict.")

        hp = dict(manifest.hyperparameters)
        if isinstance(hp.get("observation_features"), list):
            hp["observation_features"] = tuple(str(c) for c in hp["observation_features"])
        try:
            cfg = HMMConfig(**hp)
        except (TypeError, ValueError, AIEngineException) as exc:
            raise ArtifactIntegrityError(f"Malformed HMM manifest hyperparameters: {exc}") from exc

        if isinstance(manifest.random_seed, bool) or manifest.random_seed != cfg.random_seed:
            raise ArtifactIntegrityError(
                f"Manifest random_seed ({manifest.random_seed!r}) mismatches HMMConfig.random_seed ({cfg.random_seed})."
            )
        if (
            not isinstance(manifest.train_start_date, str)
            or not manifest.train_start_date
            or not isinstance(manifest.train_end_date, str)
            or not manifest.train_end_date
        ):
            raise ArtifactIntegrityError("Manifest missing valid train_start_date/train_end_date.")
        try:
            start_d = date.fromisoformat(manifest.train_start_date)
            end_d = date.fromisoformat(manifest.train_end_date)
        except ValueError as exc:
            raise ArtifactIntegrityError(
                f"Manifest contains malformed ISO training dates: {manifest.train_start_date!r}..{manifest.train_end_date!r}."
            ) from exc
        if start_d > end_d:
            raise ArtifactIntegrityError(
                f"Manifest train_start_date ({start_d}) is after train_end_date ({end_d})."
            )

        required_keys = (
            "startprob_",
            "transmat_",
            "means_",
            "covars_",
            "scaler_mean_",
            "scaler_scale_",
            "state_order_",
            "stationary_distribution_",
            "state_occupancy_",
            "unscaled_volatility_levels_",
            "train_log_likelihood_",
            "n_iter_",
            "converged_",
            "convergence_status_utf8",
            "feature_names_utf8",
            "regime_labels_utf8",
        )
        for req_k in required_keys:
            if req_k not in loaded:
                raise ArtifactIntegrityError(f"HMM state_dict_npz missing required key {req_k!r}.")

        n_states = cfg.n_states
        n_features = len(cfg.observation_features)

        def _decode_utf8_bytes(key: str) -> str:
            arr = np.asarray(loaded[key])
            if arr.dtype != np.uint8 or arr.ndim != 1 or arr.size == 0:
                raise ArtifactIntegrityError(f"HMM state_dict_npz invalid UTF-8 byte array for {key!r}.")
            try:
                return bytes(arr.tolist()).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ArtifactIntegrityError(f"HMM state_dict_npz invalid UTF-8 encoding in {key!r}.") from exc

        status_str = _decode_utf8_bytes("convergence_status_utf8")
        if status_str not in ("TOLERANCE_REACHED", "MAX_ITERATIONS_REACHED", "FAILED"):
            raise ArtifactIntegrityError(
                f"HMM state_dict_npz invalid convergence_status_utf8 {status_str!r}."
            )
        convergence_status = cast(ConvergenceStatus, status_str)

        conv_arr = np.asarray(loaded["converged_"])
        if conv_arr.shape != (1,) or conv_arr.dtype.kind not in ("b", "i", "u"):
            raise ArtifactIntegrityError("HMM state_dict_npz invalid converged_ flag.")
        if conv_arr.dtype.kind in ("i", "u") and int(conv_arr[0]) not in (0, 1):
            raise ArtifactIntegrityError("HMM state_dict_npz converged_ integer flag must be 0 or 1.")
        converged_flag = bool(conv_arr[0])

        if converged_flag != (convergence_status == "TOLERANCE_REACHED"):
            raise ArtifactIntegrityError(
                f"HMM state_dict_npz converged={converged_flag} is inconsistent with "
                f"convergence_status={convergence_status!r}."
            )
        if not converged_flag or convergence_status != "TOLERANCE_REACHED":
            raise ModelConvergenceError(
                f"Refusing to load unconverged HMM artifact (status={convergence_status!r}, converged={converged_flag})."
            )

        startprob = np.asarray(loaded["startprob_"], dtype=np.float64)
        transmat = np.asarray(loaded["transmat_"], dtype=np.float64)
        means = np.asarray(loaded["means_"], dtype=np.float64)
        try:
            covars = _extract_covars_2d_or_3d(
                np.asarray(loaded["covars_"], dtype=np.float64),
                cfg.covariance_type,
                n_states,
                n_features,
            )
        except ModelConvergenceError as exc:
            raise ArtifactIntegrityError(f"HMM state_dict_npz invalid covars_: {exc}") from exc
        scaler_mean = np.asarray(loaded["scaler_mean_"], dtype=np.float64)
        scaler_scale = np.asarray(loaded["scaler_scale_"], dtype=np.float64)

        if (
            startprob.shape != (n_states,)
            or np.any(startprob < 0.0)
            or not np.allclose(np.sum(startprob), 1.0, atol=1e-6)
        ):
            raise ArtifactIntegrityError("HMM state_dict_npz invalid startprob_.")
        if (
            transmat.shape != (n_states, n_states)
            or np.any(transmat < 0.0)
            or not np.allclose(np.sum(transmat, axis=1), 1.0, atol=1e-6)
        ):
            raise ArtifactIntegrityError("HMM state_dict_npz invalid transmat_.")
        if means.shape != (n_states, n_features):
            raise ArtifactIntegrityError("HMM state_dict_npz invalid means_ shape.")
        if (
            scaler_mean.shape != (n_features,)
            or scaler_scale.shape != (n_features,)
            or np.any(scaler_scale <= 0.0)
        ):
            raise ArtifactIntegrityError("HMM state_dict_npz invalid scaler parameters.")

        try:
            decoded_feats_raw = json.loads(_decode_utf8_bytes("feature_names_utf8"))
            decoded_labels_raw = json.loads(_decode_utf8_bytes("regime_labels_utf8"))
        except json.JSONDecodeError as exc:
            raise ArtifactIntegrityError("HMM state_dict_npz contains malformed JSON metadata.") from exc
        if not isinstance(decoded_feats_raw, list) or not isinstance(decoded_labels_raw, list):
            raise ArtifactIntegrityError("HMM state_dict_npz metadata JSON must be lists.")
        decoded_feats = tuple(str(x) for x in decoded_feats_raw)
        decoded_labels = tuple(str(x) for x in decoded_labels_raw)
        if decoded_feats != cfg.observation_features:
            raise ArtifactIntegrityError("HMM state_dict_npz feature_names_utf8 mismatch.")
        if decoded_labels != cfg.regime_labels:
            raise ArtifactIntegrityError("HMM state_dict_npz regime_labels_utf8 mismatch.")

        state_order_arr = np.asarray(loaded["state_order_"])
        if state_order_arr.dtype.kind not in ("i", "u") or state_order_arr.shape != (n_states,):
            raise ArtifactIntegrityError("HMM state_dict_npz invalid state_order_.")
        state_order = tuple(int(v) for v in state_order_arr)
        if sorted(state_order) != list(range(n_states)):
            raise ArtifactIntegrityError(f"HMM state_dict_npz state_order_ is not a permutation: {state_order}.")

        stationary = np.asarray(loaded["stationary_distribution_"], dtype=np.float64)
        if (
            stationary.shape != (n_states,)
            or np.any(stationary < 0.0)
            or not np.allclose(np.sum(stationary), 1.0, atol=1e-6)
        ):
            raise ArtifactIntegrityError("HMM state_dict_npz invalid stationary_distribution_.")
        expected_stationary = _compute_stationary_distribution(transmat)
        if not np.allclose(stationary, expected_stationary, atol=1e-6):
            raise ArtifactIntegrityError("HMM state_dict_npz stationary_distribution_ inconsistent with transmat_.")

        occ_arr = np.asarray(loaded["state_occupancy_"], dtype=np.float64)
        if (
            occ_arr.shape != (n_states,)
            or np.any(occ_arr < cfg.min_state_occupancy - 1e-12)
            or not np.allclose(np.sum(occ_arr), 1.0, atol=1e-6)
        ):
            raise ArtifactIntegrityError("HMM state_dict_npz invalid state_occupancy_.")
        occupancy = tuple(float(v) for v in occ_arr)

        vol_arr = np.asarray(loaded["unscaled_volatility_levels_"], dtype=np.float64)
        if vol_arr.shape != (n_states,) or any(
            vol_arr[i] > vol_arr[i + 1] + 1e-12 for i in range(n_states - 1)
        ):
            raise ArtifactIntegrityError("HMM state_dict_npz invalid unscaled_volatility_levels_.")
        vol_levels = tuple(float(v) for v in vol_arr)

        ll_arr = np.asarray(loaded["train_log_likelihood_"], dtype=np.float64)
        if ll_arr.shape != (1,) or not np.isfinite(float(ll_arr[0])):
            raise ArtifactIntegrityError("HMM state_dict_npz invalid train_log_likelihood_.")
        train_ll = float(ll_arr[0])

        iter_arr = np.asarray(loaded["n_iter_"])
        if iter_arr.dtype.kind not in ("i", "u") or iter_arr.shape != (1,):
            raise ArtifactIntegrityError("HMM state_dict_npz invalid n_iter_.")
        n_iter = int(iter_arr[0])
        if n_iter < 1 or n_iter > cfg.n_iter:
            raise ArtifactIntegrityError(
                f"HMM state_dict_npz n_iter ({n_iter}) out of range [1, {cfg.n_iter}]."
            )

        state_fwd_vols: Optional[Tuple[float, ...]] = None
        if "state_forward_volatilities_" in loaded:
            sfv = np.asarray(loaded["state_forward_volatilities_"], dtype=np.float64)
            if sfv.shape != (n_states,) or np.any(sfv < 0.0):
                raise ArtifactIntegrityError("HMM state_dict_npz invalid state_forward_volatilities_.")
            state_fwd_vols = tuple(float(v) for v in sfv)

        train_start_ts: Optional[pd.Timestamp] = None
        if "train_start_timestamp_utf8" in loaded:
            ts_str = _decode_utf8_bytes("train_start_timestamp_utf8")
            try:
                parsed_ts = pd.Timestamp(ts_str)
            except Exception as exc:
                raise ArtifactIntegrityError(
                    f"HMM state_dict_npz malformed train_start_timestamp_utf8 {ts_str!r}."
                ) from exc
            if pd.isna(parsed_ts) or str(parsed_ts.date()) != manifest.train_start_date:
                raise ArtifactIntegrityError(
                    f"HMM state_dict_npz train_start_timestamp_utf8 ({ts_str!r}) mismatches "
                    f"manifest.train_start_date ({manifest.train_start_date!r})."
                )
            train_start_ts = parsed_ts

        durations = tuple(
            float(1.0 / (1.0 - transmat[k, k])) if transmat[k, k] < 1.0 - 1e-12 else float("inf")
            for k in range(n_states)
        )

        instance = cls(config=cfg, name=name)
        instance._scaler_mean = scaler_mean
        instance._scaler_scale = scaler_scale
        instance._startprob = startprob
        instance._transmat = transmat
        instance._means = means
        instance._covars = covars
        instance._train_start_timestamp = train_start_ts
        instance._summary = HMMTrainingSummary(
            n_states=n_states,
            observation_features=cfg.observation_features,
            regime_labels=cfg.regime_labels,
            state_order=state_order,
            transmat=transmat,
            startprob=startprob,
            stationary_distribution=stationary,
            expected_durations=durations,
            state_occupancy=occupancy,
            unscaled_volatility_levels=vol_levels,
            train_log_likelihood=train_ll,
            n_iter=n_iter,
            converged=converged_flag,
            convergence_status=convergence_status,
            state_forward_volatilities=state_fwd_vols,
        )
        return instance, manifest


class HMMImpliedVolatilityForecaster(BaselinePredictor):
    """Derived training-calibrated regime-implied forward volatility forecaster.

    Note: This produces a **derived** conditional expectation
    ``sum_k P(S_t = k | y_{1:t}) * E_train[y_fwd | S = k]``, NOT a native HMM point forecast.
    """

    def __init__(
        self,
        config: Optional[HMMConfig] = None,
        *,
        name: str = "hmm_implied_vol",
    ) -> None:
        self._detector = GaussianHMMRegimeDetector(config=config, name=name)
        self._name = name

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def detector(self) -> GaussianHMMRegimeDetector:
        return self._detector

    def fit(
        self, X_train: pd.DataFrame, y_train: pd.Series
    ) -> "HMMImpliedVolatilityForecaster":
        self._detector.fit(X_train, y_train=y_train)
        return self

    def predict_with_context(
        self,
        X_context: pd.DataFrame,
        test_indices: Sequence[int],
    ) -> np.ndarray:
        summary = self._detector.training_summary
        if summary.state_forward_volatilities is None:
            raise AIEngineException(
                "HMMImpliedVolatilityForecaster: state_forward_volatilities not calibrated; pass y_train to fit()."
            )
        res = self._detector.filter_with_context(X_context, test_indices)
        state_vols = np.asarray(summary.state_forward_volatilities, dtype=np.float64)
        return np.asarray(res.probabilities @ state_vols, dtype=np.float64).ravel()

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        summary = self._detector.training_summary
        if summary.state_forward_volatilities is None:
            raise AIEngineException(
                "HMMImpliedVolatilityForecaster: state_forward_volatilities not calibrated."
            )
        res = self._detector.filter_probabilities(X_test)
        state_vols = np.asarray(summary.state_forward_volatilities, dtype=np.float64)
        return np.asarray(res.probabilities @ state_vols, dtype=np.float64).ravel()


def evaluate_regime_walk_forward(
    asset_prices: Union[pd.Series, pd.DataFrame],
    *,
    benchmark_prices: Optional[Union[pd.Series, pd.DataFrame]] = None,
    volumes: Optional[Union[pd.Series, pd.DataFrame]] = None,
    config: Optional[HMMConfig] = None,
    horizon_days: int = 21,
    train_size: int = 252,
    test_size: int = 63,
    step_size: Optional[int] = None,
    mode: SplitMode = "expanding",
    high_vol_quantile: float = 0.75,
) -> RegimeEvaluationReport:
    """Run chronological walk-forward evaluation of ``GaussianHMMRegimeDetector``."""
    if (
        isinstance(high_vol_quantile, bool)
        or not np.isfinite(float(high_vol_quantile))
        or not (0.5 <= float(high_vol_quantile) < 1.0)
    ):
        raise AIEngineException("high_vol_quantile must be in [0.5, 1.0).")

    cfg = config or HMMConfig()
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

    fold_diags: List[RegimeFoldDiagnostics] = []
    pooled_probs_list: List[np.ndarray] = []
    pooled_states_list: List[np.ndarray] = []
    pooled_y_list: List[np.ndarray] = []
    total_ll = 0.0
    total_samples = 0

    for fold in splitter.split(X, y):
        tr_idx = fold.train_indices.tolist()
        te_idx = fold.test_indices.tolist()

        detector = GaussianHMMRegimeDetector(config=cfg).fit(
            X.iloc[tr_idx], y_train=y.iloc[tr_idx]
        )
        # Propagate causal filtered belief from fold's training start through purge and test features only
        X_ctx = X.iloc[: te_idx[-1] + 1]
        oos_res = detector.filter_with_context(
            X_ctx, te_idx, context_start_index=tr_idx[0]
        )
        y_test = np.asarray(y.iloc[te_idx], dtype=np.float64)

        probs = oos_res.probabilities
        states = oos_res.regime_indices
        high_state = cfg.n_states - 1
        high_probs = probs[:, high_state]

        low_mask = states == 0
        high_mask = states == high_state
        low_fwd = float(np.mean(y_test[low_mask])) if np.any(low_mask) else float("nan")
        high_fwd = float(np.mean(y_test[high_mask])) if np.any(high_mask) else float("nan")
        vol_sep = (
            float(high_fwd - low_fwd)
            if np.isfinite(low_fwd) and np.isfinite(high_fwd)
            else float("nan")
        )

        # Ex-post classification threshold computed strictly on OOS targets for evaluation only
        ex_post_thresh = float(np.quantile(y_test, high_vol_quantile))
        y_bin = (y_test >= ex_post_thresh).astype(np.int64)
        auroc = (
            float(roc_auc_score(y_bin, high_probs))
            if len(np.unique(y_bin)) == 2
            else float("nan")
        )
        brier = float(brier_score_loss(y_bin, np.clip(high_probs, 0.0, 1.0)))

        switches = int(np.sum(states[1:] != states[:-1])) if len(states) > 1 else 0
        switch_rate = float(100.0 * switches / max(1, len(states) - 1))
        mean_pers = float(np.mean(np.diag(detector.training_summary.transmat)))
        occ = tuple(float(np.mean(states == k)) for k in range(cfg.n_states))

        fold_diags.append(
            RegimeFoldDiagnostics(
                fold_id=fold.fold_id,
                n_samples=len(te_idx),
                test_start_date=str(fold.test_start_date.date()),
                test_end_date=str(fold.test_end_date.date()),
                oos_log_likelihood_per_obs=oos_res.log_likelihood_per_obs,
                low_vol_mean_fwd_vol=low_fwd,
                high_vol_mean_fwd_vol=high_fwd,
                volatility_separation=vol_sep,
                high_vol_auroc=auroc,
                high_vol_brier=brier,
                switch_rate_per_100=switch_rate,
                mean_persistence=mean_pers,
                state_occupancy=occ,
            )
        )
        pooled_probs_list.append(probs)
        pooled_states_list.append(states)
        pooled_y_list.append(y_test)
        total_ll += oos_res.log_likelihood
        total_samples += len(te_idx)

    if not fold_diags:
        raise InsufficientDataError(
            "evaluate_regime_walk_forward: no folds generated; increase history or reduce train/test sizes."
        )

    pooled_probs = np.vstack(pooled_probs_list)
    pooled_states = np.concatenate(pooled_states_list)
    pooled_y = np.concatenate(pooled_y_list)
    high_state = cfg.n_states - 1
    pooled_high_probs = pooled_probs[:, high_state]

    low_mask_all = pooled_states == 0
    high_mask_all = pooled_states == high_state
    pooled_low_fwd = float(np.mean(pooled_y[low_mask_all])) if np.any(low_mask_all) else float("nan")
    pooled_high_fwd = float(np.mean(pooled_y[high_mask_all])) if np.any(high_mask_all) else float("nan")
    pooled_sep = (
        float(pooled_high_fwd - pooled_low_fwd)
        if np.isfinite(pooled_low_fwd) and np.isfinite(pooled_high_fwd)
        else float("nan")
    )

    ex_post_thresh_all = float(np.quantile(pooled_y, high_vol_quantile))
    y_bin_all = (pooled_y >= ex_post_thresh_all).astype(np.int64)
    pooled_auroc = (
        float(roc_auc_score(y_bin_all, pooled_high_probs))
        if len(np.unique(y_bin_all)) == 2
        else float("nan")
    )
    pooled_brier = float(brier_score_loss(y_bin_all, np.clip(pooled_high_probs, 0.0, 1.0)))

    total_switches = int(np.sum(pooled_states[1:] != pooled_states[:-1])) if len(pooled_states) > 1 else 0
    pooled_switch_rate = float(100.0 * total_switches / max(1, len(pooled_states) - 1))
    pooled_pers = float(np.mean([fd.mean_persistence for fd in fold_diags]))
    pooled_occ = tuple(float(np.mean(pooled_states == k)) for k in range(cfg.n_states))

    return RegimeEvaluationReport(
        n_states=cfg.n_states,
        n_folds=len(fold_diags),
        total_oos_samples=total_samples,
        pooled_log_likelihood_per_obs=float(total_ll / total_samples),
        low_vol_mean_fwd_vol=pooled_low_fwd,
        high_vol_mean_fwd_vol=pooled_high_fwd,
        volatility_separation=pooled_sep,
        high_vol_auroc=pooled_auroc,
        high_vol_brier=pooled_brier,
        switch_rate_per_100=pooled_switch_rate,
        mean_persistence=pooled_pers,
        pooled_state_occupancy=pooled_occ,
        fold_diagnostics=tuple(fold_diags),
    )

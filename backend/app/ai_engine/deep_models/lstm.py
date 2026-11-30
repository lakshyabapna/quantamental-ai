"""Quantamental AI - Stage 3 PyTorch LSTM Volatility Forecaster (Module B, Step 3.3).

Implements a compact, deterministic PyTorch LSTM sequence model for forward
21-trading-day annualized RMS realized volatility forecasting:
    - Option B early stopping & refit:
        1. Chronological inner split inside outer ``X_train`` with
           ``inner_purge_gap >= horizon_days`` between ``inner_train`` and ``inner_val``.
        2. Inner ``StandardScaler`` fitted strictly on ``inner_train`` to select
           ``best_epoch`` on ``inner_val`` (feature-only causal sequences, no purge-target access).
        3. Fresh ``StandardScaler`` fitted on complete outer ``X_train`` and fresh
           ``VolatilityLSTMNet`` refitted on complete outer ``(X_train, y_train)``
           for exactly ``best_epoch`` epochs.
    - Scoped deterministic RNG and ``torch.use_deterministic_algorithms`` (restores
      prior global PyTorch state on exit).
    - ``predict_with_context(X_context, test_indices)`` for causal OOS test evaluation
      with exact OOS date/target parity against Stages 3.1 and 3.2.
    - Safe ``ModelRegistry`` persistence via ``state_dict_npz`` (``allow_pickle=False``).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import math
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from app.ai_engine.baselines import BaselinePredictor
from app.ai_engine.registry import ModelManifest, ModelRegistry
from app.core.exceptions import (
    AIEngineException,
    DataLeakageError,
    InsufficientDataError,
    ModelConvergenceError,
)


@dataclass(frozen=True)
class LSTMConfig:
    """Validated hyperparameter configuration for ``LSTMVolatilityForecaster``."""

    sequence_length: int = 20
    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 60
    patience: int = 10
    min_delta: float = 1e-6
    grad_clip_norm: float = 1.0
    horizon_days: int = 21
    purge_gap: Optional[int] = None
    val_fraction: float = 0.20
    min_inner_train: int = 60
    min_inner_val: int = 20
    random_seed: int = 42
    device: str = "cpu"

    def __post_init__(self) -> None:
        for name, val, min_v in (
            ("sequence_length", self.sequence_length, 2),
            ("hidden_size", self.hidden_size, 2),
            ("num_layers", self.num_layers, 1),
            ("batch_size", self.batch_size, 1),
            ("max_epochs", self.max_epochs, 1),
            ("patience", self.patience, 1),
            ("horizon_days", self.horizon_days, 1),
            ("min_inner_train", self.min_inner_train, 10),
            ("min_inner_val", self.min_inner_val, 5),
            ("random_seed", self.random_seed, 0),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < min_v:
                raise AIEngineException(
                    f"LSTMConfig: {name} must be an integer >= {min_v}, got {val!r}."
                )

        resolved_purge = self.horizon_days if self.purge_gap is None else self.purge_gap
        if isinstance(resolved_purge, bool) or not isinstance(resolved_purge, int):
            raise AIEngineException(f"LSTMConfig: purge_gap must be an integer, got {resolved_purge!r}.")
        if resolved_purge < self.horizon_days:
            raise DataLeakageError(
                f"LSTMConfig: purge_gap ({resolved_purge}) must be >= horizon_days ({self.horizon_days})."
            )

        for flt_name, flt_val in (
            ("dropout", self.dropout),
            ("learning_rate", self.learning_rate),
            ("weight_decay", self.weight_decay),
            ("min_delta", self.min_delta),
            ("grad_clip_norm", self.grad_clip_norm),
            ("val_fraction", self.val_fraction),
        ):
            if (
                isinstance(flt_val, bool)
                or not isinstance(flt_val, (int, float))
                or not np.isfinite(float(flt_val))
            ):
                raise AIEngineException(
                    f"LSTMConfig: {flt_name} must be a finite numeric value, got {flt_val!r}."
                )

        if not (0.0 <= float(self.dropout) < 1.0):
            raise AIEngineException(f"LSTMConfig: dropout must be in [0, 1), got {self.dropout!r}.")
        if float(self.learning_rate) <= 0.0:
            raise AIEngineException(
                f"LSTMConfig: learning_rate must be > 0, got {self.learning_rate!r}."
            )
        if float(self.weight_decay) < 0.0 or float(self.min_delta) < 0.0:
            raise AIEngineException("LSTMConfig: weight_decay and min_delta must be >= 0.")
        if float(self.grad_clip_norm) <= 0.0:
            raise AIEngineException(
                f"LSTMConfig: grad_clip_norm must be > 0, got {self.grad_clip_norm!r}."
            )
        if not (0.05 <= float(self.val_fraction) <= 0.5):
            raise AIEngineException(
                f"LSTMConfig: val_fraction must be in [0.05, 0.5], got {self.val_fraction!r}."
            )
        if self.device != "cpu":
            raise AIEngineException(
                f"LSTMConfig: only deterministic 'cpu' device is supported, got {self.device!r}."
            )

    @property
    def resolved_purge_gap(self) -> int:
        return self.horizon_days if self.purge_gap is None else self.purge_gap

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LSTMTrainingHistory:
    """Convergence diagnostics recorded during inner early stopping and final refit."""

    inner_train_losses: Tuple[float, ...]
    inner_val_losses: Tuple[float, ...]
    best_epoch: int
    best_val_loss: float
    final_refit_losses: Tuple[float, ...]
    max_pre_clip_grad_norm: float
    max_post_clip_grad_norm: float
    grad_clip_norm: float
    converged: bool

    @property
    def max_grad_norm(self) -> float:
        """Backward-compatible alias for ``max_pre_clip_grad_norm``."""
        return self.max_pre_clip_grad_norm


class VolatilityLSTMNet(nn.Module):
    """Compact PyTorch LSTM sequence network for scalar volatility regression."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        inter_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=inter_dropout,
        )
        self.head_dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        return self.head(self.head_dropout(last_hidden)).squeeze(-1)


@contextmanager
def _scoped_deterministic(seed: int) -> Iterator[None]:
    """Temporarily enforce deterministic CPU PyTorch execution and restore prior state."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_rng = torch.get_rng_state()
    try:
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(prev_det)
        torch.set_rng_state(prev_rng)


def _validate_df(
    X: pd.DataFrame,
    caller: str,
    expected_columns: Optional[Tuple[str, ...]] = None,
) -> Tuple[str, ...]:
    if not isinstance(X, pd.DataFrame):
        raise AIEngineException(f"{caller}: expected pd.DataFrame, got {type(X).__name__}.")
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise AIEngineException(f"{caller}: X must be non-empty 2-D DataFrame, got {X.shape}.")
    cols = tuple(str(c) for c in X.columns)
    if expected_columns is not None and cols != expected_columns:
        raise AIEngineException(
            f"{caller}: feature columns {cols} do not match expected {expected_columns}."
        )
    if isinstance(X.index, pd.DatetimeIndex):
        if X.index.hasnans:
            raise AIEngineException(f"{caller}: X index contains NaT timestamps.")
        if X.index.has_duplicates or not X.index.is_monotonic_increasing:
            raise DataLeakageError(
                f"{caller}: X DatetimeIndex must be strictly increasing without duplicates."
            )
    arr = np.asarray(X, dtype=np.float64)
    if np.any(~np.isfinite(arr)):
        raise AIEngineException(f"{caller}: X contains NaN or Inf values.")
    return cols


def _build_sequences_for_indices(
    X_scaled: np.ndarray,
    target_indices: Sequence[int],
    sequence_length: int,
) -> np.ndarray:
    """Build causal 3-D sequences [N, seq_len, F] ending at each index in ``target_indices``."""
    seqs = [
        X_scaled[idx - sequence_length + 1 : idx + 1]
        for idx in target_indices
    ]
    return np.asarray(seqs, dtype=np.float32)


def _train_fixed_epochs(
    *,
    X_seq: np.ndarray,
    y_seq: np.ndarray,
    n_features: int,
    config: LSTMConfig,
    epochs: int,
    X_val_seq: Optional[np.ndarray] = None,
    y_val_seq: Optional[np.ndarray] = None,
    early_stop: bool = False,
) -> Tuple[VolatilityLSTMNet, List[float], List[float], int, float, float, float]:
    """Train a fresh ``VolatilityLSTMNet`` deterministically on CPU."""
    net = VolatilityLSTMNet(
        input_size=n_features,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        dropout=config.dropout,
    )
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    ds = TensorDataset(
        torch.from_numpy(X_seq),
        torch.from_numpy(y_seq.astype(np.float32)),
    )
    gen = torch.Generator()
    gen.manual_seed(config.random_seed)
    loader = DataLoader(ds, batch_size=config.batch_size, shuffle=True, generator=gen)

    train_losses: List[float] = []
    val_losses: List[float] = []
    best_epoch = 1
    best_val_loss = float("inf")
    patience_counter = 0
    max_pre_clip_grad_norm = 0.0
    max_post_clip_grad_norm = 0.0

    for epoch in range(1, epochs + 1):
        net.train()
        batch_loss_sum = 0.0
        n_items = 0
        for bx, by in loader:
            optimizer.zero_grad()
            preds = net(bx)
            loss = criterion(preds, by)
            if not torch.isfinite(loss):
                raise ModelConvergenceError(
                    f"LSTM training produced non-finite loss at epoch {epoch}."
                )
            loss.backward()
            pre_clip_grad_norm = float(
                nn.utils.clip_grad_norm_(net.parameters(), max_norm=config.grad_clip_norm)
            )
            if not np.isfinite(pre_clip_grad_norm):
                raise ModelConvergenceError(
                    f"LSTM pre-clipping gradient norm became non-finite at epoch {epoch}."
                )
            post_clip_grad_norm = float(
                math.sqrt(
                    sum(
                        float(p.grad.detach().pow(2).sum().item())
                        for p in net.parameters()
                        if p.grad is not None
                    )
                )
            )
            if not np.isfinite(post_clip_grad_norm):
                raise ModelConvergenceError(
                    f"LSTM post-clipping gradient norm became non-finite at epoch {epoch}."
                )
            max_pre_clip_grad_norm = max(max_pre_clip_grad_norm, pre_clip_grad_norm)
            max_post_clip_grad_norm = max(max_post_clip_grad_norm, post_clip_grad_norm)
            optimizer.step()
            batch_loss_sum += float(loss.item()) * len(by)
            n_items += len(by)

        epoch_train_loss = batch_loss_sum / max(1, n_items)
        train_losses.append(epoch_train_loss)

        if X_val_seq is not None and y_val_seq is not None:
            net.eval()
            with torch.no_grad():
                vx = torch.from_numpy(X_val_seq)
                vy = torch.from_numpy(y_val_seq.astype(np.float32))
                vloss = float(criterion(net(vx), vy).item())
            if not np.isfinite(vloss):
                raise ModelConvergenceError(
                    f"LSTM validation produced non-finite loss at epoch {epoch}."
                )
            val_losses.append(vloss)
            if vloss < best_val_loss - config.min_delta:
                best_val_loss = vloss
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1
                if early_stop and patience_counter >= config.patience:
                    break

    return (
        net,
        train_losses,
        val_losses,
        best_epoch,
        best_val_loss,
        max_pre_clip_grad_norm,
        max_post_clip_grad_norm,
    )


class LSTMVolatilityForecaster(BaselinePredictor):
    """PyTorch LSTM volatility forecaster using Option B early stopping + full outer refit."""

    def __init__(
        self,
        config: Optional[LSTMConfig] = None,
        *,
        name: str = "lstm_vol",
    ) -> None:
        self._config = config or LSTMConfig()
        self._name = name
        self._net: Optional[VolatilityLSTMNet] = None
        self._scaler_mean: Optional[np.ndarray] = None
        self._scaler_scale: Optional[np.ndarray] = None
        self._feature_names: Optional[Tuple[str, ...]] = None
        self._history: Optional[LSTMTrainingHistory] = None

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def config(self) -> LSTMConfig:
        return self._config

    @property
    def training_history(self) -> LSTMTrainingHistory:
        if self._history is None:
            raise AIEngineException("LSTMVolatilityForecaster: model is not fitted.")
        return self._history

    @property
    def feature_names(self) -> Tuple[str, ...]:
        if self._feature_names is None:
            raise AIEngineException("LSTMVolatilityForecaster: model is not fitted.")
        return self._feature_names

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "LSTMVolatilityForecaster":
        """Select ``best_epoch`` via inner purged validation, then refit on full ``X_train``."""
        cols = _validate_df(X_train, "LSTMVolatilityForecaster.fit")
        if not isinstance(y_train, pd.Series):
            raise AIEngineException(
                f"LSTMVolatilityForecaster.fit: y_train must be pd.Series, got {type(y_train).__name__}."
            )
        if len(y_train) != len(X_train) or not X_train.index.equals(y_train.index):
            raise DataLeakageError(
                "LSTMVolatilityForecaster.fit: X_train and y_train indices must match exactly."
            )
        y_arr = np.asarray(y_train, dtype=np.float64)
        if y_arr.ndim != 1 or np.any(~np.isfinite(y_arr)):
            raise AIEngineException("LSTMVolatilityForecaster.fit: y_train has non-finite values.")

        cfg = self._config
        seq_len = cfg.sequence_length
        purge_gap = cfg.resolved_purge_gap
        n_total = len(X_train)
        n_val = max(cfg.min_inner_val, int(round(n_total * cfg.val_fraction)))
        n_inner_train = n_total - purge_gap - n_val
        if n_inner_train < max(cfg.min_inner_train, seq_len + 10):
            raise InsufficientDataError(
                f"Insufficient training rows ({n_total}) for LSTM sequence_length={seq_len} "
                f"and inner purged split (need >= {max(cfg.min_inner_train, seq_len + 10) + purge_gap + cfg.min_inner_val})."
            )

        X_raw = np.asarray(X_train, dtype=np.float64)

        with _scoped_deterministic(cfg.random_seed):
            # Step 1: Inner purged split — fit inner_scaler strictly on inner_train
            inner_scaler = StandardScaler()
            inner_scaler.fit(X_raw[:n_inner_train])
            X_inner_scaled = inner_scaler.transform(X_raw)

            inner_train_idx = list(range(seq_len - 1, n_inner_train))
            inner_val_start = n_inner_train + purge_gap
            inner_val_idx = list(range(inner_val_start, n_total))

            X_in_tr_seq = _build_sequences_for_indices(X_inner_scaled, inner_train_idx, seq_len)
            y_in_tr_seq = y_arr[inner_train_idx]
            X_in_va_seq = _build_sequences_for_indices(X_inner_scaled, inner_val_idx, seq_len)
            y_in_va_seq = y_arr[inner_val_idx]

            _, in_tr_losses, in_va_losses, best_epoch, best_val_loss, pre_g_1, post_g_1 = (
                _train_fixed_epochs(
                    X_seq=X_in_tr_seq,
                    y_seq=y_in_tr_seq,
                    n_features=len(cols),
                    config=cfg,
                    epochs=cfg.max_epochs,
                    X_val_seq=X_in_va_seq,
                    y_val_seq=y_in_va_seq,
                    early_stop=True,
                )
            )

            # Step 2 (Option B): Fit fresh StandardScaler on full outer X_train and
            # refit a fresh VolatilityLSTMNet on full outer (X_train, y_train) for best_epoch.
            final_scaler = StandardScaler()
            X_full_scaled = np.asarray(final_scaler.fit_transform(X_raw), dtype=np.float64)
            full_train_idx = list(range(seq_len - 1, n_total))
            X_full_seq = _build_sequences_for_indices(X_full_scaled, full_train_idx, seq_len)
            y_full_seq = y_arr[full_train_idx]

            final_net, refit_losses, _, _, _, pre_g_2, post_g_2 = _train_fixed_epochs(
                X_seq=X_full_seq,
                y_seq=y_full_seq,
                n_features=len(cols),
                config=cfg,
                epochs=best_epoch,
                early_stop=False,
            )

        self._net = final_net
        self._scaler_mean = np.asarray(final_scaler.mean_, dtype=np.float64)
        self._scaler_scale = np.asarray(final_scaler.scale_, dtype=np.float64)
        self._feature_names = cols
        self._history = LSTMTrainingHistory(
            inner_train_losses=tuple(in_tr_losses),
            inner_val_losses=tuple(in_va_losses),
            best_epoch=best_epoch,
            best_val_loss=float(best_val_loss),
            final_refit_losses=tuple(refit_losses),
            max_pre_clip_grad_norm=float(max(pre_g_1, pre_g_2)),
            max_post_clip_grad_norm=float(max(post_g_1, post_g_2)),
            grad_clip_norm=float(cfg.grad_clip_norm),
            converged=bool(np.isfinite(best_val_loss) and np.isfinite(refit_losses[-1])),
        )
        return self

    def predict_with_context(
        self,
        X_context: pd.DataFrame,
        test_indices: Sequence[int],
    ) -> np.ndarray:
        """Predict raw volatility for ``test_indices`` using causal feature-only ``X_context``."""
        if (
            self._net is None
            or self._scaler_mean is None
            or self._scaler_scale is None
            or self._feature_names is None
        ):
            raise AIEngineException("LSTMVolatilityForecaster: call fit() before predict_with_context().")
        _validate_df(
            X_context, "LSTMVolatilityForecaster.predict_with_context", expected_columns=self._feature_names
        )
        idx_list = [int(i) for i in test_indices]
        if not idx_list:
            raise AIEngineException("LSTMVolatilityForecaster.predict_with_context: test_indices is empty.")
        seq_len = self._config.sequence_length
        if min(idx_list) < seq_len - 1 or max(idx_list) >= len(X_context):
            raise InsufficientDataError(
                f"test_indices [{min(idx_list)}..{max(idx_list)}] out of bounds for "
                f"sequence_length={seq_len} and len(X_context)={len(X_context)}."
            )

        X_scaled = (np.asarray(X_context, dtype=np.float64) - self._scaler_mean) / self._scaler_scale
        X_seq = _build_sequences_for_indices(X_scaled, idx_list, seq_len)

        self._net.eval()
        with torch.no_grad():
            preds = self._net(torch.from_numpy(X_seq)).detach().cpu().numpy()
        return np.asarray(preds, dtype=np.float64).ravel()

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """Predict raw volatility on standalone ``X_test`` (requires ``len(X_test) >= sequence_length``)."""
        if self._net is None or self._scaler_mean is None or self._feature_names is None:
            raise AIEngineException("LSTMVolatilityForecaster: call fit() before predict().")
        _validate_df(
            X_test, "LSTMVolatilityForecaster.predict", expected_columns=self._feature_names
        )
        seq_len = self._config.sequence_length
        if len(X_test) < seq_len:
            raise InsufficientDataError(
                f"LSTMVolatilityForecaster.predict requires at least sequence_length={seq_len} rows, "
                f"got {len(X_test)}. Use predict_with_context() for shorter slices with causal prefix."
            )
        valid_indices = list(range(seq_len - 1, len(X_test)))
        return self.predict_with_context(X_test, valid_indices)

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
        """Persist weights and scaler stats via ``state_dict_npz`` (``allow_pickle=False``)."""
        if (
            self._net is None
            or self._scaler_mean is None
            or self._scaler_scale is None
            or self._feature_names is None
        ):
            raise AIEngineException("LSTMVolatilityForecaster: cannot save unfitted model.")

        payload: Dict[str, np.ndarray] = {
            f"net.{k}": v.detach().cpu().numpy() for k, v in self._net.state_dict().items()
        }
        payload["scaler_mean_"] = self._scaler_mean
        payload["scaler_scale_"] = self._scaler_scale
        encoded_names = json.dumps(list(self._feature_names)).encode("utf-8")
        payload["feature_names_utf8"] = np.frombuffer(encoded_names, dtype=np.uint8).copy()

        return registry.save_artifact(
            payload,
            model_id=model_id,
            version=version,
            stage="STAGE_3_LSTM",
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
        name: str = "lstm_vol",
    ) -> Tuple["LSTMVolatilityForecaster", ModelManifest]:
        """Load and verify ``state_dict_npz`` artifact from ``ModelRegistry``."""
        loaded, manifest = registry.load_artifact(model_id, version)
        if manifest.artifact_format != "state_dict_npz" or not isinstance(loaded, dict):
            raise AIEngineException(
                f"Expected state_dict_npz dict artifact, got {manifest.artifact_format!r}."
            )

        cfg = LSTMConfig(**manifest.hyperparameters)
        if "feature_names_utf8" not in loaded or "scaler_mean_" not in loaded or "scaler_scale_" not in loaded:
            raise AIEngineException(
                "LSTM state_dict_npz artifact is missing required scaler or feature_names_utf8 arrays."
            )
        raw_names_bytes = bytes(np.asarray(loaded["feature_names_utf8"], dtype=np.uint8).tolist())
        decoded_names = json.loads(raw_names_bytes.decode("utf-8"))
        if not isinstance(decoded_names, list) or not decoded_names:
            raise AIEngineException("LSTM state_dict_npz feature_names_utf8 must decode to a non-empty list.")
        feature_names = tuple(str(x) for x in decoded_names)

        scaler_mean = np.asarray(loaded["scaler_mean_"], dtype=np.float64)
        scaler_scale = np.asarray(loaded["scaler_scale_"], dtype=np.float64)
        expected_shape = (len(feature_names),)
        if scaler_mean.shape != expected_shape or scaler_scale.shape != expected_shape:
            raise AIEngineException(
                f"LSTM scaler shape mismatch: expected {expected_shape}, got mean={scaler_mean.shape}, scale={scaler_scale.shape}."
            )
        if not np.all(np.isfinite(scaler_mean)) or not np.all(np.isfinite(scaler_scale)) or np.any(scaler_scale <= 0.0):
            raise AIEngineException("LSTM scaler parameters must be finite with strictly positive scale.")

        net = VolatilityLSTMNet(
            input_size=len(feature_names),
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
        )
        expected_state = net.state_dict()
        state_dict: Dict[str, torch.Tensor] = {}
        for param_name, expected_tensor in expected_state.items():
            key = f"net.{param_name}"
            if key not in loaded:
                raise AIEngineException(f"LSTM state_dict_npz missing weight array {key!r}.")
            arr = np.asarray(loaded[key])
            if arr.shape != tuple(expected_tensor.shape):
                raise AIEngineException(
                    f"LSTM weight {key!r} shape mismatch: expected {tuple(expected_tensor.shape)}, got {arr.shape}."
                )
            if not np.all(np.isfinite(arr)):
                raise AIEngineException(f"LSTM weight {key!r} contains non-finite values.")
            state_dict[param_name] = torch.from_numpy(arr)

        net.load_state_dict(state_dict)
        net.eval()

        instance = cls(config=cfg, name=name)
        instance._net = net
        instance._scaler_mean = scaler_mean
        instance._scaler_scale = scaler_scale
        instance._feature_names = feature_names
        return instance, manifest

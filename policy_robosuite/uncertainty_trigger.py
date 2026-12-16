"""Uncertainty / progress-stall trigger for VLA takeover.

Two signals are combined:

1. **Flow-matching sample variance** (``sigma``): draw ``M`` action chunks
   from the same observation with different initial noise, then compute the
   population standard deviation over samples for the first ``K`` steps.
   ``sigma_pos`` / ``sigma_ori`` / ``sigma_gripper`` are computed in physical
   action units (metres / radians / gripper command); ``sigma_6d`` averages
   the pose dimensions (excluding the gripper).
2. **Progress stall**: no improvement greater than ``stall_min_progress_m``
   for ``stall_window`` consecutive steps.  ``progress`` is higher-is-better:
   pre-grasp use ``-distance_to_object``, post-grasp use ``cube_z - table_z``.

The module is import-light (torch + numpy only at top level) so CPU tests can
cover the math without robosuite or a checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

SIGMA_METRICS = ("sigma_6d", "sigma_pos", "sigma_ori", "sigma_all")


def _sha256_seed(*parts: int) -> int:
    payload = ":".join(str(int(p)) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


@dataclass(frozen=True)
class TriggerConfig:
    num_samples: int = 4
    action_horizon: int = 8
    sigma_metric: str = "sigma_6d"
    tau_sigma: Optional[float] = None
    stall_window: int = 40
    stall_min_progress_m: float = 0.01
    use_stall: bool = True
    warmup_steps: int = 10
    cooldown_steps: int = 20

    def __post_init__(self) -> None:
        if self.num_samples < 2:
            raise ValueError("num_samples must be >= 2")
        if self.action_horizon < 1:
            raise ValueError("action_horizon must be >= 1")
        if self.sigma_metric not in SIGMA_METRICS:
            raise ValueError(
                f"sigma_metric must be one of {SIGMA_METRICS}, got {self.sigma_metric}"
            )
        if self.stall_window < 1:
            raise ValueError("stall_window must be >= 1")
        if self.tau_sigma is not None and (
            not math.isfinite(self.tau_sigma) or self.tau_sigma < 0
        ):
            raise ValueError("tau_sigma must be finite and >= 0")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TriggerConfig":
        allowed = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in allowed})


@dataclass(frozen=True)
class SigmaStats:
    sigma_pos: float
    sigma_ori: float
    sigma_grip: float
    sigma_6d: float
    sigma_all: float
    num_samples: int
    horizon: int

    def metric(self, name: str) -> float:
        if name not in SIGMA_METRICS:
            raise ValueError(f"unknown sigma metric {name!r}")
        return float(getattr(self, name))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProbeSamples:
    normalized: np.ndarray  # [M, chunk, act_dim]
    physical: np.ndarray  # [M, chunk, act_dim]
    seed: int


@dataclass(frozen=True)
class TriggerDecision:
    triggered: bool
    reason: str
    sigma: Optional[float]
    stall: bool
    suppressed: bool
    tau: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def make_probe_noise(
    num_samples: int,
    chunk_size: int,
    max_action_dim: int,
    seed: int,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic Gaussian noise for the flow-matching sampler.

    Noise is drawn on CPU with a local generator so it is reproducible across
    GPU types; the caller moves it to the target device.
    """
    if num_samples < 1 or chunk_size < 1 or max_action_dim < 1:
        raise ValueError("noise dimensions must be positive")
    g = torch.Generator(device="cpu")
    g.manual_seed(_sha256_seed(seed))
    noise = torch.randn(
        (num_samples, chunk_size, max_action_dim), generator=g, dtype=torch.float32
    ).to(dtype=dtype)
    return noise.to(device)


def compute_sigma(
    chunks_unnormalized: np.ndarray,
    horizon: int = 8,
    pos_dims: Sequence[int] = (0, 1, 2),
    ori_dims: Sequence[int] = (3, 4, 5),
    gripper_dim: int = 6,
) -> SigmaStats:
    """Population standard deviation over samples in physical action units.

    ``chunks_unnormalized`` has shape ``[M, chunk, act_dim]``.  Variance is
    computed across the ``M`` samples (ddof=0), then averaged over the first
    ``horizon`` steps and the selected action dimensions; ``sigma_*`` values
    are square roots of those mean variances.
    """
    arr = np.asarray(chunks_unnormalized, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"chunks must be [M, chunk, act_dim], got {arr.shape}")
    m, chunk_len, act_dim = arr.shape
    if m < 2:
        raise ValueError("need at least 2 samples to compute sigma")
    if chunk_len < 1:
        raise ValueError("chunk length must be >= 1")
    k = int(min(horizon, chunk_len))
    if k < 1:
        raise ValueError("horizon must be >= 1")

    var = arr[:m, :k, :].var(axis=0, ddof=0)  # [k, act_dim]
    if not np.all(np.isfinite(var)):
        raise ValueError("non-finite variance in action chunks")

    def _mean_std(dims: Sequence[int]) -> float:
        dims = [d for d in dims if 0 <= d < act_dim]
        if not dims:
            return 0.0
        return float(math.sqrt(float(np.mean(var[:, dims]))))

    pos_sigma = _mean_std(pos_dims)
    ori_sigma = _mean_std(ori_dims)
    grip_sigma = _mean_std([gripper_dim])
    pose_dims = list(pos_dims) + list(ori_dims)
    all_dims = list(range(act_dim))
    return SigmaStats(
        sigma_pos=pos_sigma,
        sigma_ori=ori_sigma,
        sigma_grip=grip_sigma,
        sigma_6d=_mean_std(pose_dims),
        sigma_all=_mean_std(all_dims),
        num_samples=m,
        horizon=k,
    )


class ProgressStallDetector:
    """Detect a lack of task progress over a fixed step window.

    ``progress`` must be higher-is-better.  A stall is declared when progress
    has advanced by **less than** ``min_progress`` over the last ``window``
    observations (equivalently: the distance to the goal did not shrink by
    more than ``min_progress``).
    """

    def __init__(self, window: int = 40, min_progress: float = 0.01):
        if window < 1:
            raise ValueError("window must be >= 1")
        if min_progress < 0:
            raise ValueError("min_progress must be >= 0")
        self.window = int(window)
        self.min_progress = float(min_progress)
        self.reset()

    def reset(self) -> None:
        from collections import deque

        self._history = deque(maxlen=self.window + 1)
        self.disabled = False

    def note_success(self) -> None:
        self.disabled = True

    def observe(self, progress: float) -> bool:
        if self.disabled:
            return False
        value = float(progress)
        if not math.isfinite(value):
            return self.stalled
        self._history.append(value)
        return self.stalled

    @property
    def stalled(self) -> bool:
        if self.disabled or len(self._history) <= self.window:
            return False
        return bool((self._history[-1] - self._history[0]) < self.min_progress)

    @property
    def displacement(self) -> Optional[float]:
        if len(self._history) <= self.window:
            return None
        return float(self._history[-1] - self._history[0])


class UncertaintyTrigger:
    """Combine sigma and progress-stall signals with warmup/cooldown."""

    def __init__(self, config: TriggerConfig):
        self.config = config
        self.stall_detector = ProgressStallDetector(
            window=config.stall_window,
            min_progress=config.stall_min_progress_m,
        )
        self._last_intervention_step: Optional[int] = None

    def reset(self) -> None:
        self.stall_detector.reset()
        self._last_intervention_step = None

    def observe_progress(self, progress: float) -> bool:
        return self.stall_detector.observe(progress)

    def note_success(self) -> None:
        self.stall_detector.note_success()

    def note_intervention(self, step: int) -> None:
        self._last_intervention_step = int(step)

    def decide(
        self,
        sigma: Union[float, SigmaStats],
        step: int,
        expert_active: bool = False,
    ) -> TriggerDecision:
        cfg = self.config
        step = int(step)
        if isinstance(sigma, SigmaStats):
            sigma_value: Optional[float] = sigma.metric(cfg.sigma_metric)
        elif sigma is None:
            sigma_value = None
        else:
            sigma_value = float(sigma)

        suppressed = bool(
            expert_active
            or step < cfg.warmup_steps
            or (
                self._last_intervention_step is not None
                and step - self._last_intervention_step < cfg.cooldown_steps
            )
        )
        if suppressed:
            return TriggerDecision(
                triggered=False,
                reason="suppressed",
                sigma=sigma_value,
                stall=self.stall_detector.stalled,
                suppressed=True,
                tau=cfg.tau_sigma,
            )

        sigma_hit = bool(
            cfg.tau_sigma is not None
            and sigma_value is not None
            and sigma_value > cfg.tau_sigma
        )
        stall_hit = bool(cfg.use_stall and self.stall_detector.stalled)
        if sigma_hit and stall_hit:
            reason = "both"
        elif sigma_hit:
            reason = "sigma"
        elif stall_hit:
            reason = "stall"
        else:
            reason = "none"
        return TriggerDecision(
            triggered=bool(sigma_hit or stall_hit),
            reason=reason,
            sigma=sigma_value,
            stall=stall_hit,
            suppressed=False,
            tau=cfg.tau_sigma,
        )


def _auc_rank(sigmas: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC of ``sigmas`` for binary ``labels``."""
    pos = sigmas[labels == 1]
    neg = sigmas[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(sigmas, kind="mergesort")
    ranks = np.empty(len(sigmas), dtype=np.float64)
    ranks[order] = np.arange(1, len(sigmas) + 1, dtype=np.float64)
    # Average ranks for ties.
    sorted_vals = sigmas[order]
    i = 0
    while i < len(sorted_vals):
        j = i + 1
        while j < len(sorted_vals) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    pos_ranks = ranks[labels == 1]
    auc = (pos_ranks.sum() - len(pos) * (len(pos) + 1) / 2.0) / (
        len(pos) * len(neg)
    )
    return float(auc)


def select_threshold(
    sigmas: Sequence[float],
    labels: Sequence[int],
    higher_is_positive: bool = True,
) -> Dict[str, Any]:
    """Pick tau by maximizing Youden's J = TPR - FPR.

    ``labels[i] == 1`` means "should intervene" (e.g. failed episode).
    If only one class is present, returns a provisional percentile threshold
    and ``provisional=True``.
    """
    values = np.asarray(sigmas, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if values.shape != y.shape:
        raise ValueError("sigmas and labels must have the same length")
    finite = np.isfinite(values)
    values, y = values[finite], y[finite]
    if values.size == 0:
        raise ValueError("no finite sigma values")
    if not np.all(np.isin(y, (0, 1))):
        raise ValueError("labels must be 0/1")

    direction = 1.0 if higher_is_positive else -1.0
    scored = direction * values
    pos = scored[y == 1]
    neg = scored[y == 0]
    n_pos, n_neg = int(len(pos)), int(len(neg))

    quantiles = {
        "positive": _quantiles(values[y == 1]),
        "negative": _quantiles(values[y == 0]),
        "all": _quantiles(values),
    }

    if n_pos == 0 or n_neg == 0:
        # No separation is identifiable.  If there are no failures, trigger on
        # the top 5% of sigma; if everything failed, trigger on the bottom 5%
        # so DAgger is not silent.
        q = 95.0 if n_pos == 0 else 5.0
        tau_scored = float(np.percentile(scored, q))
        tau = tau_scored if higher_is_positive else -tau_scored
        return {
            "tau": tau,
            "j_stat": None,
            "tpr": None,
            "fpr": None,
            "auc": None,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "provisional": True,
            "reason": "one_class_only",
            "quantiles": quantiles,
            "higher_is_positive": higher_is_positive,
        }

    candidates = np.unique(scored)
    best_key: Optional[Tuple[float, float]] = None
    best: Optional[Dict[str, Any]] = None
    for tau_scored in candidates:
        pred = scored >= tau_scored
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        tpr = tp / n_pos
        fpr = fp / n_neg
        j = tpr - fpr
        key = (j, float(tau_scored))  # tie-break: larger tau = fewer triggers
        if best_key is None or key > best_key:
            best_key = key
            best = {
                "tau": float(tau_scored if higher_is_positive else -tau_scored),
                "j_stat": float(j),
                "tpr": float(tpr),
                "fpr": float(fpr),
            }
    assert best is not None
    best.update(
        {
            "auc": _auc_rank(scored, y),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "provisional": False,
            "reason": "youden",
            "quantiles": quantiles,
            "higher_is_positive": higher_is_positive,
        }
    )
    return best


def _quantiles(values: np.ndarray) -> Optional[Dict[str, float]]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    qs = (0.0, 5.0, 25.0, 50.0, 75.0, 95.0, 100.0)
    return {f"p{q:g}": float(np.percentile(values, q)) for q in qs}


class FlowProbeSampler:
    """Draw ``M`` action chunks from a SmolVLA policy with explicit noise."""

    def __init__(
        self,
        policy,
        action_mean: Sequence[float],
        action_std: Sequence[float],
        num_samples: int = 4,
        use_fp16: bool = True,
    ):
        if num_samples < 2:
            raise ValueError("num_samples must be >= 2")
        self.policy = policy
        self.action_mean = np.asarray(action_mean, dtype=np.float64).reshape(-1)
        self.action_std = np.asarray(action_std, dtype=np.float64).reshape(-1)
        if self.action_mean.shape != self.action_std.shape:
            raise ValueError("action_mean/action_std shape mismatch")
        self.num_samples = int(num_samples)
        self.use_fp16 = bool(use_fp16)
        self.act_dim = int(self.action_mean.shape[0])
        cfg = policy.policy.config
        self.max_action_dim = int(cfg.max_action_dim)
        self.chunk_size = int(cfg.chunk_size)
        if self.act_dim > self.max_action_dim:
            raise ValueError(
                f"act_dim {self.act_dim} > model max_action_dim {self.max_action_dim}"
            )

    def _repeat(self, tensor: torch.Tensor, m: int) -> torch.Tensor:
        if tensor.shape[0] == 1:
            return tensor.repeat_interleave(m, dim=0)
        if tensor.shape[0] == m:
            return tensor
        raise ValueError(f"unexpected batch size {tensor.shape[0]} (want 1 or {m})")

    def _prepare(self, data_dict: Dict[str, torch.Tensor]):
        batch = self.policy._make_batch(data_dict)
        smol = self.policy.policy
        images, img_masks = smol.prepare_images(batch)
        state = smol.prepare_state(batch)
        lang_tokens, lang_masks = smol.prepare_language(batch)
        return images, img_masks, lang_tokens, lang_masks, state

    def _sample_once(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        smol = self.policy.policy
        if self.use_fp16 and state.is_cuda:
            from contextlib import nullcontext

            ctx = torch.autocast("cuda", dtype=torch.bfloat16)
        else:
            from contextlib import nullcontext

            ctx = nullcontext()
        with torch.no_grad(), ctx:
            out = smol.model.sample_actions(
                images,
                img_masks,
                lang_tokens,
                lang_masks,
                state,
                noise=noise,
            )
        return out

    def sample(self, data_dict: Dict[str, torch.Tensor], seed: int) -> ProbeSamples:
        images, img_masks, lang_tokens, lang_masks, state = self._prepare(data_dict)
        m = self.num_samples
        images_r = [self._repeat(img, m) for img in images]
        img_masks_r = [self._repeat(msk, m) for msk in img_masks]
        lang_tokens_r = self._repeat(lang_tokens, m)
        lang_masks_r = self._repeat(lang_masks, m)
        state_r = self._repeat(state, m)
        device = state_r.device
        noise = make_probe_noise(
            m, self.chunk_size, self.max_action_dim, seed, device=device
        )

        try:
            out = self._sample_once(
                images_r, img_masks_r, lang_tokens_r, lang_masks_r, state_r, noise
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if "out of memory" not in str(exc).lower():
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            per_sample = []
            for i in range(m):
                imgs_i = [img[i : i + 1] for img in images_r]
                masks_i = [msk[i : i + 1] for msk in img_masks_r]
                out_i = self._sample_once(
                    imgs_i,
                    masks_i,
                    lang_tokens_r[i : i + 1],
                    lang_masks_r[i : i + 1],
                    state_r[i : i + 1],
                    noise[i : i + 1],
                )
                per_sample.append(out_i)
            out = torch.cat(per_sample, dim=0)

        out = out[:, :, : self.act_dim].float().cpu().numpy()
        physical = out * self.action_std.astype(np.float32) + self.action_mean.astype(
            np.float32
        )
        return ProbeSamples(
            normalized=np.asarray(out, dtype=np.float64),
            physical=np.asarray(physical, dtype=np.float64),
            seed=int(seed),
        )


def random_trigger_probability(
    remaining_events: int, remaining_replans: int
) -> float:
    """Probability that spreads ``remaining_events`` over remaining replans."""
    if remaining_events <= 0:
        return 0.0
    if remaining_replans <= 0:
        return 0.0
    return float(min(1.0, remaining_events / remaining_replans))


def stall_trigger_enabled(method: str) -> bool:
    """Progress-stall triggering belongs to the uncertainty arm only.

    The random-trigger ablation must be pure budget-matched random placement;
    otherwise it silently becomes ``random + stall`` and confounds the
    uncertainty-vs-random comparison (observed in DAgger v2).
    """
    return method == "uncertainty"


def load_trigger_config(path: Union[str, Path]) -> TriggerConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "config" in data and isinstance(data["config"], dict):
        data = data["config"]
    if "recommended_trigger_config" in data:
        data = data["recommended_trigger_config"]
    return TriggerConfig.from_dict(data)


def trigger_config_to_dict(config: TriggerConfig) -> Dict[str, Any]:
    return config.to_dict()

"""Small, import-light helpers shared by the DAgger fine-tuning scripts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch


FRONTEND_PATTERNS = (
    "plucker_encoder.",
    "plucker_out_proj.",
    "vision_fusion_proj.",
)


def trainable_parameters(module: torch.nn.Module) -> List[torch.nn.Parameter]:
    params = [p for p in module.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("no trainable parameters found")
    return params


def freeze_frontend(policy) -> Dict[str, int]:
    """Freeze the Plücker front-end + fusion interface.

    The downstream SmolVLM is frozen during fine-tuning.  If the Plücker
    encoder, its output projection, or the vision fusion layer drifts, the
    visual-token distribution fed to that frozen VLM changes and clean-view
    performance collapses (even a 2% parameter drift can cost ~24pp at L0).
    Freezing the whole interface keeps the VLM input manifold fixed while the
    Flow Matching action expert adapts.
    """
    frozen_tensors = 0
    frozen_params = 0
    for name, p in policy.named_parameters():
        if any(pattern in name for pattern in FRONTEND_PATTERNS):
            p.requires_grad = False
            frozen_tensors += 1
            frozen_params += p.numel()
    if frozen_tensors == 0:
        raise RuntimeError("no front-end parameters matched; check parameter names")
    still_trainable = [
        name
        for name, p in policy.named_parameters()
        if p.requires_grad and any(pat in name for pat in FRONTEND_PATTERNS)
    ]
    if still_trainable:
        raise RuntimeError(
            f"front-end still trainable after freeze: {still_trainable[:5]}"
        )
    return {
        "frontend_tensors": frozen_tensors,
        "frontend_params": frozen_params,
    }


def assert_vlm_frozen(policy) -> Dict[str, int]:
    """Verify ``train_expert_only`` froze the whole VLM.

    Returns counts for logging.  Raises if any VLM parameter is trainable.
    """
    model = policy.policy.model.vlm_with_expert
    vlm_params = list(model.vlm.parameters())
    still_trainable = [name for name, p in model.vlm.named_parameters() if p.requires_grad]
    if still_trainable:
        raise RuntimeError(
            f"VLM is not fully frozen; {len(still_trainable)} trainable params, "
            f"first={still_trainable[:5]}"
        )
    trainable = trainable_parameters(policy)
    plucker_names = [
        n for n, p in policy.named_parameters() if p.requires_grad and "plucker" in n
    ]
    expert_names = [
        n
        for n, p in policy.named_parameters()
        if p.requires_grad and ("lm_expert" in n or "action_" in n or "state_proj" in n)
    ]
    return {
        "vlm_total": len(vlm_params),
        "vlm_trainable": 0,
        "trainable_total": len(trainable),
        "trainable_plucker": len(plucker_names),
        "trainable_expert": len(expert_names),
    }


def load_model_state(policy, ckpt_path: os.PathLike | str) -> Dict[str, Any]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise RuntimeError(f"checkpoint {ckpt_path} has no model_state_dict")
    if all(k.startswith("module.") for k in state):
        state = {k[len("module.") :]: v for k, v in state.items()}
    policy.load_state_dict(state, strict=True)
    return ckpt


def _jsonable(value: Any) -> Any:
    import numpy as np

    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def write_eval_metadata(
    output_dir: os.PathLike | str,
    config: Dict[str, Any],
    stats: Dict[str, Any],
) -> None:
    """Write ``config.json`` + ``dataset_stats.json`` beside the checkpoint.

    ``eval_noisy_pose._load_policy`` requires both files.  The config must keep
    the original lift dataset path (``_make_prompt``) and ``use_plucker=True``.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(_jsonable(config), f, indent=2)
    with open(out / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(_jsonable(stats), f, indent=2)


def save_finetune_checkpoint(
    output_dir: os.PathLike | str,
    policy,
    step: int,
    loss: Optional[float],
    config: Dict[str, Any],
    stats: Dict[str, Any],
    *,
    filename: str = "final.pth",
) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / filename
    torch.save(
        {
            "epoch": int(step),
            "model_state_dict": policy.state_dict(),
            "optimizer_state_dict": None,
            "scheduler_state_dict": None,
            "loss": float(loss) if loss is not None else None,
            "wandb_id": None,
        },
        str(path),
    )
    write_eval_metadata(out, config, stats)
    return path

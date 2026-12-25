"""Backend-aware runtime configuration and PyTorch execution helpers."""

from __future__ import annotations

import contextlib
from collections.abc import Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import cast

import torch
from torch import nn

from rl.agents.vision import select_device

VALID_AMP_MODES = ("none", "bf16")
VALID_COMPILE_MODES = ("none", "default", "max-autotune-no-cudagraphs")


@dataclass(frozen=True)
class RuntimeConfig:
    """Resolved backend execution flags for training and evaluation."""

    device: torch.device
    amp: str = "none"
    tf32: bool = False
    fused_adam: bool = False
    channels_last: bool = False
    compile_mode: str = "none"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation of this configuration."""
        return {
            "device": str(self.device),
            "amp": self.amp,
            "tf32": self.tf32,
            "fused_adam": self.fused_adam,
            "channels_last": self.channels_last,
            "compile_mode": self.compile_mode,
        }


def resolve_runtime_config(
    device: str | torch.device | None = None,
    *,
    amp: str = "none",
    tf32: bool = False,
    fused_adam: bool = False,
    channels_last: bool = False,
    compile_mode: str = "none",
    fast_cuda: bool = False,
) -> RuntimeConfig:
    """Validate and resolve runtime flags for the target device.

    CUDA-only options are automatically disabled on non-CUDA devices (MPS/CPU)
    so local defaults remain safe and consistent. When ``fast_cuda=True`` on
    CUDA, enables the validated L4 recipe (TF32, fused Adam, bf16 autocast if
    supported, channels-last, and ``torch.compile`` default mode).
    """
    if amp not in VALID_AMP_MODES:
        raise ValueError(
            f"Unsupported amp mode {amp!r}; expected one of {VALID_AMP_MODES}."
        )
    if compile_mode not in VALID_COMPILE_MODES:
        raise ValueError(
            f"Unsupported compile_mode {compile_mode!r}; expected one of {VALID_COMPILE_MODES}."
        )

    resolved = device if isinstance(device, torch.device) else select_device(device)
    if resolved.type != "cuda":
        return RuntimeConfig(
            device=resolved,
            channels_last=channels_last if resolved.type == "mps" else False,
        )

    if fast_cuda:
        tf32 = True
        fused_adam = True
        channels_last = True
        if amp == "none" and torch.cuda.is_bf16_supported():
            amp = "bf16"
        if compile_mode == "none":
            compile_mode = "default"

    return RuntimeConfig(
        device=resolved,
        amp=amp,
        tf32=tf32,
        fused_adam=fused_adam,
        channels_last=channels_last,
        compile_mode=compile_mode,
    )


def apply_backend_flags(cfg: RuntimeConfig) -> None:
    """Apply process-level PyTorch backend precision flags for CUDA."""
    if cfg.device.type == "cuda":
        torch.set_float32_matmul_precision("high" if cfg.tf32 else "highest")


def autocast_context(cfg: RuntimeConfig) -> AbstractContextManager[None]:
    """Return a bf16 autocast context on CUDA when enabled, else a no-op."""
    if cfg.device.type == "cuda" and cfg.amp == "bf16":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def format_board_tensor(tensor: torch.Tensor, cfg: RuntimeConfig) -> torch.Tensor:
    """Convert 4D board tensors to channels-last memory format on CUDA/MPS when enabled."""
    if cfg.channels_last and cfg.device.type in ("cuda", "mps") and tensor.ndim == 4:
        return tensor.to(memory_format=torch.channels_last)
    return tensor


def prepare_module(
    module: nn.Module, cfg: RuntimeConfig
) -> tuple[nn.Module, nn.Module]:
    """Move a module to device/memory format and optionally wrap with torch.compile.

    Returns ``(raw_module, run_module)`` so callers keep the unwrapped module for
    ``save()``, ``load()``, and optimizer construction.
    """
    raw_module = module.to(device=cfg.device)
    if cfg.channels_last and cfg.device.type in ("cuda", "mps"):
        raw_module = raw_module.to(memory_format=torch.channels_last)

    if cfg.compile_mode != "none" and cfg.device.type == "cuda":
        if cfg.compile_mode == "default":
            compiled = torch.compile(raw_module, dynamic=True)
        else:
            compiled = torch.compile(raw_module, mode=cfg.compile_mode, dynamic=True)
        return raw_module, cast(nn.Module, compiled)

    return raw_module, raw_module


def make_adam(
    params: Iterable[torch.nn.Parameter],
    *,
    lr: float,
    cfg: RuntimeConfig,
) -> torch.optim.Adam:
    """Construct Adam with fused kernels enabled on CUDA when configured."""
    if cfg.fused_adam and cfg.device.type == "cuda":
        return torch.optim.Adam(params, lr=lr, fused=True)
    return torch.optim.Adam(params, lr=lr)

"""Explicit CUDA/MUSA device dispatch for FastWAM."""
from __future__ import annotations

import torch


def musa_available() -> bool:
    musa = getattr(torch, "musa", None)
    return bool(musa is not None and musa.is_available())


def accelerator_available() -> bool:
    return bool(torch.cuda.is_available() or musa_available())


def accelerator_module():
    return torch.musa if musa_available() and not torch.cuda.is_available() else torch.cuda


def default_device() -> str:
    if musa_available() and not torch.cuda.is_available():
        return "musa"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def device_count() -> int:
    if musa_available() and not torch.cuda.is_available():
        return int(torch.musa.device_count())
    return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0


def synchronize(device=None) -> None:
    if accelerator_available():
        accelerator_module().synchronize(device)


def manual_seed_all(seed: int) -> None:
    if musa_available() and not torch.cuda.is_available():
        torch.musa.manual_seed_all(seed)
    elif torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def reset_peak_memory_stats(device=None) -> None:
    if accelerator_available():
        accelerator_module().reset_peak_memory_stats(device)


def max_memory_allocated(device=None) -> int:
    return int(accelerator_module().max_memory_allocated(device)) if accelerator_available() else 0


def get_device_name(device=None) -> str:
    return accelerator_module().get_device_name(device) if accelerator_available() else "cpu"

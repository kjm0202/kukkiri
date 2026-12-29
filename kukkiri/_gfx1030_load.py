"""Merge kiyo-ltx adapters without writing to file-backed host weights."""

import logging

import torch

logger = logging.getLogger(__name__)
STAGING_BYTES = 64 * 2**20


def staging_buffer() -> torch.Tensor | None:
    """Allocate one temporary transfer buffer for the entire adapter."""
    try:
        return torch.empty(STAGING_BYTES, device="cpu", dtype=torch.int8, pin_memory=True)
    except (RuntimeError, MemoryError) as exc:
        logger.warning("kiyo-ltx: could not pin the adapter buffer, using direct transfers (%s)", exc)
        return None


def merge_pair(state: dict, name: str, delta: torch.Tensor, device: torch.device,
               buffer: torch.Tensor | None) -> None:
    """Replace a CPU INT8 matrix and its per-row scale with owned CPU tensors."""
    w, sc = f"{name}.weight", f"{name}.weight_scale"
    old, scale = state[w], state.get(sc)
    if scale is None or scale.dtype != torch.float32 or scale.shape != (old.shape[0],):
        raise ValueError(f"Expected per-row FP32 scales for {name}")

    stage = None
    if buffer is not None and old.numel() <= buffer.numel():
        stage = buffer[:old.numel()].view_as(old)
        stage.copy_(old)

    # Transfer compact INT8 first. Keep multiply and add separate for rounding parity.
    full = (old if stage is None else stage).to(device).float()
    full.mul_(scale.to(device)[:, None]).add_(delta)
    new_scale = full.abs().amax(1).clamp_min_(1e-12).div_(127.0)
    weight = full.div_(new_scale[:, None]).round_().clamp_(-127, 127).to(torch.int8)

    if stage is None:
        host = weight.cpu()
    else:
        # Both transfers block. Detach the result from the buffer before its next use.
        stage.copy_(weight)
        host = torch.empty_like(old, pin_memory=False).copy_(stage)
    state[w], state[sc] = host, new_scale.cpu()

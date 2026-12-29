"""Load-time experiments for the streamed kiyo-ltx-v1.2 INT8 transformer."""

import torch

from kukkiri import ltx


def merge_int8(weight, scale, delta, device):
    # Transfer INT8 first. Convert, add and requantize on the GPU. Preserve
    # separate multiply and add operations and PyTorch's tie-to-even rounding.
    full = weight.to(device).float()
    full.mul_(scale.to(device)[:, None]).add_(delta)
    new_scale = full.abs().amax(1).clamp_min_(1e-12).div_(127.0)
    new_weight = full.div_(new_scale[:, None]).round_().clamp_(-127, 127).to(torch.int8)
    return new_weight, new_scale


def install(info, *, use_mapping, check, stage=False):
    staging = None
    merge_adapter = ltx._merge_adapter

    def staged_merge(*args, **kwargs):
        nonlocal staging
        # One bidirectional host buffer, only alive while the adapter is merged.
        staging = torch.empty(64 * 2**20, dtype=torch.int8, pin_memory=True)
        try:
            return merge_adapter(*args, **kwargs)
        finally:
            staging = None

    original = ltx._merge_pair
    reader = ltx._read_to_device

    def read(path, device, on_host, mapped):
        if mapped:
            raise ValueError("Do not combine the merged and unmerged adapter experiments")
        # The normal mapped reader exposes read-only INT8 views. Leave those
        # views untouched. Assign fresh, owned CPU tensors for all merged rows.
        return reader(path, device, on_host, True)

    def merge(state, name, delta, device):
        w, s = name + ".weight", name + ".weight_scale"
        old = state[w]
        if old.device.type != "cpu" or old.dtype != torch.int8:
            return original(state, name, delta, device)
        if s not in state or state[s].dtype != torch.float32:
            raise ValueError(f"Expected per-row FP32 scales for {name}")
        buf = None
        if staging is not None and old.numel() <= staging.numel():
            buf = staging[: old.numel()].view_as(old)
            buf.copy_(old)
            info["staged_merges"] += 1
        weight, scale = merge_int8(old if buf is None else buf, state[s], delta, device)
        if check:
            reference = {w: old.clone(), s: state[s].clone()}
            original(reference, name, delta, device)
        # Never copy back into the tensor returned by the mapped reader.
        if buf is None:
            state[w] = weight.cpu()
        else:
            # Both transfers are synchronous. Own a new pageable copy before reuse.
            buf.copy_(weight)
            state[w] = torch.empty_like(old, pin_memory=False).copy_(buf)
        state[s] = scale.cpu()
        info["merged_layers"] += 1
        if check:
            info["merged_checked"] += 1
            if not torch.equal(state[w], reference[w]) or not torch.equal(state[s], reference[s]):
                info["merge_errors"] += 1
                raise AssertionError(f"Different merged INT8 weight or scale for {name}")

    if stage:
        ltx._merge_adapter = staged_merge
    ltx._merge_pair = merge
    if use_mapping:
        ltx._read_to_device = read

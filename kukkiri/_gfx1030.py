"""Eager PyTorch operations for the gfx1030 LTX path."""

from contextvars import ContextVar
from functools import partial

import torch
from torch.nn import functional as F

_inputs = ContextVar("ltx_attention_inputs", default=None)


def _quantize(rows):
    scale = rows.abs().amax(-1, keepdim=True).float().clamp_min(1e-8) / 127.0
    # Even FP32 inputs must stay unmodified for other projections and LoRA.
    work = rows.to(torch.float32, copy=True)
    return work.div_(scale).round_().clamp_(-127, 127).to(torch.int8), scale


def quantize(layer: torch.nn.Module, x: torch.Tensor, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scope = _inputs.get()
    if scope is None or layer not in scope[0]:
        return _quantize(rows)
    cache = scope[1]
    stream = torch.cuda.current_stream(x.device).cuda_stream if x.is_cuda else None
    key = id(x), stream
    if key not in cache:
        # Only query and context can be shared. Never retain a long list of row splits.
        if len(cache) >= 2:
            return _quantize(rows)
        # Keep x alive so another tensor cannot claim its id during this call.
        cache[key] = x, _quantize(rows)
    return cache[key][1]


def _scoped(forward, projections):
    def call(*args, **kwargs):
        token = _inputs.set((projections, {}))
        try:
            return forward(*args, **kwargs)
        finally:
            _inputs.reset(token)

    return call


def _direct_attention(q, k, v, heads):
    batch, tokens, dim = q.shape
    width = dim // heads
    scale = width ** -0.25

    def pairs(x):
        return x.reshape(batch, -1, heads, width).transpose(1, 2).contiguous().split(2, 1)

    def cast(x):
        return x.reshape(batch * 2, -1, width).float()

    # Match SDPA's split scaling and bound the live score matrix to two heads.
    parts = []
    for qa, ka, va in zip(pairs(q), pairs(k), pairs(v), strict=True):
        scores = torch.bmm(cast(qa) * scale, (cast(ka) * scale).transpose(1, 2))
        probs = scores.softmax(-1)
        del scores
        part = torch.bmm(probs, cast(va)).to(q.dtype)
        del probs
        parts.append(part.reshape(batch, 2, tokens, width))
    return torch.cat(parts, 1).transpose(1, 2).reshape(batch, tokens, dim)


def _attention(original):
    def call(q, k, v, heads, *args, **kwargs):
        # Retain the existing slice budget outside the measured 512px shapes.
        if (
            not args and not kwargs and heads == 32
            and all(x.ndim == 3 and x.is_cuda and x.dtype == torch.bfloat16 for x in (q, k, v))
            and q.device == k.device == v.device
            and q.shape[1] in (2048, 5120, 6656)
            and k.shape[1] in (q.shape[1], 1024)
            and q.shape[0] == k.shape[0] == 1 and q.shape[2] == k.shape[2] == 4096
            and k.shape == v.shape
        ):
            return _direct_attention(q, k, v, heads)
        return original(q, k, v, heads, *args, **kwargs)

    return call


def install_attention(model: torch.nn.Module) -> None:
    for m in model.modules():
        if callable(getattr(m, "attention_function", None)):
            projections = tuple(getattr(m, name, None) for name in ("to_q", "to_k", "to_v", "to_gate_logits"))
            m.forward = _scoped(m.forward, projections)
            m.attention_function = _attention(m.attention_function)


def _folded_conv(conv, x, dtype):
    batch, channels, frames, h, w = x.shape
    # The causal wrapper already padded time. Fold each three-frame window
    # into channels in the same (time, channel) order as the packed weights.
    weight = conv.weight.transpose(1, 2).reshape(conv.out_channels, 3 * channels, 3, 3).to(dtype)
    bias = None if conv.bias is None else conv.bias.to(dtype)
    output = x.new_empty((batch, conv.out_channels, frames - 2, h, w))
    for i in range(batch):
        video = x[i].transpose(0, 1)
        for start in range(0, frames - 2, 8):
            stop = min(start + 8, frames - 2)
            packed = video[start:stop + 2].to(dtype=dtype, memory_format=torch.contiguous_format).contiguous()
            windows = packed.unfold(0, 3, 1).movedim(-1, 1).flatten(1, 2)
            part = F.conv2d(windows, weight, bias, padding=1)
            output[i, :, start:stop].copy_(part.transpose(0, 1))
            del part, windows, packed
    return output


def _conv_forward(conv, original, dtype, input):
    if (
        input.is_cuda and input.ndim == 5 and input.shape[2] >= 3
        and input.device == conv.weight.device and input.dtype == conv.weight.dtype == torch.bfloat16
    ):
        return _folded_conv(conv, input, dtype)
    return original(input)


def install_vae(encoder: torch.nn.Module, decoder: torch.nn.Module) -> int:
    early_blocks = {str(i) for i in range(5)}
    count = 0
    for root in (encoder, decoder):
        for name, m in root.named_modules():
            if not (
                type(m) is torch.nn.Conv3d and m.kernel_size == (3, 3, 3)
                and m.stride == m.dilation == (1, 1, 1) and m.padding == (0, 1, 1)
                and m.groups == 1 and m.padding_mode == "zeros"
            ):
                continue
            early = name.startswith("down_blocks.") and name.split(".")[1] in early_blocks
            dtype = torch.float16 if root is decoder or early else torch.float32
            # Preserve the 5D parameter for parking without a second weight copy.
            m.weight.data = m.weight.data.transpose(1, 2).contiguous().transpose(1, 2)
            m.forward = partial(_conv_forward, m, m.forward, dtype)
            count += 1
    return count

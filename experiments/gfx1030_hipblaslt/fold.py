"""Fold the three padded time planes of LTX VAE convolutions into channels."""

from functools import partial

import torch
from torch.nn import functional as F


def folded_conv(conv, x, *, dtype, chunk=8):
    b, c, t, h, w = x.shape
    out_channels = conv.out_channels
    # CausalConv3d has already supplied the appropriate temporal edge frames.
    # Conv3d uses cross-correlation, so (time, channel) has the same order in both tensors.
    weight = conv.weight.transpose(1, 2).reshape(out_channels, 3 * c, 3, 3).to(dtype)
    bias = None if conv.bias is None else conv.bias.to(dtype)
    output = x.new_empty((b, out_channels, t - 2, h, w))
    for i in range(b):
        video = x[i].transpose(0, 1)
        for start in range(0, t - 2, chunk):
            stop = min(start + chunk, t - 2)
            packed = video[start : stop + 2].to(dtype=dtype, memory_format=torch.contiguous_format).contiguous()
            windows = packed.unfold(0, 3, 1).movedim(-1, 1).flatten(1, 2)
            part = F.conv2d(windows, weight, bias, padding=1)
            output[i, :, start:stop].copy_(part.transpose(0, 1))
            del part, windows, packed
    return output


def replace(encoder, decoder, *, mixed, chunk=8, native=False):
    count = 0
    for root in (encoder, decoder):
        for name, m in root.named_modules():
            if not (
                isinstance(m, torch.nn.Conv3d)
                and m.kernel_size == (3, 3, 3)
                and m.stride == m.dilation == (1, 1, 1)
                and m.padding == (0, 1, 1)
                and m.groups == 1
                and m.padding_mode == "zeros"
            ):
                continue
            early = name.startswith("down_blocks.") and int(name.split(".")[1]) < 5
            dtype = torch.float16 if mixed and (root is decoder or early) else torch.float32
            if native:
                dtype = torch.bfloat16
            # Keep the original BF16 parameters and the normal park/unpark mechanism.
            # A strided 5D view lets each call reshape without retaining a second weight copy.
            m.weight.data = m.weight.data.transpose(1, 2).contiguous().transpose(1, 2)
            m.forward = partial(folded_conv, m, dtype=dtype, chunk=chunk)
            count += 1
    return count

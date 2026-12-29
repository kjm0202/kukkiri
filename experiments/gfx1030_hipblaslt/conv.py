"""Alternate implementations of the regular, ungrouped causal VAE Conv3d interior."""

import torch
from torch.nn import functional as F


def eligible(m):
    return (
        isinstance(m, torch.nn.Conv3d)
        and tuple(m.kernel_size) == (3, 3, 3)
        and tuple(m.dilation) == (1, 1, 1)
        and m.groups == 1
        and m.padding_mode == "zeros"
        and tuple(m.stride) == (1, 1, 1)
        and tuple(m.padding) == (0, 1, 1)
    )


def mm3(x, w, bias, dtype, size=96):
    # Input already includes the two replicated temporal frames.
    b, c, t, h, l = x.shape
    n = w.shape[0]
    chunk = max(1, size * 2**20 // (27 * c * h * l * w.element_size()))
    pad = F.pad(x.permute(0, 2, 3, 4, 1).to(dtype).contiguous(), (0, 0, 1, 1, 1, 1))
    result = torch.empty((b, t - 2, h, l, n), device=x.device, dtype=x.dtype)
    sb, st, sh, sw, sc = pad.stride()
    blocks = pad.as_strided((b, t - 2, h, l, 3, 3, 3, c), (sb, st, sh, sw, st, sh, sw, sc))
    for i in range(0, t - 2, chunk):
        rows = blocks[:, i : i + chunk].reshape(-1, 27 * c)
        y = F.linear(rows, w, bias)
        tgt = result[:, i : i + chunk]
        tgt.copy_(y.view(tgt.shape))
        del rows, y
    return result.permute(0, 4, 1, 2, 3)


def conv2(x, w, bias, dtype):
    b, c, t, h, l = x.shape
    z = x.permute(0, 2, 1, 3, 4).to(dtype).contiguous()
    windows = z.unfold(1, 3, 1).permute(0, 1, 5, 2, 3, 4).reshape(b * (t - 2), 3 * c, h, l)
    out = F.conv2d(windows, w, bias, padding=1).to(x.dtype)
    return out.reshape(b, t - 2, -1, h, l).transpose(1, 2)


def replace_conv(roots, mode):
    dtype = torch.float16 if mode.endswith("16") else torch.float32
    fn = mm3 if mode.startswith("mm") else conv2
    count = 0
    for root in roots:
        for name, m in root.named_modules():
            # Late encoder activations exceed the representable FP16 range.
            if hasattr(root, "down_blocks") and mode.endswith("16"):
                if not name.startswith("down_blocks.") or int(name.split(".")[1]) >= 5:
                    continue
            if not eligible(m):
                continue
            n, c, _, _, _ = m.weight.shape
            w = m.weight.detach().to(dtype)
            if fn is mm3:
                wt = w.permute(0, 2, 3, 4, 1).reshape(n, -1)
            else:
                wt = w.transpose(1, 2).reshape(n, c * 3, 3, 3)
            bias = None if m.bias is None else m.bias.detach().to(dtype)
            m.forward = lambda x, w=wt, b=bias: fn(x, w, b, dtype)
            count += 1
    return count

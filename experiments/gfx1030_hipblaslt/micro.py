"""Profile LTX quantization, dequantization and attention independently on gfx1030."""

import argparse
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.gfx1030_hipblaslt import fused
from kukkiri import ltx


def quant(x):
    s = x.abs().amax(-1, keepdim=True).float().clamp_min(1e-8) / 127.0
    return (x.float() / s).round().clamp(-127, 127).to(torch.int8), s


def inplace(x):
    s = x.abs().amax(-1, keepdim=True).float().clamp_min_(1e-8).div_(127.0)
    return x.to(torch.float32, copy=True).div_(s).round_().clamp_(-127, 127).to(torch.int8), s


def trial(kind, shape, mode, fn, reps, reference=None):
    actual = fn()
    torch.cuda.synchronize()
    distance = 0.0
    if reference is not None:
        if isinstance(reference, tuple):
            if not all(torch.equal(a, b) for a, b in zip(actual, reference, strict=True)):
                raise RuntimeError(f"{shape} {mode} failed q/s comparison")
        elif not torch.equal(actual, reference):
            if kind != "attention":
                raise RuntimeError(f"{shape} {mode} failed FP32 output comparison")
            distance = ((actual.float() - reference.float()).norm() / reference.float().norm()).item()
            if not distance < 0.02:
                raise RuntimeError(f"attention error {distance}")
    del actual
    torch.cuda.synchronize()
    used = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(reps):
        started = perf_counter()
        y = fn()
        torch.cuda.synchronize()
        ts.append(1000 * (perf_counter() - started))
        del y
    peak = (torch.cuda.max_memory_allocated() - used) / 2**20
    print(f"{kind},{shape},{mode},{median(ts):.5f},{peak:.2f},{distance:.7g}", flush=True)


def quant_checks(reps):
    started = perf_counter()
    fused.prepare()
    print(f"HIPRTC startup {perf_counter() - started:.4f}s", file=sys.stderr)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for k in (33, 256, 1023, 4096, 16384):
            x = torch.randn(73, k, device="cuda", dtype=torch.bfloat16)
            x[0].zero_()
            x[1].mul_(1e-20)
            x[2, :7] = x.new_tensor([254, -1, 1, -3, 3, -5, 5])
            q, s = quant(x)
            q2, s2 = fused.quantize(x)
            if not torch.equal(q, q2) or not torch.equal(s, s2):
                raise AssertionError((k, (q != q2).sum().item(), (s != s2).sum().item(), s[:4], s2[:4]))
            z = torch.randint(-66000000, 66000000, x.shape, device="cuda", dtype=torch.int32)
            ws = torch.rand(k, device="cuda")
            assert torch.equal(z.float() * s * ws, fused.dequantize(z, s, ws))
    stream.synchronize()
    for m, k in [
        (1024, 4096),
        (2048, 4096),
        (2048, 16384),
        (5120, 4096),
        (5120, 16384),
        (6656, 4096),
        (6656, 16384),
    ]:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        ref = quant(x)
        for mode, f in [("base", quant), ("inplace", inplace), ("fused", fused.quantize)]:
            trial("quant", f"{m}x{k}", mode, partial(f, x), reps, ref)
        _, scale = ref
        del ref, x
        for n in [32, k] if k == 4096 and m != 1024 else [k]:
            z = torch.randint(-40000000, 40000000, (m, n), device="cuda", dtype=torch.int32)
            ws = torch.rand(n, device="cuda")
            ref = z.float() * scale * ws
            trial(
                "dequant", f"{m}x{n}", "base", lambda z=z, scale=scale, ws=ws: z.float() * scale * ws, reps, ref
            )
            trial(
                "dequant",
                f"{m}x{n}",
                "inplace",
                lambda z=z, scale=scale, ws=ws: z.float().mul_(scale).mul_(ws),
                reps,
                ref,
            )
            trial("dequant", f"{m}x{n}", "fused", partial(fused.dequantize, z, scale, ws), reps, ref)
            del z, ws, ref


def direct_attention(q, k, v, heads, group, dtype, layout=False):
    width = q.shape[-1] // heads
    b, t, _ = q.shape
    factors = width ** (-0.25)
    parts = []
    tensors = [x.reshape(b, x.shape[1], heads, width).transpose(1, 2) for x in (q, k, v)]
    if layout:
        tensors = [r.contiguous() for r in tensors]
    for qa, ka, va in zip(*(x.split(group, 1) for x in tensors), strict=True):

        def cast(y):
            return y.reshape(b * group, -1, width).to(dtype)

        qs, ks = cast(qa) * factors, cast(ka) * factors
        scores = torch.bmm(qs, ks.transpose(1, 2))
        probs = scores.softmax(-1)
        del scores
        part = torch.bmm(probs, cast(va)).to(q.dtype)
        del probs
        parts.append(part.reshape(b, group, t, width))
    return torch.cat(parts, 1).transpose(1, 2).reshape(b, t, -1)


def attention_checks(reps):
    from ltx_core.model.transformer.attention import PytorchAttention

    for m, n in [(5120, 5120), (5120, 1024), (6656, 6656), (6656, 1024), (2048, 2048), (2048, 1024)]:
        q, k, v = [torch.randn(1, s, 4096, device="cuda", dtype=torch.bfloat16) for s in (m, n, n)]
        holder = torch.nn.Module()
        holder.attention_function = PytorchAttention()
        ltx._sliced_attention(holder, by_heads=True)
        fn = partial(holder.attention_function, q, k, v, 32)
        ref = fn()
        key = f"{m}x{n}"
        trial("attention", key, "base", fn, reps, ref)
        for dt, group, contiguous in [
            (torch.float32, 2, False),
            (torch.float32, 2, True),
            (torch.float32, 1, True),
            (torch.float16, 2, False),
            (torch.float16, 2, True),
            (torch.float16, 4, True),
        ]:
            mode = f"{str(dt).split('.')[-1]}-{group}-{'C' if contiguous else 'S'}"
            trial(
                "attention", key, mode, partial(direct_attention, q, k, v, 32, group, dt, contiguous), reps, ref
            )
        del fn, ref, q, k, v


def epilogue_checks(reps):
    fused.prepare()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for m, n in [
            (77, 33),
            (5120, 32),
            (1024, 4096),
            (5120, 4096),
            (5120, 16384),
            (6656, 4096),
            (6656, 16384),
        ]:
            z = torch.randint(-66000000, 66000000, (m, n), device="cuda", dtype=torch.int32)
            scale = torch.rand(m, 1, device="cuda") * 0.002
            ws = torch.rand(n, device="cuda") * 0.002
            # Exact ties when the scale product is one.
            z[0, :7] = z.new_tensor([0, 257, 259, -257, -259, 65535, -65535])
            scale[0] = ws[:7] = 1.0
            for bias in (None, torch.randn(n, device="cuda", dtype=torch.bfloat16)):
                ref = (z.float() * scale * ws).bfloat16()
                if bias is not None:
                    ref = ref + bias

                def separate(z=z, scale=scale, ws=ws, bias=bias):
                    part = fused.dequantize(z, scale, ws).bfloat16()
                    return part if bias is None else part + bias

                shape = f"{m}x{n}"
                op = "biased" if bias is not None else "no_bias"
                trial(op, shape, "fused", separate, reps, ref)
                trial(
                    op,
                    shape,
                    "epilogue",
                    partial(fused.dequantize, z, scale, ws, bf16=True, bias=bias),
                    reps,
                    ref,
                )
                del ref


def packed_attention(q, k, v, heads, group, dtype):
    # Compute the scale in the chosen type on a private contiguous copy.
    b, t, hidden = q.shape
    if b != 1 or heads % group:
        raise ValueError("Expected one LTX video and an even split into head groups")
    width = hidden // heads
    factor = width**-0.25

    def pack(x):
        r = x.view(-1, heads, width).transpose(0, 1)
        return r.to(dtype=dtype, copy=True, memory_format=torch.contiguous_format)

    qs, ks, vs = pack(q).mul_(factor), pack(k).mul_(factor), pack(v)
    out = torch.empty((heads, t, width), device=q.device, dtype=dtype)
    for start in range(0, heads, group):
        h = slice(start, start + group)
        scores = torch.bmm(qs[h], ks[h].transpose(1, 2))
        probs = scores.softmax(-1)
        del scores
        torch.bmm(probs, vs[h], out=out[h])
        del probs
    result = out.transpose(0, 1).to(q.dtype, memory_format=torch.contiguous_format)
    return result.reshape(b, t, hidden)


def packed_checks(reps):
    for m, n in [(5120, 5120), (5120, 1024), (6656, 6656), (6656, 1024), (2048, 2048), (2048, 1024)]:
        q, k, v = [torch.randn(1, s, 4096, device="cuda", dtype=torch.bfloat16) for s in (m, n, n)]
        key = f"{m}x{n}"
        ref = direct_attention(q, k, v, 32, 2, torch.float32, True)
        for dt in (torch.float32, torch.float16):
            prefix = str(dt).split(".")[-1]
            fn = partial(direct_attention, q, k, v, 32, 2, dt, True)
            trial("attention", key, prefix + "-ref", fn, reps, ref)
            groups = (2, 4, 8, 16) if n <= 2048 else ((1, 2, 4) if dt == torch.float16 else (1, 2))
            for group in groups:
                op = partial(packed_attention, q, k, v, 32, group, dt)
                trial("attention", key, f"{prefix}-{group}", op, reps, ref)
        del q, k, v, ref, op, fn


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=["quant", "attention", "epilogue", "packed"])
    p.add_argument("--reps", type=int, default=5)
    args = p.parse_args()
    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1030"
    ):
        raise RuntimeError("Expected only gfx1030")
    torch.manual_seed(44)
    torch.set_grad_enabled(False)
    print("op,shape,mode,median_ms,temp_mib,relative_l2", flush=True)
    {
        "quant": quant_checks,
        "attention": attention_checks,
        "epilogue": epilogue_checks,
        "packed": packed_checks,
    }[args.part](args.reps)


if __name__ == "__main__":
    main()

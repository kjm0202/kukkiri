"""Check the branch-specific linear path without requiring an AMD driver."""

from types import SimpleNamespace

import pytest
import torch

from kukkiri import _rocblas, ltx


def test_backend_selection(monkeypatch):
    cpu, gpu = torch.device("cpu"), torch.device("cuda", 0)
    monkeypatch.delenv("KUKKIRI_GFX1030_LINEAR", raising=False)
    monkeypatch.setattr(ltx, "rocm", lambda: True)
    props = SimpleNamespace(gcnArchName="gfx1031")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    assert ltx._gfx1030_linear(cpu) == "auto"
    assert ltx._gfx1030_linear(gpu) == "auto"
    props.gcnArchName = "gfx1030:xnack-"
    monkeypatch.setattr(ltx.sys, "platform", "win32")
    monkeypatch.delenv("ROCBLAS_USE_HIPBLASLT", raising=False)
    with pytest.raises(ValueError, match="ROCBLAS_USE_HIPBLASLT"):
        ltx._gfx1030_linear(gpu)
    monkeypatch.setenv("ROCBLAS_USE_HIPBLASLT", "0")
    x = torch.zeros((32, 64), dtype=torch.int8)
    with pytest.raises(ValueError):
        _rocblas.int_mm(x, x)
    assert ltx._gfx1030_linear(gpu) == "rocblas"
    monkeypatch.setenv("KUKKIRI_GFX1030_LINEAR", "rocblas")
    with pytest.raises(ValueError):
        ltx._gfx1030_linear(cpu)
    monkeypatch.setenv("KUKKIRI_GFX1030_LINEAR", "auto")
    assert ltx._gfx1030_linear(gpu) == "auto"
    monkeypatch.setenv("KUKKIRI_GFX1030_LINEAR", "unknown")
    with pytest.raises(ValueError):
        ltx._gfx1030_linear(gpu)


def test_linear_and_small_tail(monkeypatch):
    generator = torch.Generator().manual_seed(17)
    layer = ltx.Int8Linear(64, 32, True, fp32_fallback=True, backend="rocblas")
    layer.ROWS = 32
    layer.weight.random_(-127, 128, generator=generator)
    layer.weight_scale.uniform_(0.0001, 0.002, generator=generator)
    layer.bias.normal_(generator=generator)
    layer.lora_a = torch.randn(2, 64, generator=generator)
    layer.lora_b = torch.randn(32, 2, generator=generator)
    layer.lora_scale = 0.125
    x = torch.randn(2, 18, 64, generator=generator).bfloat16()
    x[0, 0].zero_()
    rows = x.flatten(0, 1)
    weights = layer.weight.clone()
    calls = []

    def direct(q, w):
        assert q.dtype == w.dtype == torch.int8 and q.is_contiguous()
        calls.append(len(q))
        return q.int() @ w.int().t()

    monkeypatch.setattr(_rocblas, "int_mm", direct)
    monkeypatch.setattr(ltx, "_int_mm_ok", lambda _: pytest.fail("unexpected auto probe"))
    got = layer(x)
    head, tail = rows[:32], rows[32:]
    scale = head.float().abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
    q = (head.float() / scale).round().clamp(-127, 127)
    expected = (q @ weights.float().T) * scale * layer.weight_scale
    assert calls == [32]
    small = tail.float() @ (weights.float() * layer.weight_scale[:, None]).T
    out = torch.cat([expected, small])
    for part in (slice(0, 32), slice(32, None)):
        out[part] += (rows[part].float() @ layer.lora_a.T @ layer.lora_b.T) * layer.lora_scale
    assert torch.equal(got, (out.bfloat16() + layer.bias).reshape(2, 18, 32))
    assert got.dtype == x.dtype and torch.equal(weights, layer.weight)

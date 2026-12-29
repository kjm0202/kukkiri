"""Check the gfx1030 backend and its fallbacks without requiring an AMD driver."""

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
    x = torch.zeros((32, 64), dtype=torch.int8)
    with pytest.raises(ValueError):
        _rocblas.int_mm(x, x)
    monkeypatch.setattr(_rocblas, "available", lambda device: device == gpu)
    assert ltx._gfx1030_linear(gpu) == "torchops"
    assert "ROCBLAS_USE_HIPBLASLT" not in ltx.os.environ
    assert ltx._gfx1030_linear(gpu, torchops_supported=False) == "rocblas"
    monkeypatch.setattr(ltx.sys, "platform", "linux")
    assert ltx._gfx1030_linear(gpu) == "torchops"
    monkeypatch.setenv("KUKKIRI_GFX1030_LINEAR", "rocblas")
    assert ltx._gfx1030_linear(gpu) == "rocblas"
    assert ltx._gfx1030_linear(cpu) == "auto"
    props.gcnArchName = "gfx1031"
    assert ltx._gfx1030_linear(gpu) == "auto"
    props.gcnArchName = "gfx1030"
    monkeypatch.setattr(_rocblas, "available", lambda _: False)
    for mode in ("auto", "rocblas", "torchops"):
        monkeypatch.setenv("KUKKIRI_GFX1030_LINEAR", mode)
        assert ltx._gfx1030_linear(gpu) == "fp32"
    monkeypatch.setenv("KUKKIRI_GFX1030_LINEAR", "fp32")
    monkeypatch.setattr(_rocblas, "available", lambda _: pytest.fail("unexpected rocBLAS probe"))
    assert ltx._gfx1030_linear(gpu) == "fp32"
    monkeypatch.setenv("KUKKIRI_GFX1030_LINEAR", "unknown")
    with pytest.raises(ValueError):
        ltx._gfx1030_linear(gpu)


def test_default_is_eager_even_with_triton(monkeypatch, tmp_path):
    from kukkiri import remaster

    monkeypatch.delenv("KUKKIRI_LTX_COMPILE", raising=False)
    monkeypatch.delenv("KUKKIRI_GFX1030_LINEAR", raising=False)
    monkeypatch.setattr(remaster.importlib.util, "find_spec", lambda name: True)
    monkeypatch.setattr(remaster.device, "rocm", lambda: True)
    monkeypatch.setattr(ltx, "rocm", lambda: True)
    monkeypatch.setattr(ltx.sys, "platform", "win32")
    props = SimpleNamespace(gcnArchName="gfx1030:xnack-")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 3))
    monkeypatch.setattr(_rocblas, "available", lambda _: True)
    monkeypatch.setattr(ltx.LtxRestorer, "_load_backend", lambda self: None)
    restorer = ltx.LtxRestorer(tmp_path, version="ltx-v1.2")
    assert not remaster._ltx_compile() and not restorer.compiled and restorer._backend == "torchops"
    props.gcnArchName = "gfx1031"
    assert remaster._ltx_compile()
    props.gcnArchName = "gfx1030"
    monkeypatch.setenv("KUKKIRI_LTX_COMPILE", "1")
    assert remaster._ltx_compile()


def test_probe_requires_exact_signed_products_and_propagates_oom(monkeypatch):
    cpu = torch.device("cpu")
    monkeypatch.setattr(_rocblas, "int_mm", lambda a, w: a.int() @ w.int().t())
    assert _rocblas.available(cpu)
    monkeypatch.setattr(_rocblas, "int_mm", lambda a, w: a.int() @ w.int().t() + 1)
    assert not _rocblas.available(cpu)

    def fail(error):
        def call(a, w):
            raise error

        return call

    for error in (OSError(), RuntimeError(), AttributeError()):
        monkeypatch.setattr(_rocblas, "int_mm", fail(error))
        assert not _rocblas.available(cpu)
    monkeypatch.setattr(_rocblas, "int_mm", fail(torch.OutOfMemoryError()))
    with pytest.raises(torch.OutOfMemoryError):
        _rocblas.available(cpu)


def test_torchops_budget_does_not_change_the_global_pin_policy(monkeypatch):
    from kukkiri import limits

    monkeypatch.setattr(ltx, "_PIN", [0])
    monkeypatch.delenv("KUKKIRI_PIN_GB", raising=False)
    monkeypatch.delenv("KUKKIRI_LOW_RAM", raising=False)
    monkeypatch.setattr(limits, "ram_pin_budget", lambda: None)
    assert ltx._torchops_pin_budget() == 2**30
    assert ltx._pin_budget() == 0
    monkeypatch.setattr(limits, "ram_pin_budget", lambda: 2**28)
    assert ltx._torchops_pin_budget() == 2**28
    monkeypatch.setenv("KUKKIRI_PIN_GB", "0")
    assert ltx._torchops_pin_budget() == 0
    monkeypatch.delenv("KUKKIRI_PIN_GB")
    monkeypatch.setenv("KUKKIRI_LOW_RAM", "1")
    assert ltx._torchops_pin_budget() == 0


@pytest.mark.parametrize("settings, enabled", [
    ({}, True), ({"version": "ltx-v1.1"}, False), ({"strength": 0.7}, False),
    ({"adapter": "custom.safetensors"}, False), ({"compile": True}, False),
    ({"map_blocks": True}, False), ({"low_memory": True}, False), ({"full_frame": True}, False),
])
def test_torchops_only_for_the_validated_ltx_settings(monkeypatch, tmp_path, settings, enabled):
    pytest.importorskip("ltx_pipelines")
    from kukkiri.weights import lora_path

    def select(device, *, torchops_supported):
        assert torchops_supported is enabled
        raise KeyboardInterrupt

    monkeypatch.setattr(ltx, "_gfx1030_linear", select)
    config = {"version": "ltx-v1.2", "compile": False, "adapter": lora_path(tmp_path, "ltx-v1.2")}
    with pytest.raises(KeyboardInterrupt):
        ltx.LtxRestorer(tmp_path, device="cpu", **(config | settings))


@pytest.mark.parametrize("backend", ["rocblas", "torchops"])
def test_linear_and_small_tail(monkeypatch, backend):
    generator = torch.Generator().manual_seed(17)
    layer = ltx.Int8Linear(64, 32, True, fp32_fallback=True, backend=backend)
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
    original = x.clone()
    weights = layer.weight.clone()
    calls = []

    def direct(q, w):
        assert q.dtype == w.dtype == torch.int8 and q.is_contiguous()
        calls.append(len(q))
        return q.int() @ w.int().t()

    monkeypatch.setattr(_rocblas, "int_mm", direct)
    monkeypatch.setattr(ltx, "_int_mm_ok", lambda _: pytest.fail("unexpected auto probe"))
    got = layer(x)
    assert torch.equal(x, original)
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


def test_fp32_never_dispatches_int8(monkeypatch):
    monkeypatch.setattr(ltx, "_int_mm_ok", lambda _: pytest.fail("unexpected INT8 probe"))
    monkeypatch.setattr(_rocblas, "int_mm", lambda *_: pytest.fail("unexpected rocBLAS call"))
    layer = ltx.Int8Linear(64, 32, False, backend="fp32")
    layer.weight.fill_(2)
    layer.weight_scale.fill_(0.25)
    x = torch.ones((32, 64), dtype=torch.bfloat16)
    assert torch.equal(layer(x), torch.full((32, 32), 32, dtype=x.dtype))


@pytest.mark.parametrize("fail_at", ["load", "restore", "both"])
def test_backend_failures_restart_only_the_current_window(monkeypatch, fail_at):
    r = ltx.LtxRestorer.__new__(ltx.LtxRestorer)
    r._warming, r._backend = True, "torchops"
    loads, released, calls = [], [], []
    first, second, lead = object(), object(), object()

    def load():
        loads.append(r._backend)
        if (fail_at == "load" and r._backend != "fp32") or (fail_at == "both" and r._backend == "rocblas"):
            raise RuntimeError("could not load backend")

    def restore(crops, previous):
        calls.append((r._backend, crops, previous))
        if r._backend != "fp32":
            raise RuntimeError("kernel failed")
        return crops

    monkeypatch.setattr(r, "_load_backend", load)
    monkeypatch.setattr(r, "_release_backend", lambda: released.append(True))
    monkeypatch.setattr(r, "_restore_canvas", restore)
    r._load_with_fallback()
    assert r.restore_canvas(first, lead) is first
    assert r.restore_canvas(second) is second
    assert loads == ["torchops", "rocblas", "fp32"] and len(released) == 2
    expected = {"load": [], "restore": ["torchops", "rocblas"], "both": ["torchops"]}[fail_at]
    assert calls == [(mode, first, lead) for mode in expected + ["fp32"]] + [("fp32", second, None)]


@pytest.mark.parametrize("mode, message", [
    ("torchops", "HIP error: an illegal memory access was encountered"),
    ("rocblas", "the kiyo-ltx adapter is missing"),
    ("fp32", "final backend failed"),
])
def test_fatal_errors_are_propagated(mode, message):
    r = ltx.LtxRestorer.__new__(ltx.LtxRestorer)
    r._backend = mode
    with pytest.raises(RuntimeError, match=message):
        r._advance_backend(RuntimeError(message))
    assert r._backend == mode

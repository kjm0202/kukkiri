import importlib
import shutil
import subprocess

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import kukkiri
from kukkiri import device, ltx
from kukkiri.video_io_sw import FfmpegFrameStore


@pytest.fixture
def rocm(monkeypatch):
    monkeypatch.setenv("KUKKIRI_ROCM", "1")
    monkeypatch.setattr(device, "pick", lambda: device.Device.CUDA)


def _reload(monkeypatch, torch_version, name, env):
    import importlib.metadata as md

    monkeypatch.setattr(md, "version", lambda pkg: torch_version)
    monkeypatch.setattr(kukkiri.os, "name", name)
    for k in ("MIOPEN_DISABLE_CACHE", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    importlib.reload(kukkiri)
    return kukkiri.os.environ.get("MIOPEN_DISABLE_CACHE")


@pytest.mark.parametrize("version, name, env, want", [
    ("2.14.0+rocm10.2.0", "nt", {}, "1"),
    ("2.14.0+rocm10.2.0", "nt", {"MIOPEN_DISABLE_CACHE": "0"}, "0"),
    ("2.14.0+rocm10.2.0", "posix", {}, None),
    ("2.14.0+cu130", "nt", {}, None)])
def test_miopen_cache_is_off_on_amd_windows_only(monkeypatch, version, name, env, want):
    try:
        assert _reload(monkeypatch, version, name, env) == want
    finally:
        monkeypatch.undo()
        importlib.reload(kukkiri)


def test_expandable_segments_warns_on_amd_only(monkeypatch):
    try:
        with pytest.warns(UserWarning, match="expandable_segments"):
            _reload(monkeypatch, "2.14.0+rocm7.2", "posix", {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _reload(monkeypatch, "2.14.0+cu130", "posix", {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    finally:
        monkeypatch.undo()
        importlib.reload(kukkiri)


def test_nothing_is_page_locked_on_amd_windows(monkeypatch, rocm):
    monkeypatch.setattr(ltx.os, "name", "nt")
    monkeypatch.delenv("KUKKIRI_PIN_GB", raising=False)
    monkeypatch.setattr(ltx, "_PIN", [])
    assert ltx._pin_budget() == 0
    monkeypatch.setenv("KUKKIRI_PIN_GB", "4")
    monkeypatch.setattr(ltx, "_PIN", [])
    assert ltx._pin_budget() == 4 << 30


def test_the_pin_budget_is_unchanged_elsewhere(monkeypatch, rocm):
    monkeypatch.delenv("KUKKIRI_PIN_GB", raising=False)
    monkeypatch.delenv("KUKKIRI_LOW_RAM", raising=False)
    monkeypatch.delenv("KUKKIRI_RAM_GB", raising=False)
    monkeypatch.setattr(ltx.os, "name", "posix")
    monkeypatch.setattr(ltx, "_PIN", [])
    assert ltx._pin_budget() > 1 << 40
    monkeypatch.setattr(ltx.os, "name", "nt")
    monkeypatch.delenv("KUKKIRI_ROCM")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(ltx, "_PIN", [])
    assert ltx._pin_budget() > 1 << 40


def test_the_vae_is_tiled_in_time_on_amd_only(monkeypatch):
    pytest.importorskip("ltx_core")
    monkeypatch.setattr(device, "pick", lambda: device.Device.CUDA)
    monkeypatch.delenv("KUKKIRI_ROCM", raising=False)
    monkeypatch.delenv("KUKKIRI_LTX_VAE_TILES", raising=False)
    if torch.version.hip is None:
        assert ltx._vae_tiles() is None
    monkeypatch.setenv("KUKKIRI_ROCM", "1")
    t = ltx._vae_tiles()
    assert (t.frames.tile_size, t.frames.overlap) == (40, 16) and not t.height.tile_size and not t.width.tile_size
    monkeypatch.setenv("KUKKIRI_LTX_VAE_TILES", "0")
    assert ltx._vae_tiles() is None
    monkeypatch.delenv("KUKKIRI_ROCM")
    monkeypatch.setenv("KUKKIRI_LTX_VAE_TILES", "1")
    assert ltx._vae_tiles() is not None


def _restorer(monkeypatch, fail):
    r = ltx.LtxRestorer.__new__(ltx.LtxRestorer)
    r._warming = True
    calls, cleared = [], []

    def canvas(crops, lead):
        calls.append(1)
        if len(calls) <= fail:
            raise torch.OutOfMemoryError("out of memory trying to allocate 10.2 GiB")
        return "ok"

    r._restore_canvas = canvas
    monkeypatch.setattr(ltx.gc, "collect", lambda: cleared.append("gc"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append("cache"))
    return r, calls, cleared


def test_a_clip_that_runs_out_of_gpu_memory_is_tried_once_more(monkeypatch):
    r, calls, cleared = _restorer(monkeypatch, fail=1)
    assert r.restore_canvas([], None) == "ok" and len(calls) == 2 and cleared == ["gc", "cache"]
    r, calls, _ = _restorer(monkeypatch, fail=2)
    with pytest.raises(torch.OutOfMemoryError):
        r.restore_canvas([], None)
    assert len(calls) == 2
    r, calls, cleared = _restorer(monkeypatch, fail=0)
    assert r.restore_canvas([], None) == "ok" and len(calls) == 1 and cleared == []


def test_other_errors_are_not_retried(monkeypatch):
    r = ltx.LtxRestorer.__new__(ltx.LtxRestorer)
    r._warming = True
    calls = []

    def canvas(crops, lead):
        calls.append(1)
        raise RuntimeError("something else")

    r._restore_canvas = canvas
    with pytest.raises(RuntimeError, match="something else"):
        r.restore_canvas([], None)
    assert len(calls) == 1


@pytest.mark.parametrize("gfx103x, compiled, expected", [(True, False, []), (True, True, [96]), (False, False, [96])])
def test_only_eager_gfx103x_skips_cuda_warmup(monkeypatch, gfx103x, compiled, expected):
    monkeypatch.setattr(ltx, "_gfx103x", lambda d: gfx103x)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    restorer = ltx.LtxRestorer.__new__(ltx.LtxRestorer)
    restorer.device, restorer.compiled = torch.device("cuda"), compiled
    calls = []
    restorer._warm_clips = calls.append
    restorer.warm(96)
    assert calls == expected and not getattr(restorer, "_warming", False)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("start, end, stride", [(0, None, 1), (7, 23, 1), (7, None, 1), (6, 25, 2), (5, 25, 2)])
def test_the_ffmpeg_reader_reads_a_range_of_frames(tmp_path, start, end, stride):
    src = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=10:duration=3", "-c:v",
                    "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(src)], check=True)

    def read(**kw):
        store = FfmpegFrameStore(src, budget_bytes=0, min_window=64, **kw)
        frames = [f.numpy() for batch in store.iter_batches() for f in batch]
        assert len(store) == len(frames)
        return frames

    every = read()
    assert len(every) == 30
    want = every[-(-start // stride) * stride : end : stride]
    store = FfmpegFrameStore(src, budget_bytes=0, min_window=64, start=start, end=end, stride=stride)
    assert len(store) == len(want)
    got = read(start=start, end=end, stride=stride)
    assert len(got) == len(want) and all(np.array_equal(a, b) for a, b in zip(got, want))


def test_the_apps_amd_meter_reads_the_largest_card(tmp_path):
    pytest.importorskip("PySide6")
    from kukkiri import gui

    for i, (vendor, vram) in enumerate([("0x1002", 2 << 30), ("0x1002", 16 << 30), ("0x10de", 24 << 30)]):
        d = tmp_path / f"card{i}" / "device"
        d.mkdir(parents=True)
        (d / "vendor").write_text(vendor + "\n")
        (d / "gpu_busy_percent").write_text("37\n")
        (d / "mem_info_vram_total").write_text(f"{vram}\n")
        (d / "mem_info_vram_used").write_text(f"{vram // 4}\n")
    assert gui._amd_card(tmp_path) == tmp_path / "card1" / "device"
    assert gui._amd_card(tmp_path / "none") is None
    m = gui.Meters.__new__(gui.Meters)
    m.gpu, m.psutil, m.amd = None, None, gui._amd_card(tmp_path)
    assert m.text() == "GPU 37%   VRAM 4.3/17 GB"


@pytest.mark.parametrize("arch, enabled", [
    ("gfx1030", True), ("gfx1031:xnack-", True), ("gfx1032", True), ("gfx1036", False), ("gfx1100", False), (None, False)])
def test_gfx103x_uses_the_selected_discrete_architecture(monkeypatch, rocm, arch, enabled):
    from types import SimpleNamespace

    gpu = torch.device("cuda", 1)
    props = {gpu: SimpleNamespace(gcnArchName=arch)}
    monkeypatch.setattr(torch.cuda, "get_device_properties", props.__getitem__)
    assert ltx._gfx103x(gpu) is enabled
    assert not ltx._gfx103x(torch.device("cpu"))
    monkeypatch.setattr(ltx, "rocm", lambda: False)
    assert not ltx._gfx103x(gpu)


def test_int_mm_probe_checks_the_result_and_caches_per_device(monkeypatch):
    monkeypatch.setattr(ltx, "_INT_MM_OK", {})
    monkeypatch.setattr(ltx, "rocm", lambda: False)
    assert ltx._int_mm_ok(torch.device("cpu")) is True
    assert ltx._int_mm_ok(torch.device("cuda", 0)) is True

    monkeypatch.setattr(ltx, "rocm", lambda: True)
    calls = []

    def boom(a, b):
        assert a.is_contiguous() and not b.is_contiguous()
        calls.append(1)
        raise RuntimeError("HIPBLAS_STATUS_INVALID_VALUE")

    zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda shape, device, dtype: zeros(shape, dtype=dtype))
    monkeypatch.setattr(torch, "_int_mm", boom)
    assert ltx._int_mm_ok(torch.device("cuda", 0)) is False
    assert ltx._int_mm_ok(torch.device("cuda", 0)) is False
    assert len(calls) == 1

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch, "_int_mm", lambda a, b: a.int() @ b.int())
    assert ltx._int_mm_ok(torch.device("cuda")) is True
    assert ltx._int_mm_ok(torch.device("cuda", 0)) is False
    monkeypatch.setattr(torch, "_int_mm", lambda a, b: zeros((a.size(0), b.size(1)), dtype=torch.int32))
    assert ltx._int_mm_ok(torch.device("cuda", 2)) is False

    def oom(a, b):
        raise torch.OutOfMemoryError("out of memory")

    monkeypatch.setattr(torch, "_int_mm", oom)
    with pytest.raises(torch.OutOfMemoryError):
        ltx._int_mm_ok(torch.device("cuda", 3))
    assert 3 not in ltx._INT_MM_OK
    monkeypatch.delattr(torch, "_int_mm")
    assert ltx._int_mm_ok(torch.device("cuda", 3)) is False


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("with_lora", [False, True])
@pytest.mark.parametrize("fp32_fallback", [False, True])
def test_int8_linear_dequant_fallback_matches_fp32(monkeypatch, with_bias, with_lora, fp32_fallback):
    monkeypatch.setattr(ltx, "_int_mm_ok", lambda _dev: False)
    torch.manual_seed(42)
    layer = ltx.Int8Linear(16, 24, bias=with_bias, fp32_fallback=fp32_fallback)
    layer.weight.copy_(torch.randint(-100, 100, (24, 16), dtype=torch.int8))
    layer.weight_scale.copy_(torch.rand(24, dtype=torch.float32) * 0.02 + 0.001)
    if with_bias:
        layer.bias.data.copy_(torch.randn(24, dtype=torch.bfloat16) * 0.1)
    if with_lora:
        layer.register_buffer("lora_a", torch.randn(4, 16, dtype=torch.bfloat16) * 0.05)
        layer.register_buffer("lora_b", torch.randn(24, 4, dtype=torch.bfloat16) * 0.05)
        layer.lora_scale = 0.75
    x = torch.randn(32, 16, dtype=torch.bfloat16)
    linear = torch.nn.functional.linear
    operands = []

    def record(rows, w):
        operands.append((rows.dtype, w))
        return linear(rows, w)

    monkeypatch.setattr(torch.nn.functional, "linear", record)
    actual = layer(x)
    dtype = torch.float32 if fp32_fallback else x.dtype
    (input_dtype, weight), = operands
    assert input_dtype == weight.dtype == dtype and layer.weight.dtype == torch.int8
    rounded = layer.weight.bfloat16() * layer.weight_scale.bfloat16()[:, None]
    assert torch.equal(weight, rounded.to(dtype))
    expected = x.float() @ (layer.weight.float() * layer.weight_scale[:, None]).t()
    if with_lora:
        expected = expected + (x.float() @ layer.lora_a.float().t() @ layer.lora_b.float().t()) * layer.lora_scale
    expected = expected.to(torch.bfloat16)
    if with_bias:
        expected = expected + layer.bias
    assert actual.dtype == torch.bfloat16 and actual.shape == (32, 24)
    torch.testing.assert_close(actual.float(), expected.float(), atol=0.1, rtol=0.05)

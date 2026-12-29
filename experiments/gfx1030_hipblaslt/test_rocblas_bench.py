"""CPU checks for the rocBLAS benchmark helpers. GPU checks live in micro.py."""

import pytest
import torch

from experiments.gfx1030_hipblaslt import conv, micro


@pytest.mark.parametrize("mode", ["mm16", "mm32", "conv2d16", "conv2d32"])
def test_convolution_axis_order_and_padding(mode):
    torch.manual_seed(91)
    layer = torch.nn.Conv3d(5, 9, 3, padding=(0, 1, 1))
    x = torch.randn(2, 5, 7, 8, 11)
    ref = layer(x)
    assert conv.replace_conv([layer], mode) == 1
    y = layer(x)
    torch.testing.assert_close(y, ref, rtol=0.003, atol=0.0015)
    assert not conv.eligible(torch.nn.Conv3d(5, 9, 3, padding=(0, 1, 1), stride=2))


@pytest.mark.parametrize("length", [16, 39])
def test_attention_batch_and_head_order(length):
    torch.manual_seed(42)
    b, t, h, w = 2, 39, 4, 16
    q, k, v = [torch.randn(b, r, h * w) for r in (t, length, length)]
    ref = (
        torch.nn.functional.scaled_dot_product_attention(
            *(x.view(b, -1, h, w).transpose(1, 2) for x in (q, k, v))
        )
        .transpose(1, 2)
        .reshape(b, t, h * w)
    )
    got = micro.direct_attention(q, k, v, h, 2, torch.float32, True)
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-5)


def test_quant_zero_and_tie_to_even():
    x = torch.tensor([[0.0] * 7, [254, -1, 1, -3, 3, -5, 5]], dtype=torch.bfloat16)
    saved = x.clone()
    q, s = micro.quant(x)
    assert torch.equal(x, saved)
    assert q.tolist() == [[0] * 7, [127, 0, 0, -2, 2, -2, 2]]
    assert torch.isfinite(s).all() and (s > 0).all()
    q2, s2 = micro.inplace(x)
    assert torch.equal(x, saved) and torch.equal(q, q2) and torch.equal(s, s2)


@pytest.mark.parametrize("chunk", [1, 3, 16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fold_matches_replication_and_time_order(chunk, with_bias):
    from experiments.gfx1030_hipblaslt.fold import replace

    torch.manual_seed(28)
    module = torch.nn.Sequential(torch.nn.Conv3d(3, 8, 3, bias=with_bias, padding=(0, 1, 1)))
    x = torch.randn(2, 3, 7, 10, 14).transpose(-1, -2)
    a = torch.cat([x[:, :, :1], x[:, :, :1], x], 2)
    b = torch.cat([x[:, :, :1], x, x[:, :, -1:]], 2)
    prev = [module(t) for t in (a, b)]
    w = module[0].weight.detach().clone()
    assert replace(module, torch.nn.Identity(), mixed=False, chunk=chunk) == 1
    assert torch.equal(module[0].weight, w)
    for t, ref in zip((a, b), prev, strict=True):
        torch.testing.assert_close(module(t), ref, rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize(
    "spec", ["att16+att32", "base+reuse", "fused+inplace", "fold32+half", "check", "other"]
)
def test_reject_ambiguous_or_unknown_variants(spec, tmp_path):
    from experiments.gfx1030_hipblaslt.variants import install

    with pytest.raises(ValueError):
        install(spec, tmp_path)


def test_unsupported_attention_keeps_default():
    from types import SimpleNamespace

    from experiments.gfx1030_hipblaslt.variants import _supported_attention

    def tensor(t, b=1):
        return SimpleNamespace(ndim=3, shape=(b, t, 4096), dtype=torch.bfloat16, is_cuda=True)

    q, k, v = tensor(6656), tensor(1024), tensor(1024)
    assert _supported_attention(q, k, v, 32)
    assert not _supported_attention(q, k, v, 16)
    assert not _supported_attention(tensor(8192), k, v, 32)
    assert not _supported_attention(q, k, tensor(6656), 32)
    assert not _supported_attention(tensor(6656, 2), k, v, 32)
    q.dtype = torch.float16
    assert not _supported_attention(q, k, v, 32)


def test_unsupported_convolution_unchanged():
    from experiments.gfx1030_hipblaslt.fold import replace

    layer = torch.nn.Sequential(
        torch.nn.Conv3d(3, 8, 3, stride=2, padding=(0, 1, 1)),
        torch.nn.Conv3d(8, 8, 3, groups=8, padding=(0, 1, 1)),
        torch.nn.Conv3d(8, 8, 3, padding=1),
        torch.nn.Conv3d(8, 8, 3, padding=(0, 1, 1), dilation=2),
    )
    assert replace(layer, torch.nn.Identity(), mixed=True) == 0
    assert all(m.forward.__func__ is torch.nn.Conv3d.forward for m in layer)


@pytest.mark.parametrize("shape", [(32, 4096), (768, 128), (8, 17)])
def test_merge_preserves_values_and_keeps_both_inputs_read_only(shape):
    from experiments.gfx1030_hipblaslt.loader import merge_int8
    from kukkiri.ltx import _merge_pair

    torch.manual_seed(50)
    w = torch.randint(-127, 128, shape, dtype=torch.int8)
    scale = torch.rand(shape[0])
    delta = torch.randn(*shape)
    delta[0].zero_()
    scale[0] = 0
    before = [t.clone() for t in (w, scale, delta)]
    state = {"q.weight": w.clone(), "q.weight_scale": scale.clone()}
    _merge_pair(state, "q", delta, torch.device("cpu"))
    nw, ns = merge_int8(w, scale, delta, torch.device("cpu"))
    assert torch.equal(nw, state["q.weight"]) and torch.equal(ns, state["q.weight_scale"])
    for actual, source in zip((w, scale, delta), before, strict=True):
        assert torch.equal(actual, source)


def test_mapped_merge_assigns_fresh_storage(monkeypatch):
    from collections import Counter

    from experiments.gfx1030_hipblaslt import loader
    from kukkiri import ltx

    # Keep the originals for monkeypatch's cleanup after this process-wide override.
    monkeypatch.setattr(ltx, "_read_to_device", ltx._read_to_device)
    monkeypatch.setattr(ltx, "_merge_pair", ltx._merge_pair)
    stats = Counter()
    loader.install(stats, use_mapping=True, check=True)
    w = torch.zeros(16, 8, dtype=torch.int8)
    s = torch.ones(16)
    state = {"x.weight": w, "x.weight_scale": s}
    ltx._merge_pair(state, "x", torch.randn(16, 8), torch.device("cpu"))
    assert stats["merged_checked"] == 1
    assert state["x.weight"].data_ptr() != w.data_ptr() and state["x.weight_scale"].data_ptr() != s.data_ptr()
    assert not w.any() and s.eq(1).all()


@pytest.mark.parametrize("group", [1, 2, 4])
def test_packed_heads_match_direct_without_overwriting_inputs(group):
    torch.manual_seed(82)
    ts = [torch.randn(1, n, 64) for n in (37, 19, 19)]
    snapshots = [x.clone() for x in ts]
    ref = micro.direct_attention(*ts, 4, group, torch.float32, True)
    out = micro.packed_attention(*ts, 4, group, torch.float32)
    torch.testing.assert_close(out, ref)
    assert all(torch.equal(x, old) for x, old in zip(ts, snapshots, strict=True))


def test_aggregate_omits_interrupted_and_check_runs(tmp_path):
    import csv
    import json

    from experiments.gfx1030_hipblaslt.aggregate import run

    with (tmp_path / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        for i, (series, mode, seconds) in enumerate(
            [("base", "base", 10), ("base", "base", 300), ("base", "base", 12), ("verify", "att32+check", 20)],
            1,
        ):
            name = f"{series}-72-{i}"
            counts = {"5120x4096x32": 192}
            data = dict(
                frames=72,
                samples=100,
                variant=mode,
                backend="rocblas",
                float_calls={},
                canvas_seconds=seconds,
                eligible_linear=counts,
                int8_calls=counts,
            )
            (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
            row = dict(
                name=name,
                variant=mode,
                frames=72,
                cli_s=seconds,
                ltx_s=seconds,
                wall_s=seconds,
                before_model="",
                denoise="",
                after_model="",
                alloc_gib=1,
                reserved_gib=2,
                pdh_gib=3,
                eligible=192,
                int8=192,
                ssim=0.85,
                psnr=26,
                crop_ssim=0.84,
                crop_psnr=25,
                temporal_mae=4,
                vs_base_ssim=1,
                worst_base_frame=0,
            )
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    (tmp_path / "exclusions.json").write_text(json.dumps({"base-72-2": "suspended"}), encoding="utf-8")
    run(tmp_path)
    with (tmp_path / "groups.csv").open(encoding="utf-8") as f:
        base, checked = csv.DictReader(f)
    assert base["runs"] == "2" and float(base["ltx_s"]) == 11
    assert checked["kind"] == "verification" and checked["ltx_reduction_pct"] == ""
    with (tmp_path / "details.csv").open(encoding="utf-8") as f:
        details = list(csv.DictReader(f))
    assert details[1]["kind"] == "excluded" and details[1]["exclusion"] == "suspended"
    (tmp_path / f"{name}.json").write_text(json.dumps({**data, "int8_calls": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing direct"):
        run(tmp_path)


def test_power_request_restored_after_exception(monkeypatch):
    from types import SimpleNamespace

    from experiments.gfx1030_hipblaslt import run

    calls = []

    def state(value):
        calls.append(value)
        return 0x80000000

    monkeypatch.setattr(run, "sys", SimpleNamespace(platform="win32"))
    import ctypes

    monkeypatch.setattr(
        ctypes, "WinDLL", lambda *a, **kw: SimpleNamespace(SetThreadExecutionState=state), raising=False
    )
    with pytest.raises(RuntimeError), run.active_benchmark():
        raise RuntimeError("child failed")
    assert calls == [0x80000001, 0x80000000]


@pytest.mark.parametrize(
    "preset,attention,uses_hiprtc",
    [
        ("balanced", "att32", True),
        ("speed", "pack16", True),
        ("lite", "att32", False),
        ("torchops", "att32", False),
        ("origvae", "att32", True),
    ],
)
def test_preset_keeps_int8_coverage(preset, attention, uses_hiprtc):
    from experiments.gfx1030_hipblaslt.variants import expand

    explicit = expand(preset)
    options = set(explicit.split("+"))
    assert expand(explicit) == explicit
    assert {"reuse", attention} <= options
    assert ("foldmixed" in options) == (preset != "origvae")
    if preset != "lite":
        assert {"stage", "mapmerge", "prefetch"} <= options
    if not uses_hiprtc:
        assert "inplace" in options
    assert "small" not in options and "check" not in options and "tuned" not in options
    assert ("fused" in options) == uses_hiprtc
    assert ("epilogue" in options) == uses_hiprtc


def test_isolated_database_snapshot_tracks_find_records(tmp_path):
    from experiments.gfx1030_hipblaslt.run import db_sizes

    assert db_sizes(tmp_path) == {}
    (tmp_path / "model.ufdb.txt").write_bytes(b"record")
    (tmp_path / "other.txt").write_bytes(b"ignore")
    assert db_sizes(tmp_path) == {"model.ufdb.txt": 6}

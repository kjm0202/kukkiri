import pytest

torch = pytest.importorskip("torch")

from kukkiri import _gfx1030_load as loader


@pytest.mark.parametrize("capacity", [None, 11, 12, 64])
def test_merge_preserves_source_and_owns_results(capacity):
    # Writable views stand in for mapped weights so a stray write fails an
    # assertion instead of crashing the test process.
    old = torch.tensor([0, 0, 0, 0, 127, 1, 3, -3, -128, 32, -11, 7], dtype=torch.int8).view(3, 4)
    scale = torch.tensor([1.0, 1.0, 0.003])
    state = {"q.weight": old, "q.weight_scale": scale}
    before = old.clone(), scale.clone()
    delta = torch.tensor([[0., 0., 0., 0.], [0., -0.5, -1.5, 1.5], [0.1, 0.2, -0.9, 1.3]])
    full = old.float() * scale[:, None] + delta
    expected_scale = full.abs().amax(1).clamp_min(1e-12) / 127.0
    expected = (full / expected_scale[:, None]).round().clamp(-127, 127).to(torch.int8)

    buffer = None if capacity is None else torch.full((capacity,), -128, dtype=torch.int8)
    loader.merge_pair(state, "q", delta, torch.device("cpu"), buffer)
    if buffer is not None:
        if capacity >= old.numel():
            assert torch.equal(buffer[:old.numel()], expected.flatten())
        else:
            assert (buffer == -128).all()
        buffer.zero_()
    for key, source, original, want in zip(("q.weight", "q.weight_scale"), (old, scale),
                                           before, (expected, expected_scale), strict=True):
        assert torch.equal(source, original)
        assert state[key].data_ptr() != source.data_ptr()
        torch.testing.assert_close(state[key], want, rtol=0, atol=0)


@pytest.mark.parametrize("scale", [None, torch.ones(2, dtype=torch.float16), torch.ones(1)])
def test_invalid_scales_are_rejected_before_merge(scale):
    state = {"q.weight": torch.zeros((2, 3), dtype=torch.int8)}
    if scale is not None:
        state["q.weight_scale"] = scale
    with pytest.raises(ValueError, match="per-row FP32 scales for q"):
        loader.merge_pair(state, "q", torch.zeros(2, 3), torch.device("cpu"), None)


def test_pinning_failure_logs_and_allows_direct_transfers(monkeypatch, caplog):
    def refuse(size, *, device, dtype, pin_memory):
        assert size == 64 * 2**20 and device == "cpu" and dtype == torch.int8 and pin_memory
        raise RuntimeError("pinning refused")

    monkeypatch.setattr(torch, "empty", refuse)
    assert loader.staging_buffer() is None
    assert "pinning refused" in caplog.text


@pytest.mark.parametrize("pin", [False, True])
def test_merge_from_a_read_only_mapping_matches_normal_loading(monkeypatch, tmp_path, pin):
    from safetensors.torch import save_file

    from kukkiri import ltx

    cpu = torch.device("cpu")
    model, adapter = tmp_path / "w.safetensors", tmp_path / "a.safetensors"
    source = {"q.weight": torch.arange(-16, 16, dtype=torch.int8).reshape(4, 8),
              "q.weight_scale": torch.tensor([0.2, 0.3, 0.02, 0.1])}
    save_file(source, str(model))
    save_file({"diffusion_model.q.lora_A.weight": torch.arange(8).float().view(1, 8),
               "diffusion_model.q.lora_B.weight": torch.arange(4).float().view(4, 1)}, str(adapter))
    before = model.read_bytes()
    mapped = ltx._read_to_device(model, cpu, lambda _: True, mapped=True)
    original = mapped["q.weight"]
    expected = {k: v.clone() for k, v in source.items()}
    ltx._merge_adapter(expected, adapter, 1.0, cpu)
    monkeypatch.setattr(ltx, "_torchops_pin_budget", lambda: loader.STAGING_BYTES if pin else 0)

    def allocate():
        assert pin
        return torch.empty(32, dtype=torch.int8)

    monkeypatch.setattr(loader, "staging_buffer", allocate)
    ltx._merge_adapter(mapped, adapter, 1.0, cpu, torchops=True)
    assert model.read_bytes() == before and torch.equal(original, source["q.weight"])
    assert mapped["q.weight"].data_ptr() != original.data_ptr()
    for key in expected:
        assert torch.equal(mapped[key], expected[key])

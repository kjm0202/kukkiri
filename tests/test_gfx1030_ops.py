"""Exercise the gfx1030 PyTorch math and dispatch without a GPU or ltx_core."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from kukkiri import _gfx1030 as ops


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_quantize_preserves_input(dtype):
    x = torch.tensor([[0, 0, 0], [-3.2, 0.7, 2.9]], dtype=dtype)
    before = x.clone()
    scale = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
    q, s = ops.quantize(object(), x, x)
    assert torch.equal(q, (before.float() / scale).round().clamp(-127, 127).to(torch.int8))
    assert torch.equal(s, scale)
    assert torch.equal(x, before)


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q, self.to_k, self.to_v = (torch.nn.Identity() for _ in range(3))
        self.to_out = torch.nn.Identity()
        self.attention_function = lambda *args, **kwargs: (args, kwargs)

    def forward(self, x, context, switch):
        q = ops.quantize(self.to_q, x, x)[0]
        k = ops.quantize(self.to_k, context, context)[0]
        switch()
        v = ops.quantize(self.to_v, context, context)[0]
        out = ops.quantize(self.to_out, x, x)[0]
        return q, k, v, out


def test_projection_scope(monkeypatch):
    model = Attention()
    ops.install_attention(model)
    x = torch.ones(2, 3)
    q, k, v, out = model(x, x, lambda: None)
    assert q is k is v and out is not q
    q2, k2, v2, _ = model(x, x.clone(), lambda: None)
    assert q2 is not q and q2 is not k2 and k2 is v2

    stream = SimpleNamespace(cuda_stream=1)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    proxy = SimpleNamespace(is_cuda=True, device="cuda")
    # Use CPU rows with a stand-in for the source tensor on two streams.
    def check_streams():
        a = ops.quantize(model.to_q, proxy, x)[0]
        assert ops.quantize(model.to_v, proxy, x)[0] is a
        stream.cuda_stream = 2
        assert ops.quantize(model.to_k, proxy, x)[0] is not a
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        model(x, x, check_streams)
    assert ops._inputs.get() is None


def test_attention_fallback_and_dispatch(monkeypatch):
    model = Attention()
    ops.install_attention(model)
    monkeypatch.setattr(ops, "_direct_attention", lambda *args: "direct")

    def video(tokens):
        return SimpleNamespace(shape=(1, tokens, 4096), ndim=3, is_cuda=True, device="cuda", dtype=torch.bfloat16)

    q, k = video(5120), video(1024)
    assert model.attention_function(q, k, k, 32) == "direct"
    assert model.attention_function(q, k, k, 32, mask=True) == ((q, k, k, 32), {"mask": True})
    other = video(4096)
    assert model.attention_function(other, k, k, 32) == ((other, k, k, 32), {})


@pytest.mark.parametrize("length", [5, 7])
def test_two_head_groups(length):
    generator = torch.Generator().manual_seed(42)
    q, k, v = [torch.randn(1, n, 32, generator=generator).bfloat16() for n in (5, length, length)]
    expected = F.scaled_dot_product_attention(*(x.float().view(1, -1, 4, 8).transpose(1, 2) for x in (q, k, v)))
    actual = ops._direct_attention(q, k, v, 4)
    torch.testing.assert_close(actual, expected.transpose(1, 2).reshape_as(q).bfloat16())


@pytest.mark.parametrize("bias", [False, True])
def test_fold_across_chunk_boundary(bias):
    conv = torch.nn.Conv3d(2, 3, 3, padding=(0, 1, 1), bias=bias)
    x = torch.randn(2, 2, 13, 4, 5)
    expected = conv(x)
    assert ops.install_vae(conv, torch.nn.Identity()) == 1
    torch.testing.assert_close(ops._folded_conv(conv, x, torch.float32), expected)
    torch.testing.assert_close(conv(input=x), expected)


def test_mixed_vae_dispatch(monkeypatch):
    def layer(**kwargs):
        return torch.nn.Conv3d(2, 2, 3, padding=(0, 1, 1), dtype=torch.bfloat16, **kwargs)

    encoder = torch.nn.Module()
    encoder.down_blocks = torch.nn.ModuleList([torch.nn.Sequential(layer()) for _ in range(6)])
    decoder = torch.nn.Sequential(layer(), layer(groups=2), layer(stride=2), layer(padding_mode="reflect"))
    assert ops.install_vae(encoder, decoder) == 7
    monkeypatch.setattr(ops, "_folded_conv", lambda conv, x, dtype: dtype)
    x = SimpleNamespace(is_cuda=True, ndim=5, shape=(1, 2, 3, 4, 5), device=torch.device("cpu"), dtype=torch.bfloat16)
    assert encoder.down_blocks[4](x) == torch.float16
    assert encoder.down_blocks[5](x) == torch.float32
    assert decoder[0](x) == torch.float16

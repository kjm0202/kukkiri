"""Benchmark-only overrides. Each run uses one fresh process."""

import os
from collections import Counter
from contextvars import ContextVar

import torch

from kukkiri import _rocblas, ltx

# Public shortcuts resolve to the same explicit options saved in trial JSON.
PRESETS = {
    "balanced": "mapmerge+stage+fused+epilogue+reuse+att32+foldmixed+prefetch",
    "speed": "mapmerge+stage+fused+epilogue+reuse+pack16+foldmixed+prefetch",
    "lite": "mapmerge+inplace+reuse+att32+foldmixed",
    "torchops": "mapmerge+stage+inplace+reuse+att32+foldmixed+prefetch",
    "origvae": "mapmerge+stage+fused+epilogue+reuse+att32+prefetch",
}


def expand(spec):
    return PRESETS.get(spec, spec)


def _group(selected, items):
    chosen = selected.intersection(items)
    if len(chosen) > 1:
        raise ValueError(f"conflicting variants: {sorted(chosen)}")
    return next(iter(chosen), None)


def _supported_attention(q, k, v, heads):
    # Single-video shapes measured on the 512px LTX canvas. Preserve the
    # original slice budget for any new shape, dtype or batch size.
    return (
        heads == 32
        and all(x.ndim == 3 and x.is_cuda and x.dtype == torch.bfloat16 for x in (q, k, v))
        and q.shape[0] == 1
        and q.shape[-1] == 4096
        and k.shape == v.shape
        and k.shape[0] == 1
        and k.shape[-1] == 4096
        and q.shape[1] in (2048, 5120, 6656)
        and k.shape[1] in (q.shape[1], 1024)
    )


def install(spec, folder):
    selected = set(spec.split("+"))
    allowed = {
        "base",
        "inplace",
        "reuse",
        "fused",
        "epilogue",
        "small",
        "mapped",
        "lora16",
        "lora32",
        "copy8",
        "mapmerge",
        "stage",
        "prefetch",
        "keep12",
        "att32",
        "att16",
        "pack16",
        "tiles48",
        "tiles56",
        "tiles64",
        "conv16",
        "conv32",
        "first",
        "last",
        "half",
        "mm16",
        "mm32",
        "conv2d16",
        "conv2d32",
        "foldmixed",
        "foldmixed16",
        "fold32",
        "foldbf16",
        "tuned",
        "check",
    }
    if not selected <= allowed:
        raise ValueError(f"unknown variants: {selected - allowed}")
    if "base" in selected and len(selected) > 1:
        raise ValueError("base must be used alone")
    if "check" in selected and not selected.intersection(
        ("att16", "att32", "pack16", "fused", "reuse", "inplace", "copy8", "mapmerge")
    ):
        raise ValueError("check needs an attention or quantization experiment")
    if "epilogue" in selected and "fused" not in selected:
        raise ValueError("epilogue requires fused")
    _group(selected, ("fused", "inplace"))
    loader = _group(selected, ("mapped", "copy8", "mapmerge"))
    adapter = _group(selected, ("lora16", "lora32"))
    if adapter and (loader != "mapped" or "fused" not in selected):
        raise ValueError("Use mapped+fused when measuring the unmerged adapter math")
    tiles = _group(selected, ("tiles48", "tiles56", "tiles64"))
    vae = _group(
        selected,
        (
            "conv16",
            "conv32",
            "first",
            "last",
            "half",
            "mm16",
            "mm32",
            "conv2d16",
            "conv2d32",
            "foldmixed",
            "foldmixed16",
            "fold32",
            "foldbf16",
        ),
    )
    att = _group(selected, ("att32", "att16", "pack16"))
    info = Counter()
    if selected == {"base"}:
        return info
    if "stage" in selected and loader not in ("copy8", "mapmerge"):
        raise ValueError("stage requires copy8 or mapmerge")
    if "prefetch" in selected:
        if loader != "mapmerge":
            raise ValueError("Use mapmerge to reserve the pinning budget for streamed blocks")
        # The mapped reader does not pin any checkpoint tensors. Leave a bounded
        # host budget for the two reusable block buffers in _Prefetch.buffered.
        os.environ["KUKKIRI_PIN_GB"] = "1"
        os.environ["KUKKIRI_LTX_PREFETCH"] = "1"
    if "keep12" in selected:
        os.environ["KUKKIRI_LTX_RESIDENT_BLOCKS"] = "12"
        os.environ.setdefault("KUKKIRI_FRAME_BUDGET_GB", "2")
        os.environ.setdefault("KUKKIRI_PRIMARY_BATCH", "1")
    if loader in ("copy8", "mapmerge"):
        from experiments.gfx1030_hipblaslt.loader import install as change_loader

        change_loader(
            info, use_mapping=loader == "mapmerge", check="check" in selected, stage="stage" in selected
        )
    if tiles:
        ltx.VAE_TILE_FRAMES = int(tiles[5:])
    if "fused" in selected:
        from experiments.gfx1030_hipblaslt import fused

        fused.prepare()
    if "tuned" in selected:
        from experiments.gfx1030_hipblaslt.tuned import install as tune

        tune(folder / "tuned.json")
    original = ltx.Int8Linear.forward
    scope = ContextVar("attention_inputs", default=None)

    def quantize(rows):
        info["quantizations"] += 1
        if "fused" in selected and rows.dtype == torch.bfloat16:
            return fused.quantize(rows.contiguous())
        scale = rows.abs().amax(-1, keepdim=True).float().clamp_min(1e-8) / 127.0
        if "inplace" in selected:
            return rows.to(torch.float32, copy=True).div_(scale).round_().clamp_(-127, 127).to(
                torch.int8
            ), scale
        return (rows.float() / scale).round().clamp(-127, 127).to(torch.int8), scale

    def forward(self, x):
        count = x.numel() // x.shape[-1]
        if self.backend != "rocblas" or not 16 < count <= self.ROWS:
            return original(self, x)
        rows = x.reshape(count, -1)
        if "small" in selected and self.out_features <= 64:
            info["small_calls"] += 1
            w = self.weight.to(rows.dtype).mul_(self.weight_scale.to(rows.dtype)[:, None])
            y = torch.nn.functional.linear(rows.half(), w.half()).to(x.dtype)
        else:
            cache = scope.get() if getattr(self, "_share_q", False) else None
            if cache is None:
                q, s = quantize(rows)
            else:
                key = (id(x), torch.cuda.current_stream(x.device).cuda_stream)
                if key in cache:
                    info["reuse_hits"] += 1
                else:
                    cache[key] = (x, quantize(rows))
                q, s = cache[key][1]
            if "check" in selected:
                from experiments.gfx1030_hipblaslt.micro import quant

                qref, sref = quant(rows)
                info["q_checked"] += 1
                info["q_errors"] += int(not torch.equal(q, qref))
                info["scale_errors"] += int(not torch.equal(s, sref))
                del qref, sref
            z = _rocblas.int_mm(q.contiguous(), self.weight)
            if (
                "epilogue" in selected
                and x.dtype == torch.bfloat16
                and self.lora_a is None
                and (self.bias is None or (self.bias.dtype == x.dtype and self.bias.is_contiguous()))
            ):
                y = fused.dequantize(z, s, self.weight_scale, bf16=True, bias=self.bias)
                info["epilogue_calls"] += 1
                if "check" in selected:
                    expected = (z.float() * s * self.weight_scale).to(x.dtype)
                    if self.bias is not None:
                        expected = expected + self.bias
                    info["epilogue_errors"] += int(not torch.equal(y, expected))
                return y.reshape(*x.shape[:-1], self.out_features)
            if "fused" in selected:
                y = fused.dequantize(z, s, self.weight_scale)
                info["fused_dequant"] += 1
            elif "inplace" in selected:
                y = z.float().mul_(s).mul_(self.weight_scale)
            else:
                y = z.float() * s * self.weight_scale
            if "check" in selected:
                info["dequant_errors"] += int(not torch.equal(y, z.float() * s * self.weight_scale))
            del z
        if self.lora_a is not None:
            if adapter:
                math_type = torch.float16 if adapter == "lora16" else torch.float32
                a, b = self.lora_a.to(math_type), self.lora_b.to(math_type)
                delta = rows.to(math_type) @ a.t() @ b.t()
                if "check" in selected:
                    if not torch.isfinite(delta).all():
                        raise RuntimeError("Nonfinite unmerged adapter")
                    ref = (rows.to(self.lora_a.dtype) @ self.lora_a.t() @ self.lora_b.t()).float()
                    rel = ((delta.float() - ref).norm() / ref.norm().clamp_min(1e-12)).item()
                    info["adapter_max_relative_l2"] = max(rel, info["adapter_max_relative_l2"])
                info["adapter_calls"] += 1
                y = y.float().add_(delta, alpha=self.lora_scale)
            else:
                y = (
                    y.float()
                    + (rows.to(self.lora_a.dtype) @ self.lora_a.t() @ self.lora_b.t()).float() * self.lora_scale
                )
        y = y.to(x.dtype)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*x.shape[:-1], self.out_features)

    def wrap(fn):
        def call(*a, **kw):
            token = scope.set({})
            try:
                return fn(*a, **kw)
            finally:
                scope.reset(token)

        return call

    if selected.intersection(("inplace", "reuse", "fused", "small")):
        ltx.Int8Linear.forward = forward
    init = ltx.LtxRestorer.__init__

    def setup(self, *a, **kw):
        if "mapped" in selected:
            from inspect import signature

            bound = signature(init).bind(self, *a, **kw)
            bound.apply_defaults()
            options = bound.arguments
            from kukkiri.weights import lora_path

            if (
                options["version"] != "ltx-v1.2"
                or options["adapter"] not in (None, lora_path(options["weights_dir"], options["version"]))
                or options["strength"] != 1.0
            ):
                raise ValueError("Mapped trial is scoped to the standard ltx-v1.2 adapter")
            # Kukkiri keeps LoRA unmerged on mapped blocks. This changes numerics.
            options["map_blocks"] = True
            init(*bound.args, **bound.kwargs)
            info["mapped"] = int(self.map_blocks)
            info["unmerged_layers"] = sum(
                isinstance(layer, ltx.Int8Linear) and layer.lora_a is not None for layer in self.model.modules()
            )
        else:
            init(self, *a, **kw)
        if "prefetch" in selected or "keep12" in selected:
            from kukkiri import health

            info["pinned_bytes"] = health.pinned["bytes"]
            info["resident_blocks"] = self.resident_blocks
        if "reuse" in selected:
            from ltx_core.model.transformer.attention import Attention

            for mod in self.model.modules():
                if isinstance(mod, Attention):
                    for name in ("to_q", "to_k", "to_v", "to_gate_logits"):
                        layer = getattr(mod, name, None)
                        if isinstance(layer, ltx.Int8Linear):
                            layer._share_q = True
                    mod.forward = wrap(mod.forward)
        if att:
            from experiments.gfx1030_hipblaslt.micro import (
                direct_attention,
                packed_attention,
            )

            def wrap_attention(original_attention):
                def attention(q, k, v, heads, *args, **kwargs):
                    if args or kwargs or not _supported_attention(q, k, v, heads):
                        info["attention_original"] += 1
                        return original_attention(q, k, v, heads, *args, **kwargs)
                    info["attention_calls"] += 1
                    if att == "pack16":
                        out = packed_attention(q, k, v, heads, 4, torch.float16)
                    else:
                        dt = torch.float16 if att == "att16" else torch.float32
                        out = direct_attention(q, k, v, heads, 2, dt, True)
                    if "check" in selected:
                        expected = original_attention(q, k, v, heads)
                        info["attention_checked"] += 1
                        if not torch.equal(out, expected):
                            rel = ((out.float() - expected.float()).norm() / expected.float().norm()).item()
                            info["attention_diffs"] += 1
                            info["attention_max_relative_l2"] = max(rel, info["attention_max_relative_l2"])
                    return out

                return attention

            for mod in self.model.modules():
                if callable(getattr(mod, "attention_function", None)):
                    mod.attention_function = wrap_attention(mod.attention_function)
        if vae:
            from experiments.gfx1030_hipblaslt.vae_probe import change_conv

            if vae == "half":
                self.vae_dtype = torch.float16
                ltx._fp16_vae(self.encoder.half(), self.decoder.half())
            else:
                count = change_conv((self.encoder, self.decoder), vae)
                if vae.startswith("fold"):
                    if not count:
                        raise RuntimeError("No compatible VAE convolutions")
                    info["folded_layers"] += count

    ltx.LtxRestorer.__init__ = setup
    return info

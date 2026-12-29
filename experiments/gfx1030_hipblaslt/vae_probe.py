"""Isolated VAE replay with deterministic 512x512 input and per-convolution timing."""

import argparse
import csv
import gc
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kukkiri import ltx


def change_conv(modules, mode):
    if mode.startswith("fold"):
        from experiments.gfx1030_hipblaslt.fold import replace

        return replace(
            *modules,
            mixed="mixed" in mode,
            chunk=16 if mode in ("foldmixed16", "foldbf16") else 8,
            native=mode == "foldbf16",
        )
    if mode in ("mm16", "mm32", "conv2d16", "conv2d32"):
        from experiments.gfx1030_hipblaslt.conv import replace_conv

        replace_conv(modules, mode)
        return
    for root in modules:
        for m in root.modules():
            if not isinstance(m, torch.nn.Conv3d):
                continue
            if mode in ("first", "last"):
                fmt = torch.contiguous_format if mode == "first" else torch.channels_last_3d
                m.weight.data = m.weight.data.contiguous(memory_format=fmt)
            if mode in ("conv16", "conv32"):
                dtype = torch.float16 if mode == "conv16" else torch.float32
                m.to(dtype)

                def call(x, op=m.forward, dtype=dtype):
                    return op(x.to(dtype)).to(x.dtype)

                m.forward = call


def load_vae(weights, mode):
    from ltx_core.model.video_vae.memory_efficient_decode import (
        disable_memory_efficient_decode,
    )
    from ltx_pipelines.utils.blocks import ImageConditioner, VideoDecoder

    dtype = torch.float16 if mode == "half" else torch.bfloat16
    dev = torch.device("cuda", 0)
    enc = ImageConditioner(str(weights), dtype, dev)._encoder_builder.build(device=dev, dtype=dtype).eval()
    dec = VideoDecoder(str(weights), dtype, dev)._prepared_builder().build(device=dev, dtype=dtype)
    dec = disable_memory_efficient_decode(dec.eval())
    if mode == "half":
        ltx._fp16_vae(enc, dec)
    change_conv((enc, dec), mode)
    return enc, dec, dtype


def instrument(root, name, events):
    def hook(layer):
        func = layer.forward

        def call(x):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            out = func(x)
            end.record()
            events.append(
                (
                    name,
                    tuple(x.shape),
                    tuple(layer.weight.shape),
                    str(layer.weight.dtype),
                    int(x.is_contiguous(memory_format=torch.channels_last_3d)),
                    int(layer.weight.is_contiguous(memory_format=torch.channels_last_3d)),
                    start,
                    end,
                )
            )
            return out

        layer.forward = call

    for m in root.modules():
        if isinstance(m, torch.nn.Conv3d):
            hook(m)


def timed(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    x = fn()
    torch.cuda.synchronize()
    return x, time.perf_counter() - t, torch.cuda.max_memory_allocated() / 2**30


@torch.inference_mode()
def run(args, video, mode, reference, writer):
    enc, dec, dtype = load_vae(args.weights, mode)
    events = []
    instrument(enc, "encode", events)
    instrument(dec, "decode", events)
    x = video.to(dtype)
    for i in range(args.reps):
        events.clear()
        latent, et, em = timed(lambda: enc(x))
        g = torch.Generator(device="cuda").manual_seed(42)
        y, dt, dm = timed(lambda latent=latent, g=g: next(dec.decode_video(latent.to(dtype), None, g)))
        if not torch.isfinite(y).all() or not torch.isfinite(latent).all():
            raise RuntimeError("nonfinite VAE")
        if reference is None:
            reference = (latent.float(), y.float())
        rel = float((latent.float() - reference[0]).norm() / reference[0].norm())
        mae = float((y.float() - reference[1]).abs().mean()) * 255
        print(f"{mode},{i},{et:.4f},{dt:.4f},{em:.3f},{dm:.3f},{rel:.6f},{mae:.6f}", flush=True)
        for tag, sh, w, d, il, wl, a, b in events:
            writer.writerow(
                [mode, i, tag, "x".join(map(str, sh)), "x".join(map(str, w)), d, il, wl, a.elapsed_time(b)]
            )
        del latent, y
    return reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument("details", type=Path)
    p.add_argument("--frames", type=int, default=17)
    p.add_argument("--modes", nargs="+", default=["base", "conv16", "conv32", "half", "first", "last"])
    p.add_argument("--reps", type=int, default=2)
    args = p.parse_args()
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1030":
        raise RuntimeError("Expected gfx1030")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(args.video),
        "-vf",
        "crop=512:512",
        "-frames:v",
        str(args.frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    a = np.frombuffer(subprocess.check_output(cmd), dtype=np.uint8).copy().reshape(args.frames, 512, 512, 3)
    video = (torch.from_numpy(a).cuda().float() / 127.5 - 1).bfloat16().permute(3, 0, 1, 2)[None]
    reference = None
    print("mode,iter,enc_s,dec_s,enc_gib,dec_gib,latent_l2,mae255", flush=True)
    with args.details.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "iter", "stage", "input", "weight", "dtype", "x_last", "w_last", "ms"])
        for mode in args.modes:
            try:
                reference = run(args, video, mode, reference, writer)
            except RuntimeError as e:
                print(f"{mode} FAILED {e}", file=sys.stderr, flush=True)
            f.flush()
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

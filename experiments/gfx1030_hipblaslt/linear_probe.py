"""Time whole Int8Linear calls with identical synthetic tensors, excluding adapter and bias."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["rocblas"])
    parser.add_argument("shapes", nargs="+", type=Path)
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    os.environ.pop("HIPBLASLT_TENSILE_LIBPATH", None)
    os.environ.pop("ROCBLAS_USE_HIPBLASLT", None)
    os.environ["KUKKIRI_GFX1030_LINEAR"] = args.backend
    os.environ["ROCBLAS_USE_HIPBLASLT"] = "0"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import torch
    from kukkiri import ltx

    torch.manual_seed(43)
    torch.set_grad_enabled(False)
    device = torch.device("cuda", 0)
    if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1030":
        raise RuntimeError("Expected gfx1030")
    backend = ltx._gfx1030_linear(device)
    entries = set()
    for path in args.shapes:
        entries.update(json.loads(path.read_text())["eligible_linear"])
    print("backend,m,k,n,median_ms,sampled_relative_l2", flush=True)
    for m, k, n in sorted(tuple(map(int, key.split("x"))) for key in entries):
        layer = ltx.Int8Linear(k, n, False, fp32_fallback=True, backend=backend).to(device)
        layer.weight.random_(-127, 128)
        layer.weight_scale.uniform_(0.00001, 0.00051)
        x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
        y = layer(x)
        if y.shape != (m, n) or y.dtype != x.dtype or not torch.isfinite(y).all():
            raise RuntimeError(f"Invalid output for {m}x{k}x{n}")
        # Sample the entire range and compare with a CPU FP32 linear reference.
        rows = torch.linspace(0, m-1, 32, device=device).long()
        cols = torch.linspace(0, n-1, min(n, 32), device=device).long()
        lhs = x[rows].cpu().float()
        rhs = layer.weight[cols].cpu().float() * layer.weight_scale[cols].cpu()[:, None]
        ref = lhs @ rhs.t()
        sample = y[rows[:, None], cols].cpu().float()
        err = (sample-ref).norm().item() / ref.norm().item()
        if err > 0.05:
            raise RuntimeError(f"Large synthetic relative L2 error {err}")
        del y
        times = []
        torch.cuda.synchronize()
        for _ in range(args.reps):
            start = perf_counter()
            y = layer(x)
            torch.cuda.synchronize()
            times.append((perf_counter()-start)*1000)
            del y
        print(f"{args.backend},{m},{k},{n},{median(times):.4f},{err:.7f}", flush=True)
        del layer, x


if __name__ == "__main__":
    main()

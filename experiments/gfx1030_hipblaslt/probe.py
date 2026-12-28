"""Check rocBLAS TN INT8 against independent CPU references before running LTX."""

import argparse
import json
import os
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np


def verify(x, w, y):
    # Full comparison on small matrices. For large shapes, project every result row
    # onto two signed vectors using independent CPU int64 arithmetic, then check
    # selected entries directly, including the first and last rows/columns.
    a, b, c = (v.cpu().numpy() for v in (x, w, y))
    if c.dtype != np.int32 or c.shape != (len(a), len(b)):
        raise ValueError((c.dtype, c.shape))
    if max(a.shape + b.shape) <= 512:
        np.testing.assert_array_equal(c, a.astype(np.int32) @ b.astype(np.int32).T)
        return
    rng = np.random.default_rng(795)
    for _ in range(2):
        v = rng.integers(-127, 128, len(b), dtype=np.int64)
        expected = a @ (b.T @ v)
        np.testing.assert_array_equal(c @ v, expected)
    rows = np.unique(np.linspace(0, len(a)-1, 33).astype(int))
    cols = np.unique(np.linspace(0, len(b)-1, 33).astype(int))
    np.testing.assert_array_equal(c[np.ix_(rows, cols)],
                                  a[rows].astype(np.int32) @ b[cols].astype(np.int32).T)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shapes", type=Path, nargs="+", help="JSON reports from run.py")
    p.add_argument("--reps", type=int, default=5)
    args = p.parse_args()
    os.environ["ROCBLAS_USE_HIPBLASLT"] = "0"
    os.environ.pop("HIPBLASLT_TENSILE_LIBPATH", None)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import torch
    from kukkiri._rocblas import int_mm as mm

    torch.manual_seed(43)
    dev = torch.cuda.get_device_properties(0)
    print(dev.name, dev.gcnArchName, torch.__version__, flush=True)
    if dev.gcnArchName.split(":")[0] != "gfx1030":
        raise RuntimeError("Expected gfx1030")
    shapes = [(32, 64, 32), (48, 64, 32), (128, 256, 384)]
    if args.shapes:
        entries = set()
        for path in args.shapes:
            entries.update(json.loads(path.read_text())["eligible_linear"])
        shapes.extend(sorted(tuple(map(int, spec.split("x"))) for spec in entries))
    else:
        shapes.extend([(1024,4096,4096), (5120,4096,4096), (5120,4096,16384), (5120,16384,4096)])
    for m, k, n in shapes:
        print(f"{m}x{k}x{n}", end=" ", flush=True)
        x, w = [torch.randint(-127, 128, (r, k), device="cuda", dtype=torch.int8) for r in (m, n)]
        y = mm(x, w)
        verify(x, w, y)
        del y
        elapsed = []
        for _ in range(args.reps):
            start = perf_counter()
            y = mm(x, w)
            torch.cuda.synchronize()
            elapsed.append(1000*(perf_counter()-start))
            del y
        print(f"OK median {statistics.median(elapsed):.3f} ms", flush=True)
        del x, w


if __name__ == "__main__":
    main()

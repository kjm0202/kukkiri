"""Opt in to shape-specific algorithms only for a locally measured rocBLAS installation."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kukkiri import _rocblas as rb


def fingerprint():
    root = Path(torch.__file__).resolve().parents[1] / "_rocm_sdk_libraries" / "bin"
    files = [root / "rocblas.dll", *sorted((root / "rocblas" / "library").glob("*I8I*Alik_Bljk*gfx1030*.dat"))]
    digests = {}
    for path in files:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(2**20):
                h.update(chunk)
        digests[path.name] = h.hexdigest()
    return dict(torch=torch.__version__, hip=torch.version.hip, gpu=torch.cuda.get_device_name(), files=digests)


def select(path, minimum):
    times = {}
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            times.setdefault(row["shape"], {})[int(row["solution"])] = float(row["median_ms"])
    selected = {}
    for shape, options in times.items():
        best = min(options, key=options.get)
        if best and options[best] < options[0] * (1 - minimum):
            selected[shape] = best
    return selected


def install(path):
    config = json.loads(path.read_text())
    if fingerprint() != config["version"]:
        raise RuntimeError("Re-run solutions.py and tuned.py for this rocBLAS installation")
    solutions = {tuple(map(int, shape.split("x"))): i for shape, i in config["solutions"].items()}
    original = rb._Gemm.__call__

    def call(self, a, weight):
        m, k = a.shape
        n = weight.shape[0]
        index = solutions.get((m, k, n))
        if not index:
            return original(self, a, weight)
        y = torch.empty((m, n), device=a.device, dtype=torch.int32)
        self.gemm(
            self.handle,
            rb._TRANSPOSE,
            rb._NONE,
            n,
            m,
            k,
            self.one,
            weight.data_ptr(),
            rb._I8,
            k,
            a.data_ptr(),
            rb._I8,
            k,
            self.zero,
            y.data_ptr(),
            rb._I32,
            n,
            y.data_ptr(),
            rb._I32,
            n,
            rb._I32,
            1,
            index,
            0,
        )
        return y

    rb._Gemm.__call__ = call


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--minimum", type=float, default=0.05)
    args = p.parse_args()
    result = dict(solutions=select(args.csv, args.minimum), version=fingerprint())
    args.csv.with_name("tuned.json").write_text(json.dumps(result, indent=2))
    print(result)

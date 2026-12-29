"""Enumerate rocBLAS TN solutions on the selected RX 6800 XT. Validate INT32 outputs."""

import argparse
import ctypes as c
import json
import os
import random
import sys
from pathlib import Path
from statistics import median
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    os.environ["ROCBLAS_USE_HIPBLASLT"] = "0"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import torch

    from kukkiri import _rocblas as rb

    torch.manual_seed(43)
    props = torch.cuda.get_device_properties(0)
    if torch.cuda.device_count() != 1 or props.gcnArchName.split(":")[0] != "gfx1030":
        raise RuntimeError("Select only gfx1030")
    forms = set()
    for f in args.reports:
        forms.update(json.loads(f.read_text())["eligible_linear"])
    op = rb._Gemm(torch.cuda.current_stream().cuda_stream)
    index = c.c_int
    ip = c.POINTER(index)
    query = rb._bind(op.lib, "rocblas_gemm_ex_get_solutions", *op.gemm.argtypes[:22], c.c_uint, ip, ip)
    print("shape,solution,median_ms,min_ms,max_ms", flush=True)
    for spec in sorted(forms):
        m, k, n = map(int, spec.split("x"))
        x, w = [torch.randint(-127, 128, (r, k), device="cuda", dtype=torch.int8) for r in (m, n)]
        ref = rb.int_mm(x, w)
        y = torch.empty_like(ref)
        tensors = (
            op.handle,
            rb._TRANSPOSE,
            rb._NONE,
            n,
            m,
            k,
            op.one,
            w.data_ptr(),
            rb._I8,
            k,
            x.data_ptr(),
            rb._I8,
            k,
            op.zero,
            y.data_ptr(),
            rb._I32,
            n,
            y.data_ptr(),
            rb._I32,
            n,
            rb._I32,
        )
        count = index()
        query(*tensors, 0, 0, None, c.byref(count))
        if not 0 <= count.value <= 10000:
            raise RuntimeError(count.value)
        ids = (index * count.value)()
        query(*tensors, 0, 0, ids, c.byref(count))
        solutions = [0, *sorted(set(ids) - {0})]
        timings = {i: [] for i in solutions}
        for i in solutions:
            y.fill_(7777)
            op.gemm(*tensors, int(i != 0), i, 0)
            if not torch.equal(ref, y):
                raise RuntimeError(f"Wrong INT32 result for {spec} solution {i}")
        rng = random.Random(45)
        for _ in range(args.reps):
            rng.shuffle(solutions)
            for i in solutions:
                start = perf_counter()
                op.gemm(*tensors, int(i != 0), i, 0)
                torch.cuda.synchronize()
                timings[i].append(1000 * (perf_counter() - start))
        for i, ts in timings.items():
            print(f"{spec},{i},{median(ts):.5f},{min(ts):.5f},{max(ts):.5f}", flush=True)
        del x, w, ref, y


if __name__ == "__main__":
    main()

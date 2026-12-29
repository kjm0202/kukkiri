"""Profile a single model load. Do not include this run in video timing statistics."""

import argparse
import cProfile
import os
import pstats
import sys
from pathlib import Path
from time import perf_counter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mapped", action="store_true")
    args = p.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    os.environ["ROCBLAS_USE_HIPBLASLT"] = "0"
    os.environ["KUKKIRI_GFX1030_LINEAR"] = "rocblas"
    import torch

    from kukkiri import ltx, weights

    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1030"
    ):
        raise RuntimeError("Select only gfx1030")
    version = "ltx-v1.2"
    root = weights.default_dir(version)
    prof = cProfile.Profile()
    start = perf_counter()
    with torch.inference_mode(), prof:
        restorer = ltx.LtxRestorer(
            root, compile=False, resident_blocks=0, map_blocks=args.mapped, version=version
        )
        torch.cuda.synchronize()
    print(version, restorer.device, perf_counter() - start)
    report = pstats.Stats(prof).strip_dirs()
    report.sort_stats("cumtime").print_stats(45)
    report.sort_stats("tottime").print_stats(25)


if __name__ == "__main__":
    main()

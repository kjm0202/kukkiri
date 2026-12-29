"""Check each encoded trial against the reference panel and a same-length baseline."""

import argparse
import csv
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
from quality import SOURCE, compare, verify


def luma(path, n):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "1",
        "-i",
        str(path),
        "-frames:v",
        str(n),
        "-vf",
        "crop=768:720:0:48,extractplanes=y",
        "-pix_fmt",
        "gray",
        "-f",
        "rawvideo",
        "-",
    ]
    return np.frombuffer(subprocess.check_output(cmd), np.uint8).reshape(n, 720, 768)


def temporal(output, ref):
    # MAE between the frame-to-frame changes of the two luma channels.
    previous = None
    errors = []
    for frame, gt in zip(output, ref, strict=True):
        delta = np.subtract(frame, gt, dtype=np.int16)
        if previous is not None:
            errors.append(float(np.abs(delta - previous).mean()))
        previous = delta
    return np.mean(errors), max(errors), int(np.argmax(errors)) + 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()
    if os.environ.get("OMP_NUM_THREADS") == "":
        os.environ.pop("OMP_NUM_THREADS")  # Keep OpenMP diagnostics out of the FFprobe error stream.
    root = args.folder
    record = root / "summary.csv"
    saved = {}
    if record.exists() and not args.refresh:
        with record.open(encoding="utf-8") as f:
            for item in csv.DictReader(f):
                saved[item["name"]] = item
    verify(SOURCE, 192)
    gt = luma(SOURCE, 192)
    for path in sorted(root.glob("*.mp4")):
        if not re.fullmatch(r"[a-zA-Z0-9_]+-(72|192)-\d+", path.stem):
            continue
        if path.stem in saved or not path.with_suffix(".json").is_file() or path.with_suffix(".pid").exists():
            continue
        d = json.loads(path.with_suffix(".json").read_text())
        n = d["frames"]
        verify(path, n)
        base = root / f"base-{n}-1.mp4"
        if not base.exists():
            raise FileNotFoundError(base)
        raw = compare(path, SOURCE, n)
        crop = compare(path, SOURCE, n, 48)
        diff = compare(path, base, n)
        y = luma(path, n)
        avg, worst, frame = temporal(y, gt[:n])
        item = dict(
            name=path.stem,
            variant=d.get("variant", "base"),
            frames=n,
            cli_s=d["cli_seconds"],
            ltx_s=round(d["canvas_seconds"], 5),
            wall_s=round(d["wall_seconds"], 5),
            pdh_gib=round(d["dedicated_peak"] / 2**30, 5),
            alloc_gib=round(d["peak_allocated"] / 2**30, 5),
            reserved_gib=round(d["peak_reserved"] / 2**30, 5),
            samples=d["samples"],
            ssim=raw["ssim_all"],
            psnr=raw["psnr_db"],
            crop_ssim=crop["ssim_all"],
            crop_psnr=crop["psnr_db"],
            vs_base_ssim=diff["ssim_all"],
            vs_base_psnr=diff["psnr_db"],
            worst_base_frame=diff["worst_frame"],
            worst_base_ssim=diff["worst_ssim"],
            temporal_mae=round(avg, 6),
            max_temporal=round(worst, 6),
            worst_t=frame,
            eligible=sum(d["eligible_linear"].values()),
            int8=sum(d["int8_calls"].values()),
        )
        for phase in ("before_model", "denoise", "after_model"):
            item[phase] = round(sum(w[phase] for w in d["windows"]), 5) if phase in d["windows"][0] else ""
        print(item["name"], item["ltx_s"], item["ssim"], item["psnr"], item["vs_base_ssim"], flush=True)
        saved[path.stem] = item
        with record.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=item.keys())
            writer.writeheader()
            writer.writerows(saved[k] for k in sorted(saved))
        record.with_suffix(".tmp").replace(record)


if __name__ == "__main__":
    main()

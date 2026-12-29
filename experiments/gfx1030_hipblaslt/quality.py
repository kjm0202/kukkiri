"""Compare complete LTX trials with the left panel of strawberry.mp4 using FFmpeg."""

import argparse
import csv
import glob
import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "docs/media/strawberry.mp4"
TRIAL = re.compile(r"(fp32|int8|hipblaslt|rocblas|fp16)-(72|192)-(\d+)\.mp4")


def verify(path, frames):
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,pix_fmt,avg_frame_rate,time_base:frame=best_effort_timestamp",
        "-of", "json", str(path),
    ], capture_output=True, text=True, check=True)
    if probe.stderr.strip():
        raise ValueError(f"{path} failed to decode: {probe.stderr}")
    data = json.loads(probe.stdout)
    stream, = data["streams"]
    width = 2304 if path == SOURCE else 768
    if (stream["width"], stream["height"], stream["pix_fmt"]) != (width, 768, "yuv420p"):
        raise ValueError(f"{path} unexpected video format: {stream}")
    if Fraction(stream["avg_frame_rate"]) != 24 or len(data["frames"]) != frames:
        raise ValueError(f"{path} expected {frames} decoded frames at 24 fps, got {len(data['frames'])} "
                         f"at {stream['avg_frame_rate']}")
    tick = Fraction(stream["time_base"])
    for i, frame in enumerate(data["frames"]):
        if int(frame["best_effort_timestamp"]) * tick != Fraction(i, 24):
            raise ValueError(f"{path} unexpected timestamp at frame {i}")


def compare(path, reference, frames, skip_top=0, *, region=None, per_frame=None):
    # SSIM passes the original main frame through to PSNR. Count both filters' results.
    crop = f"crop=768:{768-skip_top}:0:{skip_top}"
    if region is not None:
        x, y, width, height = region
        if skip_top or min(x, y) < 0 or min(width, height) < 1 or x + width > 768 or y + height > 768:
            raise ValueError("Select one rectangle within the original 768px panel")
        crop = f"crop={width}:{height}:{x}:{y}"
    graph = (f"[1:v:0]trim=end_frame={frames},{crop},split[r1][r2];"
             f"[0:v:0]{crop}[o];[o][r1]ssim=shortest=1[s];[s][r2]psnr=shortest=1,metadata=print:file=-")
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-xerror", "-filter_complex_threads", "1",
        "-threads", "1", "-i", str(path), "-threads", "1", "-i", str(reference),
        "-filter_complex", graph, "-threads", "1", "-f", "null", "-",
    ], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{path} comparison failed: {result.stderr}")
    for key in ("lavfi.ssim.All=", "lavfi.psnr.psnr_avg="):
        if result.stdout.count(key) != frames:
            raise ValueError(f"{path} expected {frames} results for {key}")
    # Preserve FFmpeg's full summary precision. PSNR uses pooled MSE, not mean frame dB.
    ssim, = re.findall(r"SSIM .*?All:([\d.]+)", result.stderr)
    psnr, = re.findall(r"PSNR .*?average:([\d.]+|inf)", result.stderr)
    by_frame = [float(q) for q in re.findall(r"lavfi.ssim.All=([\d.]+)", result.stdout)]
    if per_frame is not None:
        db = [float(q) for q in re.findall(r"lavfi.psnr.psnr_avg=([\d.]+|inf)", result.stdout)]
        per_frame.extend(zip(by_frame, db, strict=True))
    worst = min(range(frames), key=by_frame.__getitem__)
    return dict(file=path.name, reference=reference.name, frames=frames, fps=24, ssim_all=ssim, psnr_db=psnr,
                worst_frame=worst, worst_ssim=by_frame[worst])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Write quality.csv here")
    parser.add_argument("inputs", nargs="*", help="Trial files, directories or globs (default: output_dir)")
    parser.add_argument("--pairs", action="store_true", help="Compare outputs to FP32 and the INT8 paths to each other")
    parser.add_argument("--skip-top", type=int, choices=(0, 48), default=0, help="Exclude the header labels")
    args = parser.parse_args()
    trials = {}
    for pattern in args.inputs or [str(args.output_dir)]:
        p = Path(pattern)
        files = p.glob("*.mp4") if p.is_dir() else map(Path, glob.glob(pattern))
        found = False
        for path in files:
            match = TRIAL.fullmatch(path.name)
            if not match:
                continue
            found = True
            key = match.groups()
            if trials.setdefault(key, path.resolve()) != path.resolve():
                parser.error(f"Ambiguous trial: {path.name}")
        if not found:
            parser.error(f"No matching trials: {pattern}")

    verify(SOURCE, 192)
    rows = []
    for (_mode, length, _trial), path in sorted(trials.items()):
        verify(path, int(length))
        rows.append(compare(path, SOURCE, int(length), args.skip_top))
    if args.pairs:
        for (mode, length, trial), path in sorted(trials.items()):
            base = trials.get(("fp32", length, "2")) or trials.get(("fp32", length, "1"))
            if base and path != base:
                rows.append(compare(path, base, int(length), args.skip_top))
            if mode == "rocblas":
                other = (trials.get(("hipblaslt", length, "2")) or trials.get(("int8", length, trial))
                         or trials.get(("int8", length, "1")))
                if other:
                    rows.append(compare(path, other, int(length), args.skip_top))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / ("quality-no-label.csv" if args.skip_top else "quality.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} comparisons written to {csv_path}")


if __name__ == "__main__":
    main()

"""Run one gfx1030 rocblas LTX trial in an isolated child process."""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def active_benchmark():
    """Keep Windows from idling to sleep only while this trial is active."""
    if sys.platform != "win32":
        yield
        return
    import ctypes

    state = ctypes.WinDLL("kernel32", use_last_error=True).SetThreadExecutionState
    state.argtypes = [ctypes.c_uint32]
    state.restype = ctypes.c_uint32
    continuous = 0x80000000
    previous = state(continuous | 0x00000001)  # ES_SYSTEM_REQUIRED, display may turn off
    if not previous:
        print("Warning: Windows did not accept the temporary idle-sleep request", file=sys.stderr)
    try:
        yield
    finally:
        if previous:
            state(previous | continuous)


def child(output, video, backend, variant):
    output.with_suffix(".pid").write_text(str(os.getpid()), encoding="ascii")
    sys.path.insert(0, str(ROOT))
    from kukkiri import cli, estimate, ltx
    import torch

    estimate.speeds_path = lambda: output.with_suffix(".speeds.json")
    device = torch.cuda.get_device_properties(0)
    if torch.cuda.device_count() != 1 or device.gcnArchName.split(":")[0] != "gfx1030":
        raise RuntimeError("Select the gfx1030 GPU alone using HIP_VISIBLE_DEVICES")
    print("DEVICE", device.name, device.gcnArchName, torch.__version__, flush=True)
    calls, linears = Counter(), Counter()
    windows = []
    from variants import expand, install

    variant = expand(variant)
    stats = install(variant, output.parent)
    startup = {}

    def instrument_load(obj, method, key):
        fn = getattr(obj, method)

        def wrapped(*args, **kwargs):
            start = perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                startup[key] = startup.get(key, 0.0) + (perf_counter() - start)

        setattr(obj, method, wrapped)

    # Nested CPU wall clocks. These times are inclusive and must not be summed.
    instrument_load(ltx, "_read_to_device", "read_s")
    instrument_load(ltx, "_load_transformer", "transformer_s")
    instrument_load(ltx.LtxRestorer, "__init__", "restorer_s")
    original_canvas = ltx.LtxRestorer._restore_canvas
    original_linear = ltx.Int8Linear.forward

    def count_mm(a, b):
        raise RuntimeError(f"Unexpected torch._int_mm dispatch with {backend}")

    def count_linear(self, x):
        rows = x.numel() // x.shape[-1]
        if 16 < rows <= self.ROWS:
            linears[f"{rows}x{x.shape[-1]}x{self.out_features}"] += 1
        return original_linear(self, x)

    def timed(self, crops, lead):
        if getattr(self, "_warming", False) or self.compiled:
            raise RuntimeError("Expected the eager gfx1030 path")
        points = []

        def stamp(*args):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            points.append(event)

        handles = [self.model.register_forward_pre_hook(stamp), self.model.register_forward_hook(stamp)]
        stamp()
        start = perf_counter()
        try:
            result = original_canvas(self, crops, lead)
        finally:
            for handle in handles:
                handle.remove()
        window = dict(frames=len(crops), lead=lead is not None, seconds=perf_counter()-start)
        stamp()
        points[-1].synchronize()
        if len(points) == 6:
            window.update(before_model=points[0].elapsed_time(points[1])/1000,
                          denoise=points[1].elapsed_time(points[-2])/1000,
                          after_model=points[-2].elapsed_time(points[-1])/1000)
        windows.append(window)
        print("WINDOW", window, flush=True)
        return result

    from kukkiri import _rocblas
    direct = _rocblas.int_mm

    def counted_direct(a, w):
        y = direct(a, w)
        calls[f"{a.shape[0]}x{a.shape[1]}x{w.shape[0]}"] += 1
        return y

    _rocblas.int_mm = counted_direct

    floating = Counter()
    original_dequant = ltx._dequant_linear

    def count_dequant(a, w):
        expected = torch.float32
        if w.dtype != expected:
            raise RuntimeError(f"Unexpected GEMM type: {w.dtype}")
        y = original_dequant(a, w)
        floating[f"{a.shape[0]}x{a.shape[1]}x{w.shape[0]}"] += 1
        return y

    ltx._dequant_linear = count_dequant
    torch._int_mm = count_mm
    ltx.Int8Linear.forward = count_linear
    ltx.LtxRestorer._restore_canvas = timed
    sys.argv = ["kukkiri", "restore", str(video), "--model", "kiyo-ltx-v1.2", "--sensitivity",
                "high", "--skip-check", "-o", str(output), "-v"]
    try:
        cli.main()
    except SystemExit as e:
        if e.code:
            raise
    if not windows or not linears or not output.exists():
        raise RuntimeError("No restoration measured")
    expected = linears.copy()
    if "small" in variant.split("+"):
        expected = Counter({k: v for k, v in linears.items() if int(k.split("x")[-1]) > 64})
        if stats["small_calls"] != sum(linears.values()) - sum(expected.values()):
            raise RuntimeError(f"Unexpected small dispatch count: {stats}")
    if calls != expected or floating:
        raise RuntimeError(f"Unexpected dispatch counts: INT8 {calls}, FP {floating}, expected {linears}")
    result = dict(variant=variant, stats=dict(stats), startup=startup, backend=backend,
                  float_calls=dict(floating), gpu=device.name, torch=torch.__version__,
                  hip=torch.version.hip, native=calls == linears,
                  miopen_disable_cache=os.environ.get("MIOPEN_DISABLE_CACHE"),
                  windows=windows, canvas_seconds=sum(item["seconds"] for item in windows),
                  int8_calls=dict(calls), eligible_linear=dict(linears),
                  peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved())
    output.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def frames(path):
    return int(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams",
                                       "v:0", "-show_entries", "stream=nb_read_frames", "-of",
                                       "csv=p=0", str(path)]))


def db_sizes(directory):
    return {p.name: p.stat().st_size for p in directory.glob("*.ufdb*") if p.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=["rocblas"], default="rocblas")
    parser.add_argument("--miopen-dir", type=Path, help="Isolate the MIOpen user DB and disk cache for this run")
    parser.add_argument("--variant", default="base", help="base, balanced, speed, torchops, lite, origvae or explicit options joined by + (see variants.py)")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    video, out = args.video.resolve(strict=True), args.output.resolve()
    backend = args.backend
    if args.child:
        return child(out, video, backend, args.variant)
    if out.suffix != ".mp4" or out.exists() or out.with_suffix(".json").exists():
        parser.error("Provide an unused output .mp4 path")
    out.parent.mkdir(parents=True, exist_ok=True)
    # This parent also invokes ffprobe, which may link OpenMP on Windows.
    if os.environ.get("OMP_NUM_THREADS") == "":
        os.environ.pop("OMP_NUM_THREADS")
    env = dict(os.environ, KUKKIRI_LTX_COMPILE="0", KUKKIRI_LOG_DIR=str(out.parent / "logs"),
               PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    key = "HIPBLASLT_TENSILE_LIBPATH"
    env.pop(key, None)
    env.pop("ROCBLAS_USE_HIPBLASLT", None)
    env["KUKKIRI_GFX1030_LINEAR"] = backend
    env["ROCBLAS_USE_HIPBLASLT"] = "0"
    if args.miopen_dir:
        directory = args.miopen_dir.resolve()
        database, cache = directory / "db", directory / "cache"
        for sub in (database, cache):
            sub.mkdir(parents=True, exist_ok=True)
        env["MIOPEN_USER_DB_PATH"] = str(database)
        env["MIOPEN_CUSTOM_CACHE_DIR"] = str(cache)
        initial = db_sizes(database)
    from dedicated import DedicatedMemory

    log = out.with_suffix(".log")
    pid_file = out.with_suffix(".pid")
    pid_file.unlink(missing_ok=True)
    child_pid = None
    sample_count, peak = 0, 0
    with active_benchmark(), log.open("w", encoding="utf-8") as f:
        start = perf_counter()
        with subprocess.Popen([sys.executable, "-u", *sys.argv, "--child"], env=env,
                              stdout=f, stderr=subprocess.STDOUT) as proc:
            meter = DedicatedMemory(proc.pid) if sys.platform == "win32" else None
            try:
                while proc.poll() is None:
                    if meter and child_pid is None and pid_file.exists():
                        text = pid_file.read_text(encoding="ascii").strip()
                        if text.isdigit():
                            child_pid = int(text)
                            meter.set_pids(proc.pid, child_pid)
                    value = meter.read() if meter else None
                    if value:
                        peak = max(peak, value)
                        sample_count += 1
                    try:
                        proc.wait(timeout=0.1)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if meter:
                    meter.close()
                pid_file.unlink(missing_ok=True)
            wall = perf_counter()-start
    data = log.read_text(encoding="utf-8", errors="replace")
    done = re.search(r"\((\d+) of (\d+) frames restored, (\d+) s\)", data)
    if proc.returncode or not done:
        print(data[-3200:])
        raise SystemExit(f"Run failed ({proc.returncode}), see {log}")
    n = frames(video)
    if int(done[1]) != n or int(done[2]) != n or frames(out) != n:
        raise RuntimeError("Incomplete result")
    path = out.with_suffix(".json")
    report = json.loads(path.read_text(encoding="utf-8"))
    report.update(frames=n, wall_seconds=wall, cli_seconds=int(done[3]),
                  dedicated_peak=peak or None, samples=sample_count)
    if args.miopen_dir:
        report["miopen_db"] = dict(name=directory.name, before=initial, after=db_sizes(database))
    if sys.platform == "win32" and sample_count == 0:
        raise RuntimeError("PDH dedicated GPU memory recorded 0 samples")
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(path.name, report)


if __name__ == "__main__":
    main()

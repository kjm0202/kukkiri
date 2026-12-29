"""Reconcile the dispatch, memory and quality records, then aggregate repeated trials."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def output_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(root):
    with (root / "summary.csv").open(encoding="utf-8") as f:
        trials = list(csv.DictReader(f))
    omitted = root / "exclusions.json"
    exclusions = json.loads(omitted.read_text(encoding="utf-8")) if omitted.exists() else {}
    groups = defaultdict(list)
    details = []
    for row in trials:
        name = row["name"]
        label, frames, trial = name.split("-")
        data = json.loads((root / (name + ".json")).read_text(encoding="utf-8"))
        if (
            str(data["frames"]) != frames
            or data["frames"] != int(row["frames"])
            or data["samples"] < 1
            or data.get("variant", "base") != row["variant"]
            or data["backend"] != "rocblas"
            or data["float_calls"]
            or abs(float(row["ltx_s"]) - data["canvas_seconds"]) > 0.00001
            or data["eligible_linear"]
            != json.loads((root / f"base-{frames}-1.json").read_text(encoding="utf-8"))["eligible_linear"]
        ):
            raise ValueError(f"Incomplete or inconsistent metadata for {name}")
        spec = set(row["variant"].split("+"))
        stats = data.get("stats", {})
        expected = data["eligible_linear"].copy()
        if "small" in spec:
            expected = {key: value for key, value in expected.items() if int(key.split("x")[-1]) > 64}
        if data["int8_calls"] != expected or sum(expected.values()) != int(row["int8"]):
            raise ValueError(f"Missing direct rocBLAS calls for {name}")
        if "check" in spec:
            if "fused" in spec and stats.get("q_checked", 0) != sum(expected.values()):
                raise ValueError(f"Missing comparisons for {name}")
            if "att32" in spec and stats.get("attention_diffs", 0):
                print(f"Note: {name} has differences in FP32 attention")
            if stats.get("merged_layers", 0) != stats.get("merged_checked", 0):
                raise ValueError(f"Missing adapter comparisons for {name}")
        if any(count for key, count in stats.items() if key.endswith("_errors")):
            raise ValueError(f"Mismatch against the reference for {name}")
        start = data.get("startup", {})
        kind = "verification" if "check" in spec else "video"
        if name in exclusions:
            kind = "excluded"
        else:
            groups[label, int(frames), row["variant"], kind].append(row)
        details.append(
            dict(
                name=name,
                kind=kind,
                exclusion=exclusions.get(name, ""),
                variant=row["variant"],
                frames=frames,
                trial=trial,
                **{k: row[k] for k in ("cli_s", "wall_s", "ltx_s", "before_model", "denoise", "after_model")},
                **{
                    k: round(start[k], 5) if k in start else ""
                    for k in ("read_s", "transformer_s", "restorer_s")
                },
                **{
                    k: row[k]
                    for k in (
                        "alloc_gib",
                        "reserved_gib",
                        "pdh_gib",
                        "eligible",
                        "int8",
                        "ssim",
                        "psnr",
                        "crop_ssim",
                        "crop_psnr",
                        "temporal_mae",
                        "vs_base_ssim",
                        "worst_base_frame",
                    )
                },
                **{
                    k: stats.get(k, 0)
                    for k in (
                        "merged_layers",
                        "staged_merges",
                        "pinned_bytes",
                        "resident_blocks",
                        "adapter_calls",
                        "adapter_max_relative_l2",
                        "merged_checked",
                        "unmerged_layers",
                        "folded_layers",
                        "quantizations",
                        "reuse_hits",
                        "small_calls",
                        "fused_dequant",
                        "epilogue_calls",
                        "q_checked",
                        "attention_calls",
                        "attention_original",
                        "attention_checked",
                        "attention_diffs",
                        "attention_max_relative_l2",
                    )
                },
            )
        )
    output_csv(root / "details.csv", details)
    selected = []
    for (label, frames, spec, kind), rows in sorted(groups.items(), key=lambda x: (x[0][1], x[0][0])):
        baseline = groups["base", frames, "base", "video"]
        if not baseline:
            raise ValueError(f"Missing {frames} frame baseline")

        def med(k, items=rows):
            return median(float(r[k]) for r in items)

        item = dict(label=label, frames=frames, variant=spec, kind=kind, runs=len(rows))
        for key in (
            "ltx_s",
            "cli_s",
            "wall_s",
            "alloc_gib",
            "reserved_gib",
            "pdh_gib",
            "ssim",
            "psnr",
            "crop_ssim",
            "crop_psnr",
            "vs_base_ssim",
            "temporal_mae",
        ):
            item[key] = round(med(key), 7)
        item.update(
            ltx_min_s=min(float(r["ltx_s"]) for r in rows),
            ltx_max_s=max(float(r["ltx_s"]) for r in rows),
            max_pdh_gib=max(float(r["pdh_gib"]) for r in rows),
            ltx_reduction_pct=round(100 * (1 - med("ltx_s") / med("ltx_s", baseline)), 3)
            if kind == "video"
            else "",
            cli_reduction_pct=round(100 * (1 - med("cli_s") / med("cli_s", baseline)), 3)
            if kind == "video"
            else "",
            names=" ".join(r["name"] for r in rows),
        )
        selected.append(item)
    output_csv(root / "groups.csv", selected)
    print(f"{len(details)} trials, {len(selected)} groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)

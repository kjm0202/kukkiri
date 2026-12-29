"""Compare frame-by-frame SSIM and PSNR in the fixed central 384px square of each full trial."""

import argparse
import csv
from pathlib import Path

from aggregate import output_csv
from quality import SOURCE, compare, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    root = parser.parse_args().folder
    verify(SOURCE, 192)
    with (root / "details.csv").open(encoding="utf-8") as f:
        records = [d for d in csv.DictReader(f) if d["kind"] == "video" and int(d["frames"]) == 192]
    # Use the original panel on the left of the source. Only the central
    # square is used, with no object detection or frame-dependent mask.
    region = (192, 192, 384, 384)
    rows = []
    summary = []
    reference = None
    for trial in sorted(records, key=lambda r: r["name"] != "base-192-1"):
        name = trial["name"]
        values = []
        result = compare(root / (name + ".mp4"), SOURCE, 192, region=region, per_frame=values)
        if name == "base-192-1":
            reference = values
        if reference is None or len(values) != 192:
            raise ValueError("A full reference trial is required")
        for frame, ((ssim, db), (orig, _)) in enumerate(zip(values, reference, strict=True)):
            rows.append(
                dict(
                    name=name,
                    frame=frame,
                    ssim=ssim,
                    psnr_db=db,
                    ssim_minus_first_reference=round(ssim - orig, 6),
                )
            )
        changes = [item[0] - src[0] for item, src in zip(values, reference, strict=True)]
        worst = min(range(192), key=changes.__getitem__)
        summary.append(
            dict(
                name=name,
                ssim=result["ssim_all"],
                psnr_db=result["psnr_db"],
                lowest_ssim_frame=result["worst_frame"],
                lowest_ssim=result["worst_ssim"],
                largest_drop_frame=worst,
                lowest_delta=round(changes[worst], 6),
            )
        )
    output_csv(root / "center.csv", summary)
    output_csv(root / "frames.csv", rows)
    print(f"Scored {len(summary)} videos and {len(rows)} frames")


if __name__ == "__main__":
    main()

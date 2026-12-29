"""Measure restoration differences within and between groups, independently of the source."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

from aggregate import output_csv
from quality import SOURCE, compare, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--labels",
        nargs="+",
        default=["base", "balanced", "speed", "torchops", "origvae"],
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Optional 192-frame mosaic input for additional reference scores",
    )
    args = parser.parse_args()
    folder = args.folder
    with (folder / "details.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    candidates = [
        (label, row["name"])
        for label in dict.fromkeys(args.labels)
        for row in rows
        if row["kind"] == "video"
        and row["frames"] == "192"
        and row["name"].split("-")[0] == label
    ]
    if len(candidates) < 2:
        parser.error("Need at least two selected 192-frame trials")
    for _, name in candidates:
        verify(folder / (name + ".mp4"), 192)
    scores = []
    for (left, a), (right, b) in combinations(candidates, 2):
        score = compare(folder / (a + ".mp4"), folder / (b + ".mp4"), 192)
        scores.append(dict(group_a=left, group_b=right, **score))
    output_csv(folder / "pairs.csv", scores)
    print(f"Compared {len(scores)} output pairs across {len(candidates)} trials")
    if args.input:
        verify(args.input, 192)
        verify(SOURCE, 192)
        inputs = []
        values = []
        for area, opt in [
            ("full", {}),
            ("no_labels", {"skip_top": 48}),
            ("center", {"region": (192, 192, 384, 384), "per_frame": values}),
        ]:
            inputs.append(dict(area=area, **compare(args.input, SOURCE, 192, **opt)))
        output_csv(folder / "mosaic.csv", inputs)
        output_csv(
            folder / "mosaic-frames.csv",
            [
                dict(frame=i, ssim=ssim, psnr_db=db)
                for i, (ssim, db) in enumerate(values)
            ],
        )


if __name__ == "__main__":
    main()

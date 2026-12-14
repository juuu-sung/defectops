"""Replay six fixed rules on the paired 100-image transistor study, using only Python.

The default file is the public per-image CSV. The original local study CSV is
also supported. Neither source requires a model, GPU, network or review database.
This is a retrospective comparison. It never selects or updates a threshold.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "reports/transistor-inspection-100/per-image.csv"
LOCAL = (
    ROOT / "artifacts/analyses/inspection-threshold-trials"
    / "transistor-area-100-20261119/per-image.csv"
)
# Fingerprint the seven fields below, sorted by path. Ignore CSV line endings,
# row order and environment-specific links. Pin the study at GitHub 04df4dc.
EXPECTED = "c73c6abe3ce8da7a395dee80a8d06bab2ac0c8667c24febd5505ca9b8d8d0577"
ORIGINAL = 40.7912712097168
LOWERED = 38.70416
MINIMUM_DEFECT_SCORE = 36.16603088378906
AREA = 1639  # At least 2.5% of 256 x 256 pixels at score >= 33.102806091308594.


def read_study(path: Path) -> list[tuple[str, str, int, float, int, float, int]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(
            (
                row["image_path"], row["input_sha256"], int(row["ground_truth_label"]),
                float(row["cpu_score"]), int(row["cpu_area"]),
                float(row["gpu_score"]), int(row["gpu_area"]),
            )
            for row in csv.DictReader(stream)
        )
    encoded = json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != EXPECTED:
        raise ValueError("The paired study differs from the audited 100 images, labels, scores or areas")
    return rows


def decisions(score: float, pixels: int) -> dict[str, bool]:
    area = pixels >= AREA
    return {
        "original": score >= ORIGINAL,
        "lowered": score >= LOWERED,
        "minimum_defect_score": score >= MINIMUM_DEFECT_SCORE,
        "area_only": area,
        "lowered_or_area": score >= LOWERED or area,
        "original_or_area": score >= ORIGINAL or area,
    }


def compare(path: Path) -> dict:
    rows = read_study(path)
    counts = {name: dict(tp=0, fn=0, fp=0, tn=0) for name in decisions(0, 0)}
    changed = []
    for image_path, _, label, cpu_score, cpu_pixels, gpu_score, gpu_pixels in rows:
        flags = decisions(cpu_score, cpu_pixels)
        if flags != decisions(gpu_score, gpu_pixels):
            raise ValueError(f"CPU and GPU disagree on {image_path}")
        for name, flagged in flags.items():
            outcome = ("tp" if flagged else "fn") if label else ("fp" if flagged else "tn")
            counts[name][outcome] += 1
        if not (flags["original"] == flags["original_or_area"] == flags["lowered_or_area"]):
            changed.append({
                "image_path": image_path, "label": label,
                "original": flags["original"],
                "lowered_or_area": flags["lowered_or_area"],
                "original_or_area": flags["original_or_area"],
            })
    return {
        "scope": "Retrospective analysis of the same 100 images. No independent holdout.",
        "paired_images": len(rows),
        "counts_per_device": counts,
        "changes_relative_to_original_or_area": changed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, help="Path to the paired per-image.csv")
    path = parser.parse_args().csv or (PUBLIC if PUBLIC.exists() else LOCAL)
    try:
        result = compare(path)
    except (OSError, KeyError, ValueError, TypeError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

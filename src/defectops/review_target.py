"""Immutable delivery instructions stored next to inspection.json."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

FILE = "review-target.json"
RESEARCH = "research"


def write_target(bundle: Path, store_id: str | None) -> None:
    """Call before publishing inspection.json. A null destination means research only."""
    payload = {"version": 1, "inspection_id": bundle.name, "store_id": store_id}
    with (bundle / FILE).open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, sort_keys=True)


def read_target(bundle: Path) -> str | None:
    """Return the destination, 'research', or None for a legacy unmarked bundle."""
    marker = bundle / FILE
    if marker.is_symlink():
        raise ValueError("Linked review target")
    if not marker.exists():
        return None
    if not marker.is_file() or marker.stat().st_size > 1024:
        raise ValueError("Invalid review target file")
    data = json.loads(marker.read_bytes())
    if (not isinstance(data, dict) or set(data) != {"version", "inspection_id", "store_id"}
            or type(data["version"]) is not int or data["version"] != 1
            or data["inspection_id"] != bundle.name):
        raise ValueError("Review target does not match this inspection")
    destination = data["store_id"]
    if destination is None:
        return RESEARCH
    if not isinstance(destination, str) or UUID(destination).hex != destination:
        raise ValueError("Invalid review target database")
    return destination


def study_records(artifacts: Path):
    """Keep pre-separation CPU studies readable without using live review results."""
    root = artifacts / "inspections"
    for folder in (root / RESEARCH, root):
        for record in sorted(folder.glob("*/inspection.json")):
            if read_target(record.parent) in (RESEARCH, None):
                yield record

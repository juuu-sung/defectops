"""Deliver inspections only to the review database chosen at creation time."""
from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID

from defectops.review_store import ReviewStore, validate_bundle
from defectops.review_target import RESEARCH, read_target


class ReviewRegistration:
    def __init__(self, output_root: Path, database_path: Path):
        self.root = output_root.resolve()
        self.store = ReviewStore(database_path)
        self.store_id: str | None = None

    def initialize(self) -> None:
        # Existing stores require explicit upgrades through the administrative CLI.
        if self.store.database_path.exists():
            self.store_id = self.store.validate()
        else:
            self.store_id = self.store.initialize()

    def _bundle(self, inspection_id: str) -> Path:
        if UUID(inspection_id).hex != inspection_id:
            raise ValueError("Non-canonical inspection ID")
        bundle = self.root / inspection_id
        if bundle.is_symlink() or not bundle.is_dir():
            raise ValueError("Inspection directory is missing or linked")
        bundle.resolve(strict=True).relative_to(self.root)
        return bundle

    def inspect(self, inspection_id: str, *, register: bool = False) -> dict:
        result = {"inspection_id": inspection_id, "status": "PENDING"}
        try:
            if not self.store_id:
                raise ValueError("Review registration is not initialized")
            bundle = self._bundle(inspection_id)
            target = read_target(bundle)
            if target == RESEARCH or bundle.parent.name == RESEARCH:
                return dict(result, status="EXCLUDED", reason="RESEARCH_ONLY")
            if target is not None and target != self.store_id:
                return dict(result, status="EXCLUDED", reason="OTHER_REVIEW_STORE")
            if register and target:
                self.store.register(bundle, require_target=True)
            else:
                _, digest = validate_bundle(bundle)
                try:
                    saved = self.store.get_inspection(inspection_id)
                except KeyError:
                    if target is None:
                        return dict(result, status="EXCLUDED", reason="LEGACY_REQUIRES_IMPORT")
                    return dict(result, reason="NOT_REGISTERED")
                if (saved["bundle_path"] != str(bundle.resolve())
                        or saved["inspection_json_sha256"] != digest):
                    raise ValueError("Registered content or path differs")
            return dict(result, status="REGISTERED")
        except (sqlite3.Error, PermissionError) as exc:
            return dict(result, reason="STORE_UNAVAILABLE", error_type=type(exc).__name__)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return dict(result, status="BLOCKED", reason="BUNDLE_OR_ID_CONFLICT",
                        error_type=type(exc).__name__)

    def scan(self, *, register: bool = False) -> Iterator[dict]:
        """Preview dispositions by default, without importing inspections."""
        for path in sorted(self.root.iterdir()):
            try:
                if UUID(path.name).hex != path.name:
                    continue
            except ValueError:
                continue
            yield self.inspect(path.name, register=register)

    def reconcile(self) -> dict:
        """Only replay explicit deliveries. Report unmarked legacy records separately."""
        counts = {"REGISTERED": 0, "PENDING": 0, "BLOCKED": 0, "EXCLUDED": 0}
        for state in self.scan(register=True):
            counts[state["status"]] += 1
        return counts

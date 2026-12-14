"""The review database schema and its explicit, transactional migrations."""

from __future__ import annotations

import sqlite3
from functools import cache
from pathlib import Path
from uuid import UUID, uuid4


APPLICATION_ID = int.from_bytes(b"DOPS", "big")
VERSION = 4
# Each published version adds tables and their immutability triggers.
_TABLES = ("inspections", "review_events", "sop_evidence_events", "action_draft_events",
           "action_approval_events", "mock_ticket_events", "review_metadata", "review_requests")
_TABLE_COUNT = {1: 2, 2: 3, 3: 6, 4: 8}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    inspection_id TEXT PRIMARY KEY,
    bundle_path TEXT NOT NULL,
    inspection_json_sha256 TEXT NOT NULL,
    record_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('completed', 'INSPECTION_FAILED')),
    model TEXT,
    model_decision TEXT,
    category TEXT,
    imported_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS review_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id TEXT NOT NULL REFERENCES inspections(inspection_id),
    revision INTEGER NOT NULL CHECK(revision > 0),
    reviewer TEXT NOT NULL,
    human_verdict TEXT NOT NULL CHECK(
        human_verdict IN ('ANOMALY_VISIBLE', 'NO_ANOMALY_VISIBLE', 'UNCERTAIN')
    ),
    note TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    UNIQUE(inspection_id, revision)
);
CREATE TABLE IF NOT EXISTS sop_evidence_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id TEXT NOT NULL,
    review_revision INTEGER NOT NULL CHECK(review_revision > 0),
    selected_by TEXT NOT NULL,
    defect_type TEXT NOT NULL CHECK(
        defect_type IN ('bent_lead', 'cut_lead', 'damaged_case', 'misplaced')
    ),
    document_id TEXT NOT NULL,
    document_revision INTEGER NOT NULL CHECK(document_revision > 0),
    catalog_sha256 TEXT NOT NULL,
    lookup_date TEXT NOT NULL,
    sources_json TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    UNIQUE(inspection_id, review_revision),
    FOREIGN KEY(inspection_id, review_revision)
        REFERENCES review_events(inspection_id, revision)
);
CREATE TABLE IF NOT EXISTS action_draft_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id TEXT NOT NULL,
    review_revision INTEGER NOT NULL CHECK(review_revision > 0),
    created_by TEXT NOT NULL,
    title TEXT NOT NULL,
    action_text TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    UNIQUE(inspection_id, review_revision),
    FOREIGN KEY(inspection_id, review_revision)
        REFERENCES sop_evidence_events(inspection_id, review_revision)
);
CREATE TABLE IF NOT EXISTS action_approval_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id TEXT NOT NULL,
    review_revision INTEGER NOT NULL CHECK(review_revision > 0),
    action_draft_event_id INTEGER NOT NULL UNIQUE
        REFERENCES action_draft_events(event_id),
    approver TEXT NOT NULL,
    decision TEXT NOT NULL CHECK(
        decision IN ('APPROVED_FOR_MOCK_TICKET', 'REJECTED')
    ),
    note TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    UNIQUE(inspection_id, review_revision),
    FOREIGN KEY(inspection_id, review_revision)
        REFERENCES action_draft_events(inspection_id, review_revision)
);
CREATE TABLE IF NOT EXISTS mock_ticket_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT NOT NULL UNIQUE,
    inspection_id TEXT NOT NULL,
    review_revision INTEGER NOT NULL CHECK(review_revision > 0),
    approval_event_id INTEGER NOT NULL UNIQUE
        REFERENCES action_approval_events(event_id),
    issued_by TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    UNIQUE(inspection_id, review_revision),
    FOREIGN KEY(inspection_id, review_revision)
        REFERENCES action_approval_events(inspection_id, review_revision)
);
CREATE TRIGGER IF NOT EXISTS inspections_no_update
    BEFORE UPDATE ON inspections BEGIN SELECT RAISE(ABORT, 'immutable inspection'); END;
CREATE TRIGGER IF NOT EXISTS inspections_no_delete
    BEFORE DELETE ON inspections BEGIN SELECT RAISE(ABORT, 'immutable inspection'); END;
CREATE TRIGGER IF NOT EXISTS review_events_no_update
    BEFORE UPDATE ON review_events BEGIN SELECT RAISE(ABORT, 'append-only review'); END;
CREATE TRIGGER IF NOT EXISTS review_events_no_delete
    BEFORE DELETE ON review_events BEGIN SELECT RAISE(ABORT, 'append-only review'); END;
CREATE TRIGGER IF NOT EXISTS sop_evidence_events_no_update
    BEFORE UPDATE ON sop_evidence_events
    BEGIN SELECT RAISE(ABORT, 'append-only SOP evidence'); END;
CREATE TRIGGER IF NOT EXISTS sop_evidence_events_no_delete
    BEFORE DELETE ON sop_evidence_events
    BEGIN SELECT RAISE(ABORT, 'append-only SOP evidence'); END;
CREATE TRIGGER IF NOT EXISTS action_draft_events_no_update
    BEFORE UPDATE ON action_draft_events
    BEGIN SELECT RAISE(ABORT, 'append-only action draft'); END;
CREATE TRIGGER IF NOT EXISTS action_draft_events_no_delete
    BEFORE DELETE ON action_draft_events
    BEGIN SELECT RAISE(ABORT, 'append-only action draft'); END;
CREATE TRIGGER IF NOT EXISTS action_approval_events_no_update
    BEFORE UPDATE ON action_approval_events
    BEGIN SELECT RAISE(ABORT, 'append-only action approval'); END;
CREATE TRIGGER IF NOT EXISTS action_approval_events_no_delete
    BEFORE DELETE ON action_approval_events
    BEGIN SELECT RAISE(ABORT, 'append-only action approval'); END;
CREATE TRIGGER IF NOT EXISTS mock_ticket_events_no_update
    BEFORE UPDATE ON mock_ticket_events
    BEGIN SELECT RAISE(ABORT, 'append-only mock ticket'); END;
CREATE TRIGGER IF NOT EXISTS mock_ticket_events_no_delete
    BEFORE DELETE ON mock_ticket_events
    BEGIN SELECT RAISE(ABORT, 'append-only mock ticket'); END;
CREATE TABLE review_metadata (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    store_id TEXT NOT NULL UNIQUE CHECK(length(store_id) = 32)
);
CREATE TABLE review_requests (
    request_id TEXT PRIMARY KEY NOT NULL CHECK(length(request_id) = 32),
    event_id INTEGER NOT NULL UNIQUE REFERENCES review_events(event_id)
);
CREATE TRIGGER review_metadata_no_update
    BEFORE UPDATE ON review_metadata BEGIN SELECT RAISE(ABORT, 'immutable store ID'); END;
CREATE TRIGGER review_metadata_no_delete
    BEFORE DELETE ON review_metadata BEGIN SELECT RAISE(ABORT, 'immutable store ID'); END;
CREATE TRIGGER review_requests_no_update
    BEFORE UPDATE ON review_requests BEGIN SELECT RAISE(ABORT, 'immutable request'); END;
CREATE TRIGGER review_requests_no_delete
    BEFORE DELETE ON review_requests BEGIN SELECT RAISE(ABORT, 'immutable request'); END;
"""


def _objects(db: sqlite3.Connection) -> dict[tuple[str, str, str], str]:
    # Include constraints, trigger bodies, foreign keys and unique keys from the
    # original CREATE statements. SQLite maintains its own internal objects.
    return {
        (kind, table, name): " ".join((sql or "").split())
        for kind, table, name, sql in db.execute(
            "SELECT type, tbl_name, name, sql FROM sqlite_master WHERE name NOT GLOB 'sqlite_*'"
        )
    }


@cache
def _reference() -> dict[tuple[str, str, str], str]:
    # Only run the trusted script in memory. executescript would implicitly
    # commit a transaction if used to migrate the user's database.
    reference = sqlite3.connect(":memory:")
    try:
        reference.executescript(_SCHEMA)
        return _objects(reference)
    finally:
        reference.close()


def validate(db: sqlite3.Connection, *, migrating: bool = False) -> str | None:
    version = db.execute("PRAGMA user_version").fetchone()[0]
    app_id = db.execute("PRAGMA application_id").fetchone()[0]
    actual = _objects(db)
    if version == 0 and not app_id and not actual and migrating:
        return None
    if version not in _TABLE_COUNT or app_id != (APPLICATION_ID if version == VERSION else 0):
        raise ValueError("Unsupported review database or another application database")
    tables = _TABLES[:_TABLE_COUNT[version]]
    expected = {key: sql for key, sql in _reference().items() if key[1] in tables}
    if actual != expected:
        raise ValueError("Invalid review schema or another application database")
    if version != VERSION:
        if migrating:
            return None
        raise ValueError("Back up this review database and run review_inspections.py --db PATH init")
    row = db.execute("SELECT store_id FROM review_metadata WHERE singleton = 1").fetchone()
    if not row or not isinstance(row[0], str) or UUID(row[0]).hex != row[0]:
        raise ValueError("Invalid review database identity")
    return row[0]


def initialize(path: Path) -> str:
    """Only this explicit path can create or migrate a review database."""
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=5, isolation_level=None)
    try:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("BEGIN IMMEDIATE")
        store_id = validate(db, migrating=True)
        if store_id is None:
            existing = _objects(db)
            for key, statement in _reference().items():
                if key not in existing:
                    db.execute(statement)
            db.execute("INSERT INTO review_metadata VALUES (1, ?)", (uuid4().hex,))
            db.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            db.execute(f"PRAGMA user_version = {VERSION}")
            store_id = validate(db)
            if db.execute("PRAGMA foreign_key_check").fetchone():
                raise ValueError("Review database contains inconsistent links")
        db.commit()
        return store_id
    finally:
        # Closing a connection rolls back an unfinished migration.
        db.close()

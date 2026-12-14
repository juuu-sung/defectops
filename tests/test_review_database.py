"""Use disposable databases to exercise all review entry points."""
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from defectops.review_registration import ReviewRegistration
from defectops.review_store import ReviewStore
from scripts.prepare_synthetic_demo import prepare
from scripts.review_inspections import main

UI = Path(__file__).resolve().parents[1] / "scripts/review_ui.py"


def legacy(path):
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript("""
            DROP TABLE review_metadata;
            DROP TABLE review_requests;
            PRAGMA application_id = 0;
            PRAGMA user_version = 3;
        """)


@pytest.mark.parametrize("sql", [
    "CREATE TABLE input_review_meta(key TEXT PRIMARY KEY, value TEXT)",
    "CREATE TABLE inspections(unrelated TEXT)",
    "CREATE TABLE inspections(inspection_id TEXT PRIMARY KEY); PRAGMA user_version=1",
    "PRAGMA application_id=42",
    "CREATE VIEW unrelated AS SELECT 1",
    "PRAGMA user_version=200",
])
def test_foreign_store_unchanged_even_on_explicit_init(tmp_path, monkeypatch, sql):
    path = tmp_path / "another.sqlite3"
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(sql)
    original = path.read_bytes()
    monkeypatch.setenv("DEFECTOPS_REVIEW_DB", str(path))
    page = AppTest.from_file(UI, default_timeout=10).run()
    assert not page.exception and page.error and not page.button
    assert main(["--db", str(path), "init"]) == 2
    assert main(["--db", str(path), "list"]) == 2
    with pytest.raises(ValueError):
        ReviewRegistration(tmp_path, path).initialize()
    assert path.read_bytes() == original


def test_reads_and_retries_cannot_create_a_database(tmp_path, monkeypatch):
    path = tmp_path / "absent.db"
    monkeypatch.setenv("DEFECTOPS_REVIEW_DB", str(path))
    page = AppTest.from_file(UI, default_timeout=10).run()
    assert not page.exception and page.error
    assert main(["--db", str(path), "list"]) == 2
    assert not path.exists()


def test_existing_empty_file_requires_explicit_creation(tmp_path):
    path = tmp_path / "unknown.db"
    path.touch()
    with pytest.raises(ValueError):
        ReviewRegistration(tmp_path, path).initialize()
    assert not path.read_bytes()
    assert main(["--db", str(path), "init"]) == 0
    assert ReviewStore(path).list_inspections() == []


def test_v3_needs_explicit_migration_and_keeps_identity_and_records(tmp_path, monkeypatch):
    path = prepare(tmp_path / "old")
    case = "synthetic-transistor-001"
    store = ReviewStore(path)
    store.add_review(case, expected_revision=0, reviewer="operator", human_verdict="UNCERTAIN", note="keep")
    history = store.review_history(case)
    legacy(path)
    original = path.read_bytes()
    monkeypatch.setenv("DEFECTOPS_REVIEW_DB", str(path))
    page = AppTest.from_file(UI, default_timeout=10).run()
    assert not page.exception and page.error
    with pytest.raises(ValueError, match="init"):
        ReviewRegistration(tmp_path, path).initialize()
    assert path.read_bytes() == original
    assert main(["--db", str(path), "init"]) == 0
    upgraded = ReviewStore(path)
    identity = upgraded.validate()
    assert len(identity) == 32
    assert upgraded.review_history(case) == history
    assert ReviewStore(path).initialize() == identity
    assert upgraded.verify(case)["status"] == "verified"
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 4
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


@pytest.mark.parametrize("change", [
    "DROP TRIGGER review_events_no_delete",
    "ALTER TABLE inspections ADD COLUMN other TEXT",
    "CREATE TABLE unrelated(id TEXT)",
    "PRAGMA application_id=0",
    "CREATE TRIGGER unrelated AFTER INSERT ON review_events BEGIN SELECT 1; END",
])
def test_damaged_or_mixed_schema_is_never_silently_repaired(tmp_path, change):
    path = tmp_path / "bad.db"
    ReviewStore(path).initialize()
    with closing(sqlite3.connect(path)) as db:
        db.execute(change)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        ReviewStore(path).initialize()
    with pytest.raises(ValueError):
        ReviewStore(path).list_inspections()
    assert path.read_bytes() == before


def test_migration_failure_rolls_back_all_schema_changes(tmp_path):
    path = prepare(tmp_path / "old")
    legacy(path)
    with closing(sqlite3.connect(path)) as db:
        db.execute("INSERT INTO review_events VALUES (1,'missing',1,'a','UNCERTAIN','note','date')")
        db.commit()
    before = path.read_bytes()
    with pytest.raises(ValueError, match="inconsistent"):
        ReviewStore(path).initialize()
    assert path.read_bytes() == before


def test_open_store_does_not_follow_database_replacement(tmp_path):
    path = tmp_path / "live.db"
    store = ReviewStore(path)
    store.initialize()
    new = tmp_path / "new.db"
    ReviewStore(new).initialize()
    new.replace(path)
    with pytest.raises(ValueError, match="changed while open"):
        store.list_inspections()

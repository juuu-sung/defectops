"""Two sessions, real SQLite transactions, retries and an interrupted writer."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
from threading import Barrier
from uuid import uuid4

import pytest
from streamlit.testing.v1 import AppTest

from defectops.review_store import ReviewConflict, ReviewStore, UnchangedReview
from scripts.prepare_synthetic_demo import prepare
from scripts.review_inspections import main

CASE = "synthetic-transistor-001"
UI = Path(__file__).resolve().parents[1] / "scripts/review_ui.py"


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = prepare(tmp_path / "demo")
    monkeypatch.setenv("DEFECTOPS_REVIEW_DB", str(path))
    return path


def comment(**overrides):
    fields = dict(expected_revision=0, reviewer="A", human_verdict="UNCERTAIN",
                  note="first observation", request_id=uuid4().hex)
    return {**fields, **overrides}


def submit(db, payload):
    return ReviewStore(db).add_review(CASE, **payload)


def tab(reviewer, note):
    app = AppTest.from_file(UI, default_timeout=15).run()
    assert not app.exception
    app.text_input[0].set_value(reviewer)
    app.selectbox[1].set_value("UNCERTAIN")
    app.text_area[0].set_value(note)
    app.checkbox[0].set_value(True)
    return app


def save(app):
    app.button[0].click().run()
    assert not app.exception


def test_old_form_cannot_overwrite_without_seeing_new_revision(db):
    a = tab("A", "first observation")
    b = tab("B", "second observation")
    save(a)
    save(b)
    store = ReviewStore(db)
    assert len(store.review_history(CASE)) == 1
    assert any("변경됐습니다" in m.value for m in b.warning)
    assert any("first observation" in m.value for m in b.text)
    assert b.text_area[0].value == "second observation"
    save(b)
    assert len(store.review_history(CASE)) == 1
    b.button[1].click().run()
    assert not b.exception and not b.checkbox[0].value
    assert b.text_area[0].value == "second observation"
    assert b.text_input[0].value == "B" and b.selectbox[1].value == "UNCERTAIN"
    assert len(store.review_history(CASE)) == 1
    b.checkbox[0].set_value(True)
    save(b)
    assert [(e["reviewer"],e["revision"]) for e in store.review_history(CASE)] == [("A",1),("B",2)]


def test_new_commit_between_conflict_and_confirmation_is_not_acknowledged(db):
    b = tab("B", "retain")
    submit(db, comment())
    save(b)
    assert "개정 1" in b.button[1].label
    submit(db, comment(expected_revision=1, note="third opinion"))
    b.button[1].click().run()
    assert not b.exception
    assert any("작성 기준은 개정 0" in m.value and "개정 2" in m.value for m in b.warning)
    assert b.text_area[0].value == "retain"
    assert len(ReviewStore(db).review_history(CASE)) == 2


def test_ui_duplicate_click_is_a_noop_but_edit_is_saved(db):
    a = tab("A", "one")
    save(a)
    save(a)
    assert any("새 개정을 만들지 않았습니다" in m.value for m in a.info)
    assert len(ReviewStore(db).review_history(CASE)) == 1
    a.text_area[0].set_value("changed")
    save(a)
    assert [e["note"] for e in ReviewStore(db).review_history(CASE)] == ["one", "changed"]


def test_ui_db_busy_preserves_draft_for_retry(db):
    a = tab("operator", "keep me")
    with closing(sqlite3.connect(db)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        save(a)
        assert any("입력을 유지" in m.value for m in a.error)
        assert a.text_area[0].value == "keep me"
        assert not ReviewStore(db).review_history(CASE)
    save(a)
    assert len(ReviewStore(db).review_history(CASE)) == 1


def test_delayed_retry_returns_original_event_and_rejects_key_reuse(db):
    payload = comment()
    first = submit(db, payload)
    second = submit(db, comment(expected_revision=1, note="updated"))
    assert submit(db, dict(payload, note="  first observation ")) == first
    assert second["revision"] == 2
    for changed in ({"note":"other"}, {"reviewer":"other"}, {"expected_revision":2},
                    {"human_verdict":"ANOMALY_VISIBLE"}):
        with pytest.raises(ValueError, match="different submission"):
            submit(db, {**payload, **changed})
    assert len(ReviewStore(db).review_history(CASE)) == 2
    with closing(sqlite3.connect(db)) as c:
        assert c.execute("SELECT COUNT(*) FROM review_requests").fetchone()[0] == 2
        with pytest.raises(sqlite3.IntegrityError):
            c.execute("DELETE FROM review_requests")


def test_unchanged_review_new_id_does_not_duplicate_or_reject_a_different_reviewer(db):
    submit(db, comment())
    with pytest.raises(UnchangedReview):
        submit(db, comment(expected_revision=1))
    assert submit(db, comment(expected_revision=1, reviewer="B"))["revision"] == 2


@pytest.mark.parametrize("token", ["", "abc", "A"*32, "0"*33, "x"*32, 1])
def test_bad_request_ids_are_rejected(db, token):
    with pytest.raises(ValueError, match="request_id"):
        submit(db, comment(request_id=token))
    assert not ReviewStore(db).review_history(CASE)


@pytest.mark.parametrize("same_request", [False, True])
def test_concurrent_writers_append_only_once(db, same_request):
    barrier = Barrier(6)
    payload = comment()

    def perform(i):
        candidate = payload if same_request else comment(reviewer=str(i))
        barrier.wait(timeout=10)
        try:
            return submit(db, candidate)
        except ReviewConflict:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(perform, range(6)))
    successes = [r for r in results if r]
    assert len(successes) == (6 if same_request else 1)
    assert all(r == successes[0] for r in successes)
    assert len(ReviewStore(db).review_history(CASE)) == 1


def test_cli_request_retry_is_stable(db, capsys):
    args = ["--db",str(db),"review","--inspection-id",CASE,"--reviewer","A",
            "--expected-revision","0","--request-id",uuid4().hex,"--verdict","UNCERTAIN","--note","one"]
    assert main(args) == 0
    first = capsys.readouterr().out
    assert main(args) == 0
    assert first == capsys.readouterr().out
    assert main([*args[:-1], "changed"]) == 2
    assert len(ReviewStore(db).review_history(CASE)) == 1

import json
import sqlite3

import pytest

from intent_mlops.assistant.activities import ActivityStore
from intent_mlops.assistant.operations import database_inventory
from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.support.store import SupportStore
from pipelines.luma_restore_evidence import collect


def test_cloud_collector_replays_real_receipts_without_changing_source(tmp_path):
    source = tmp_path / "source.db"
    repo = SQLiteRepository(source)
    repo.initialize()
    support = SupportStore(repo)
    support.seed_demo()
    activities = ActivityStore(support)
    actor = {"id": "customer-linh", "role": "CUSTOMER"}
    request = support.save_request(actor["id"], "private-key", "private text", {
        "kind": "SUPPORTED", "flow": "calculator", "version": "fixture"})
    payload = {"request_id": request["id"], "kind": "calculator",
               "parameters": {"expression": "2 + 3"}, "confirmed": False,
               "selection_source": "MODEL_SUGGESTION"}
    activities.execute(actor, "private-activity-key", payload)
    with sqlite3.connect(source) as c:
        c.execute("INSERT INTO support_sessions VALUES (?, ?, ?, ?)",
                  ("private-token", actor["id"], "private-csrf", 1))
    before = database_inventory(source)
    report = collect(source, tmp_path / "recovery", {"commit": "fixture"})
    assert report["receipt_replay"]["intakes_replayed"] == 1
    assert report["receipt_replay"]["activities_replayed"] == 1
    assert report["session_rows"]["support_sessions"]["expired_at_check"] == 1
    assert report["source_content_unchanged_during_check"]
    assert database_inventory(source) == before
    assert (tmp_path / "recovery/backup.db").stat().st_mode & 0o777 == 0o600
    for private in ("private-key", "private text", "private-token", "private-csrf"):
        assert private not in json.dumps(report)
    with pytest.raises(FileExistsError):
        collect(source, tmp_path / "recovery", {})
    assert database_inventory(source) == before


def test_refuses_workspace_containing_source(tmp_path):
    with pytest.raises(ValueError, match="must not contain"):
        collect(tmp_path / "source.db", tmp_path, {})

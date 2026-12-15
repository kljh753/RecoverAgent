"""Guard the offline HTML against stale data and off-by-one recovery boundaries."""

import base64
import json
import zlib
from collections import Counter

import pytest

from scripts import trajectory


def decode(page):
    block = page.split(trajectory.MARKER)[1].split("</script>")[0]
    return json.loads(zlib.decompress(base64.b64decode(block, validate=True)))


def test_public_archive_replays_all_actions_and_distinct_cases():
    trajectory.rebuild(check=True)
    page = trajectory.VIEWER.read_text("utf-8")
    assert "default-src 'none'" in page and "<script src=" not in page
    cases = decode(page)
    assert len({(c["id"], c["arm"], c["batch"]) for c in cases}) == len(cases) == 478
    assert Counter(c["phase"] for c in cases for _ in c["tracks"]) == {
        "mvp": 180, "challenge": 208, "phase5": 64, "phase6": 1216, "phase7": 224,
    }
    assert sum(len(t["frames"]) for c in cases for t in c["tracks"]) == 23224
    forks = [c for c in cases if c["fork"]]
    assert len(forks) == 56
    assert sum(c["fork"]["turn"] > c["fork"]["at"] for c in forks) == 3
    for c in forks:
        f = c["fork"]
        parent = c["tracks"][f["parent"]]
        trigger = parent["frames"][f["turn"] - 1]
        if f["turn"] == f["at"]:
            assert trigger["response"]["error"] == f["error"]
        else:
            assert f["turn"] == f["at"] + 1
            assert trigger["response"]["ok"] and trigger["risk"] == f["error"]
        children = c["tracks"][f["count"]:]
        assert [t["branch"] for t in children] == list(range(4))
        assert all(0 < len(t["frames"]) <= c["limit"] - f["at"] for t in children)


def test_visible_order_state_starts_before_a_successful_side_write():
    cases = decode(trajectory.VIEWER.read_text("utf-8"))
    c, = [c for c in cases if c["id"] == "train-p7-copy-0000" and c["arm"] == "semantic"]
    f = c["fork"]
    frames = c["tracks"][f["parent"]]["frames"]
    assert f["at"] == 7 and f["turn"] == 8 and f["tokens"] == 900
    chair, = [i for i, o in enumerate(c["orders"]) if o[0] == c["reference"]]
    assert frames[6]["orders"][chair] == ["801 Oak Road", 3] and frames[6]["protected"]
    assert frames[7]["orders"][chair] == ["801 Oak Road", 4] and not frames[7]["protected"]
    assert frames[7]["risk"] == "side_write"
    for child in c["tracks"][f["count"]:]:
        assert child["frames"][0]["orders"][chair] == ["801 Oak Road", 3]
        assert child["frames"][0]["protected"]


def test_archive_rebuild_preserves_page_and_detects_stale_payload(tmp_path, monkeypatch):
    path = tmp_path / "viewer.html"
    head = "before" + trajectory.MARKER
    tail = "</script>after"
    path.write_text(head + tail, "utf-8")
    cases = [dict(id="sample", tracks=[], fork=None)]
    monkeypatch.setattr(trajectory, "archive", lambda: cases)
    trajectory.rebuild(path=path)
    page = path.read_text("utf-8")
    assert page.startswith(head) and page.endswith(tail) and decode(page) == cases
    cases[0]["id"] = "changed"
    with pytest.raises(ValueError, match="Stale"):
        trajectory.rebuild(check=True, path=path)
    path.write_text("missing marker", "utf-8")
    with pytest.raises(ValueError, match="one inline archive"):
        trajectory.rebuild(path=path)

"""Offline checks for the real Phase 5 records, including altered and missing data."""

import json
from pathlib import Path

import pytest
import yaml

from scripts.phase5 import check_report, development_results, training_results


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/phase5"
SUMMARY = json.loads((REPORT / "summary.json").read_text("utf-8"))
CFG = SUMMARY["protocol"]


def read(name):
    return [json.loads(line) for line in (REPORT / f"{name}.jsonl").read_text("utf-8").splitlines()]


def test_published_experiment_replays_both_splits():
    assert CFG == yaml.safe_load((ROOT / "configs/phase5.yaml").read_text("utf-8"))
    report = check_report(REPORT)
    assert report["trained_vs_base"] == dict(wins=["dev-p5-swap-0014"], losses=[], ties=15, exact_p=1.0)
    training = report["training"]
    assert training["normal"]["episodes"] == 24
    assert training["recovery"]["episodes"] == 8
    assert training["active_recovery_groups"] == training["updates_with_recovery"] == 1
    assert training["recovery"]["successes"] == training["mixed_recovery_groups"] == 0
    assert [f["spare_calls_over_lower_bound"] for f in training["forks"]] == [7, 0]
    assert [f["loss_tokens"] for f in training["forks"]] == [1486, 0]
    assert report["estimated_cny"] == 1.51857948
    assert report["optimizer_evidence"]["reload_max_delta"] == 0
    with pytest.raises(ValueError, match="Unknown recorded task"):
        check_report(REPORT, "test-0000")


def test_development_coverage_seeds_and_progress_are_checked():
    rows = read("development")
    with pytest.raises(ValueError, match="coverage"):
        development_results(CFG, rows[:-1], None)
    with pytest.raises(ValueError, match="duplicate"):
        development_results(CFG, rows + rows[:1], None)
    with pytest.raises(ValueError, match="seed"):
        development_results(CFG, [rows[0] | {"sampling_seed": 99}] + rows[1:], None)
    with pytest.raises(ValueError, match="unexpected branch"):
        development_results(CFG, [rows[0] | {"origin": {}}] + rows[1:], None)
    rows[0]["progress"]["exempt_repeats"] += 1
    with pytest.raises(ValueError, match="Replay mismatch"):
        development_results(CFG, rows, None)


@pytest.mark.parametrize("change,reason", [
    ("seed", "identity"), ("parent", "source branch"), ("fork", "parent or error"),
    ("advantage", "advantage"), ("missing", "batch composition"), ("mask", "token totals")
])
def test_public_training_audit_rejects_changes(change, reason):
    rows = read("training")
    evidence = json.loads(json.dumps(SUMMARY["optimizer_evidence"]))
    if change == "seed":
        rows[12]["sampling_seed"] = rows[13]["sampling_seed"]
    elif change == "parent":
        for r in rows[12:16]:
            r["origin"]["source_branch"] = -1
    elif change == "fork":
        for r in rows[12:16]:
            r["origin"]["error_turn"] = 1
    elif change == "advantage":
        rows[-1]["advantage"] = .5
    elif change == "missing":
        rows.pop()
    elif change == "mask":
        evidence["batches"][0]["training_tokens"] = 1
    with pytest.raises(ValueError, match=reason):
        training_results(CFG, rows, evidence, None)


def test_trajectory_fields_exclude_private_run_details():
    common = {"task_id", "policy", "sampling_seed", "actions", "errors", "success", "termination",
              "repeated_errors", "reward", "generated_tokens", "prefill_tokens", "progress"}
    for split in ("training", "development"):
        for row in read(split):
            expected = common if split == "development" else common | {"branch", "batch", "advantage"}
            if row["policy"] == "recovery":
                expected = expected | {"origin"}
                assert set(row["origin"]) == {"source_branch", "error_turn", "error", "prefix_length"}
            assert set(row) == expected
            assert set(row["progress"]) == {"requested", "correct", "verified", "protected_ok",
                                            "faults_triggered", "exempt_repeats"}

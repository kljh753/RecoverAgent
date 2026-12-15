"""Semantic selection uses a failed parent but never its offending action as context."""

import json
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import yaml

from recoveragent.environment import OrderEnv
from recoveragent.experiment import start_run
from recoveragent.hard_tasks import CHAINS, hard_tasks, protocol_digest
from recoveragent.recovery import first_error, select_points, semantic_point
from recoveragent.schedule import PILOT_ARMS, arm_config, training_batches
from recoveragent.tasks import evaluation_tasks, training_tasks
from recoveragent.trainer import build_datum, recovery_metrics
from scripts import phase7
from scripts.audit import compare_semantic
from scripts.compare import public_episode
from scripts.phase5 import restore_parent
from test_phase5 import witness
from test_rollout import command, run_fixture

CONFIG = Path("configs/phase7.yaml")
CFG = yaml.safe_load(CONFIG.read_text("utf-8"))
SEM = arm_config(CFG, "semantic")
TRAIN = training_tasks(CFG)
DEV = evaluation_tasks(CFG | {"evaluation_split": "dev"})
LIMITS = {k: v for k, v in CFG["rollout"].items() if k != "temperature"}
REPORT = Path("reports/phase7")


def test_semantic_pilot_is_disjoint_balanced_and_solvable():
    old = [t for split, n, formal in (("train", 128, False), ("dev", 16, False),
                                      ("train", 128, True), ("test", 64, True))
           for t in hard_tasks(split, n, 62027 if formal else 42, formal=formal)]
    assert len(TRAIN) == 24 and len(DEV) == 32
    assert len({t.orders[0].customer for t in TRAIN + DEV}) == 56
    ids = {o.order_id for t in TRAIN + DEV for o in t.orders}
    assert len(ids) == 56 * 6 and ids.isdisjoint(o.order_id for t in old for o in t.orders)
    assert {t.template for t in TRAIN} == {"dispatch", "agent"}
    assert {t.template for t in DEV} == {"manifest", "email"}
    assert Counter(t.kind for t in DEV) == {"copy": 16, "swap": 8, "triple": 8}
    for chain in CHAINS:
        for style in ("email", "manifest"):
            group = [t for t in DEV if t.fault_plan == chain and t.template == style]
            assert Counter(t.kind for t in group) == {"copy": 2, "swap": 1, "triple": 1}
            assert {t.reverse for t in group if t.kind == "copy"} == {True, False}
    blocks = training_batches(CFG)
    assert blocks == training_batches(SEM) and len(blocks) == 6
    for _, block in blocks:
        assert [t.kind for t in block] == ["copy", "swap", "triple", "copy"]
    for slot in range(4):
        assert {block[slot].fault_plan for _, block in blocks[:4]} == set(CHAINS)
    for task in TRAIN + DEV:
        assert all(o.order_id not in task.instruction and o.address not in task.instruction
                   for o in task.orders)
        assert run_fixture(witness(task), task, **LIMITS).success
    with pytest.raises(ValueError, match="dev"):
        evaluation_tasks(CFG | {"evaluation_split": "test"})


def test_cli_locks_the_two_pilot_arms(tmp_path, monkeypatch):
    monkeypatch.setattr("recoveragent.experiment.open_log", lambda _, meta: meta)
    for name, switches in PILOT_ARMS.items():
        cfg, meta = start_run(CONFIG, tmp_path / name, 2.65, name, **switches)
        assert cfg == arm_config(CFG, name)
        assert meta["protocol_digest"] == protocol_digest(cfg) == CFG["protocol_digest"]
    for args in [dict(recovery=False), dict(recovery_selection="failed_only"), dict(steps=20),
                 dict(min_spare_calls=1), dict(batch_offset=1), dict(evaluation_split="test")]:
        with pytest.raises(ValueError):
            start_run(CONFIG, tmp_path / "invalid", 2.65, "invalid", **args)
        assert not (tmp_path / "invalid").exists()
    with pytest.raises(ValueError, match="strategy"):
        start_run(Path("configs/phase5.yaml"), tmp_path / "invalid", 1, "bad",
                  recovery_selection="semantic_first")


def parent_fixture(reason, task=TRAIN[0], prefix=None):
    source = next(o for o in task.orders if o.order_id == task.reference_id)
    other = next(o for o in task.orders if o.order_id == task.additional[0][0])
    target = next(o for o in task.orders if o.order_id == task.target_id)
    bad = {
        "side_write": command("update_order", order_id=source.order_id, version=source.version,
                              address=source.address),
        "wrong_address": command("update_order", order_id=other.order_id, version=other.version,
                                 address="9 Bad Street"),
        "wrong_match": command("verify_order", order_id=target.order_id, address=target.address),
    }[reason]
    prefix = witness(task)[:2] if prefix is None else prefix
    return run_fixture((prefix + [bad] + [command("get_order", order_id=other.order_id)] * 16)[:16],
                       task, **LIMITS)


@pytest.mark.parametrize("reason", ["side_write", "wrong_address", "wrong_match"])
def test_branch_before_semantic_decision_reruns_action_and_masks_the_right_prefix(reason):
    task = TRAIN[0]
    parent = parent_fixture(reason)
    assert not parent.success and all(s.observation["ok"] for s in parent.steps)
    assert first_error(parent, 0, 16) is None
    (point,), count = select_points([parent] * 4, SEM, 1)
    assert count == 1 and point.origin.error == reason and point.origin.error_turn == 3
    assert point.origin.consumed_calls == 2 and point.snapshot == OrderEnv(task).snapshot()
    assert list(point.prefix) == parent.tokens[:parent.steps[2].start]
    assert compare_semantic([parent] * 4, SEM, 1)["gained_slots"] == 1
    full = witness(task)
    ok = run_fixture(full[2:], task, point=point, **LIMITS)
    bad = run_fixture([s.text for s in parent.steps[2:]], task, point=point, **LIMITS)
    assert ok.success and not bad.success and len(bad.steps) == 14
    assert bad.final_orders == parent.final_orders
    assert semantic_point(bad, 0, 16) is None
    assert ok.reward == pytest.approx(1 - .01 * (len(full) - 2))
    start = point.origin.prefix_length
    assert ok.tokens[:start] == list(point.prefix) and ok.mask[start] and not any(ok.mask[:start])
    datum = build_datum(ok, .5)
    assert all(not any(t.data[:start - 1]) for t in datum.loss_fn_inputs.values())
    assert datum.loss_fn_inputs["advantages"].data[start - 1] == .5
    metrics = recovery_metrics([parent] * 4, [ok, bad] * 2, SEM["training"], count)
    assert metrics["semantic/groups"] == 1 and metrics["semantic/successes"] == 2
    assert metrics["semantic/loss_tokens"] == 2 * (sum(ok.mask) + sum(bad.mask))
    row = public_episode("normal", parent.record() | {"sampling_seed": 0})
    state, limits, _ = restore_parent(row, task, asdict(point.origin), SEM)
    assert state == point.snapshot and limits["max_tool_calls"] == 14
    with pytest.raises(ValueError, match="decision mismatch"):
        restore_parent(row, task, asdict(point.origin) | {"error_turn": 4}, SEM)
    with pytest.raises(ValueError, match="semantic parent"):
        restore_parent(row, task, asdict(point.origin), CFG)


def test_snapshot_keeps_concurrent_version_fault_queue_and_random_state():
    task = TRAIN[0]
    actions = witness(task)
    # Both forced failures and the read after the conflict precede the wrong side write.
    prefix = actions[:8]
    parent = parent_fixture("side_write", task, prefix=prefix)
    point = semantic_point(parent, 0, 16)
    assert point.origin.consumed_calls == 8 and parent.steps[6].observation["error"] == "version_conflict"
    assert point.snapshot == parent.steps[6].error_snapshot
    assert point.snapshot.rng_state != OrderEnv(task).snapshot().rng_state
    assert OrderEnv.restore(point.snapshot).fault_count == 0
    child = run_fixture(actions[8:], task, point=point, **LIMITS)
    assert child.success and child.progress.faults_triggered == 0 and child.progress.protected_ok
    assert child.final_orders == run_fixture(actions, task, **LIMITS).final_orders
    assert not OrderEnv.restore(point.snapshot).success


def test_semantic_priority_and_ordinary_fallback_keep_training_only():
    task = TRAIN[0]
    successful = run_fixture(witness(task), task, **LIMITS)
    assert semantic_point(successful, 0, 16) is None
    assert semantic_point(parent_fixture("side_write", DEV[0]), 0, 16) is None
    bad = parent_fixture("wrong_match")
    other = run_fixture(witness(task)[:6] + [witness(task)[1]] * 10, task, **LIMITS)
    assert not other.success
    assert select_points([other, successful] * 2, SEM, 1) == select_points([other, successful] * 2, CFG, 1)
    (point,), _ = select_points([successful, other, bad, bad], SEM, 1)
    assert point.origin.source_branch == 2 and point.origin.error == "wrong_match"
    assert semantic_point(parent_fixture("side_write", prefix=[witness(task)[0]] * 11), 0, 16) is None
    assert semantic_point(replace(bad, success=True), 0, 16) is None
    early = semantic_point(parent_fixture("side_write", prefix=[]), 0, 16)
    assert early.origin.consumed_calls == 0
    assert run_fixture(witness(task), task, point=early, **LIMITS).success


def test_public_pilot_replays_every_fork_and_paired_customer():
    s = phase7.check_report(REPORT)
    assert s["protocol"] == CFG
    assert [s["development"][p]["successes"] for p in phase7.POLICIES] == [4, 6, 7]
    assert s["semantic_vs_recovery"] == dict(wins=["dev-p7-copy-0027"], losses=[], ties=31,
                                             exact_p=1, delta_pp=3.125)
    assert s["estimated_cny"] == 5.70610461
    assert s["training"]["recovery"]["recovery"]["successes"] == 3
    sem = s["training"]["semantic"]
    assert sem["semantic_groups"] == sem["semantic_active"] == 3
    assert sem["semantic_successes"] == sem["mixed_recovery_groups"] == 0
    assert sem["semantic_loss_tokens"] == 3264 < sem["recovery_loss_tokens"] == 4418
    for arm in phase7.ARMS:
        proof = s["optimizer_evidence"][arm]
        assert proof["selector_replay"]["changed_prompts"] == 3
        assert proof["reload_max_delta"] == 0 < proof["initial_final_max_delta"]


def test_pilot_rejects_invalid_evidence_seeds_and_parent_steps():
    recorded = json.loads((REPORT / "summary.json").read_text("utf-8"))
    evidence = recorded["optimizer_evidence"]["semantic"]
    rows = phase7.read(REPORT, "training-semantic")
    bad = deepcopy(evidence)
    bad["selector_replay"]["changed_prompts"] = 4
    with pytest.raises(ValueError, match="selector comparison"):
        phase7.train_arm(CFG, "semantic", rows, bad)
    for row in rows:
        if row["batch"] == 1 and "origin" in row:
            row["origin"]["error_turn"] -= 1
    with pytest.raises(ValueError, match="decision mismatch"):
        phase7.train_arm(CFG, "semantic", rows, evidence)
    dev = phase7.read(REPORT, "development")
    dev[-1]["sampling_seed"] += 1
    with pytest.raises(ValueError, match="sampling seed"):
        phase7.score_policies(CFG, dev, "dev", phase7.POLICIES, phase7.EVAL_CAP)


def test_repeated_semantic_risk_counts_once_per_suffix_and_excludes_tool_fallback():
    stats = phase7.diagnose_forks(SEM, phase7.read(REPORT, "training-semantic"))
    assert [v["same_risk"] for v in stats.values()] == [1, 4, 3]
    assert [v["positive_failure"] for v in stats.values()] == [3, 2, 1]
    assert sum(v["branches"] for v in stats.values()) == 12
    assert sum(v["copied"] for v in stats.values()) == 1
    assert all(v["copied_without_side_write"] == 0 for v in stats.values())


def test_historical_candidates_exclude_old_test_and_extra_ordinary_slot():
    old = Path("reports/phase6")
    cfg = json.loads((old / "summary.json").read_text("utf-8"))["protocol"]
    counts = [phase7.opportunities(cfg, phase7.read(old, "training-" + arm))
              for arm in ("grpo", "recovery", "margin")]
    assert [c["ordinary"] for c in counts] == [240] * 3
    assert [c["viable"] for c in counts] == [35, 37, 32]
    assert [len(c["eligible_batches"]) for c in counts] == [14, 15, 13]
    assert sum(c["no_prior_error"] for c in counts) == 46

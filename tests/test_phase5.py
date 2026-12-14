"""Reachability witnesses live only in tests. Neither training nor evaluation calls them."""

from collections import Counter
from dataclasses import replace
from itertools import batched, product
from pathlib import Path

import pytest
import yaml

from recoveragent.environment import MultiOrderSnapshot, OrderEnv
from recoveragent.experiment import start_run, summarize
from recoveragent.hard_tasks import CHAINS, KINDS, hard_tasks, protocol_digest
from recoveragent.protocol import Call
from recoveragent.recovery import first_error, select_points
from recoveragent.reward import Progress, reward
from recoveragent.tasks import evaluation_tasks, training_tasks
from recoveragent.trainer import build_datum, recovery_metrics, training_batches
from scripts.audit import compare_selection
from scripts.compare import public_episode
from scripts.replay import replay_episode
from test_rollout import command, run_fixture


CONFIG = Path("configs/phase5.yaml")
CFG = yaml.safe_load(CONFIG.read_text("utf-8"))
TRAIN = training_tasks(CFG)
DEV = evaluation_tasks(CFG | {"evaluation_split": "dev"})
LIMITS = {k: v for k, v in CFG["rollout"].items() if k != "temperature"}


def witness(task):
    """Check one feasible path using versions and original addresses read through the tools."""
    env = OrderEnv(task)
    actions = []

    def tool(name, **args):
        actions.append(command(name, **args))
        return env.execute(Call(name, args))

    listing = tool("search_order", customer=task.orders[0].customer)["orders"]
    assert {row["order_id"] for row in listing} == env.orders.keys()
    targets = task.targets
    read_ids = list(targets) + ([task.reference_id] if task.reference_id else [])
    observed = {k: tool("get_order", order_id=k)["order"] for k in read_ids}
    if task.kind == "copy":
        targets[task.target_id] = observed[task.reference_id]["address"]
    if task.kind == "swap":
        a, b = targets
        targets[a], targets[b] = observed[b]["address"], observed[a]["address"]
    for key, address in targets.items():
        version = observed[key]["version"]
        for attempt in range(3):
            result = tool("update_order", order_id=key, version=version, address=address)
            if result["ok"]:
                break
            assert result["error"] in {"version_conflict", "temporary_failure"}
            version = tool("get_order", order_id=key)["order"]["version"]
        assert result["ok"] and tool("verify_order", order_id=key, address=address)["matches"]
    assert env.success and len(actions) <= LIMITS["max_tool_calls"]
    return actions


def test_split_balanced_disjoint_and_held_out_wording():
    assert (len(TRAIN), len(DEV)) == (128, 16)
    assert {t.template for t in TRAIN} == {"dispatch", "agent"}
    assert {t.template for t in DEV} == {"memo"}
    assert {o.customer for t in TRAIN for o in t.orders}.isdisjoint(
        o.customer for t in DEV for o in t.orders)
    assert {o.order_id for t in TRAIN for o in t.orders}.isdisjoint(
        o.order_id for t in DEV for o in t.orders)
    for split in (TRAIN, DEV):
        assert len({t.orders[0].customer for t in split}) == len(split)
        for block in batched(split, 16):
            assert {(t.kind, t.fault_plan) for t in block} == set(product(KINDS, CHAINS))
        for t in split:
            assert len(t.orders) == len({o.item for o in t.orders}) == 6
            assert len(t.targets) == (3 if t.kind == "triple" else 2)
            assert all(o.order_id not in t.instruction and o.address not in t.instruction
                       for o in t.orders)
            assert (t.secondary_fault is not None) == (t.kind in {"swap", "triple"})
            assert t.reference_id not in t.targets
            assert not OrderEnv(t).correct_targets
    assert Counter((t.kind, t.fault_plan, t.secondary_fault) for t in TRAIN
                   if t.secondary_fault) == Counter({k: 4 for k in product(
                       ("swap", "triple"), CHAINS, ("conflict", "temporary"))})
    initial = [task for _, block in training_batches(CFG)[:2] for task in block[:3]]
    assert {t.kind for t in initial} == set(KINDS)
    assert {t.fault_plan for t in initial} == set(CHAINS)


def test_phase5_split_guard_and_ablation(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="--split dev"):
        start_run(CONFIG, tmp_path / "no-test", 1, "test", evaluation_split="test")
    with pytest.raises(ValueError, match="dev"):
        evaluation_tasks(CFG)
    with pytest.raises(ValueError):
        hard_tasks("test", 16, 42)
    monkeypatch.setattr("recoveragent.experiment.open_log", lambda *args: None)
    standard, _ = start_run(CONFIG, tmp_path / "standard", 1, "standard", recovery=False)
    assert not standard["training"]["recovery_enabled"]
    v1, _ = start_run(CONFIG, tmp_path / "ablation", 1, "ablation", recovery_selection="failed_only")
    assert v1["training"]["recovery_selection"] == "failed_only"
    assert training_tasks(standard) == training_tasks(v1) == TRAIN
    assert protocol_digest(CFG) == protocol_digest(CFG | {"evaluation_split": "dev"})
    assert protocol_digest(CFG) != protocol_digest(v1)
    with pytest.raises(ValueError, match="strategy"):
        start_run(CONFIG, tmp_path / "invalid", 1, "invalid", recovery_selection="unknown")


def test_reachability_and_fresh_verification_of_all_144_tasks():
    for task in TRAIN + DEV:
        actions = witness(task)
        trace = run_fixture(actions, task, **LIMITS)
        assert trace.success and trace.termination == "verified"
        assert trace.progress == Progress(len(task.targets), len(task.targets), len(task.targets),
                                          True, 2 + int(bool(task.secondary_fault)), trace.repeated_errors)
        assert trace.reward == pytest.approx(1 - .01 * len(actions))
        partial = run_fixture(actions[:-1], task, max_tool_calls=len(actions) - 1)
        assert not partial.success and partial.progress.correct == len(task.targets)
        assert partial.progress.verified == len(task.targets) - 1
        assert partial.reward == pytest.approx(.30 * (len(task.targets) - 1) / len(task.targets)
                                               - .01 * (len(actions) - 1))
        assert summarize([trace, partial])["missing_verification"] == 1


def test_independent_secondary_queue_restore_and_irreversible_mistake():
    task = next(t for t in TRAIN if t.kind == "triple" and t.secondary_fault == "conflict")
    env = OrderEnv(task)
    before = env.snapshot()
    assert isinstance(before, MultiOrderSnapshot)
    other, address = task.additional[0]
    assert env.min_remaining_calls() == 9
    write = Call("update_order", dict(order_id=other, version=env.orders[other].version, address=address))
    assert env.execute(write)["error"] == "version_conflict"
    assert env.fault_count == 2 and env.remaining_faults == task.fault_plan
    after = env.snapshot()
    assert after.other_faults == ((other, ()),)
    assert OrderEnv.restore(after).snapshot() == after
    clone = OrderEnv.restore(before)
    assert clone.execute(write)["error"] == "version_conflict"
    assert clone.snapshot() == after
    with pytest.raises(ValueError, match="independent fault queue"):
        OrderEnv.restore(replace(before, other_faults=()))
    untouched = next(o for o in task.orders if o.order_id not in task.targets)
    for i, address in enumerate(("32 Pine Street", untouched.address)):
        assert env.execute(Call("update_order", dict(order_id=untouched.order_id,
                               version=untouched.version + i, address=address)))["ok"]
    assert not env.protected_ok and env.min_remaining_calls() == 0
    assert clone.protected_ok


def test_repeat_penalty_and_terminal_ordering():
    task = next(t for t in TRAIN if t.fault_plan == ("temporary", "temporary"))
    version = OrderEnv(task).orders[task.target_id].version
    key = dict(order_id=task.target_id, address=task.destination)
    stale = command("update_order", version=version + 1, **key)
    valid = command("update_order", version=version, **key)
    trace = run_fixture([stale, stale, valid, valid], task, max_tool_calls=4)
    assert trace.repeated_errors == 2 and trace.progress.exempt_repeats == 1
    assert trace.progress.faults_triggered == 2 and trace.reward == pytest.approx(-.09)
    assert summarize([trace])["penalized_repeats"] == 1
    state = Progress(3, 3, 3, True, 3, 0)
    assert reward(True, 10, 16, state) > reward(False, 0, 1, replace(state, verified=2))
    assert reward(False, 10, 16, replace(state, verified=0)) > reward(
        False, 0, 1, replace(state, protected_ok=False))
    with pytest.raises(ValueError, match="exemption"):
        reward(True, 0, 1, replace(state, exempt_repeats=1))


def test_select_failed_first_reuse_exact_prefix_and_mask():
    task = TRAIN[3]
    actions = witness(task)
    complete = run_fixture(actions, task, **LIMITS)
    failed = run_fixture(actions[:-1] + [actions[1]], task, **LIMITS)
    assert complete.success and not failed.success
    points, count = select_points([complete, failed, complete, failed], CFG, 1)
    assert count == len(points) == 1 and points[0].origin.source_branch == 1
    earlier = CFG | {"training": CFG["training"] | {"recovery_selection": "failed_only"}}
    assert select_points([complete] * 4, earlier, 1) == ([], 0)
    assert first_error(complete, 0, 16) is None
    dev = run_fixture(witness(DEV[3]), DEV[3], **LIMITS)
    assert select_points([dev] * 4, CFG, 1) == ([], 0)
    for normal, source in [([complete] * 4, "success"), ([failed] * 4, "failure")]:
        (point,), count = select_points(normal, CFG, 1)
        assert count == 1
        turn = point.origin.error_turn
        assert list(point.prefix) == complete.tokens[:complete.steps[turn].start]
        left = run_fixture(actions[turn:], task, point=point, **LIMITS)
        right = run_fixture([actions[1]] * (16 - turn), task, point=point, **LIMITS)
        assert left.success and not right.success and left.progress.faults_triggered == 2
        assert left.final_orders == complete.final_orders and right.final_orders == point.snapshot.orders
        assert select_points([right] * 4, CFG, 1) == ([], 0)
        start = point.origin.prefix_length - 1
        datum = build_datum(left, 1.)
        assert all(not any(t.data[:start]) for t in datum.loss_fn_inputs.values())
        assert datum.loss_fn_inputs["advantages"].data[start] == 1.
        stats = recovery_metrics(normal, [left, right] * 2, CFG["training"], count)
        assert stats["recovery/mixed_outcome_groups"] == stats[f"recovery/from_{source}_groups"] == 1
        assert stats[f"recovery/from_{source}_loss_tokens"] == 2 * (sum(left.mask) + sum(right.mask))


def test_public_replay_detects_forged_progress():
    task = DEV[1]
    trace = run_fixture(witness(task), task, **LIMITS)
    row = public_episode("base", trace.record() | dict(sampling_seed=42))
    replay_episode(row, task, LIMITS)
    row["progress"]["verified"] = 0
    with pytest.raises(ValueError, match="Replay mismatch"):
        replay_episode(row, task, LIMITS)


def test_shortfall_fills_from_other_successes_only_after_all_failures():
    cfg = CFG | {"training": CFG["training"] | {"recovery_sampling_ratio": .5}}
    success = run_fixture(witness(TRAIN[0]), TRAIN[0], **LIMITS)
    actions = witness(TRAIN[3])
    failure = run_fixture(actions[:-1] + [actions[1]], TRAIN[3], **LIMITS)
    initial = [success] * 4 + [failure] * 4
    for batch in range(1, 5):
        points, count = select_points(initial, cfg, batch)
        assert count == 2 and [p.snapshot.task for p in points] == [TRAIN[3], TRAIN[0]]
    # Traces sampled later to fill slots may not influence counterfactual selection.
    late = run_fixture(witness(TRAIN[1]), TRAIN[1], **LIMITS)
    result = compare_selection(initial + [late] * 4, cfg, 1)
    assert result == Counter(batches=1, slots=2, failed_only_groups=1, failed_first_groups=2,
                             failed_candidates=1, failed_candidates_one_spare=1, failed_groups_one_spare=1,
                             extra_groups=1, extra_candidates_when_short=1)


def test_irreversible_error_and_too_late_fault_cannot_seed_a_branch():
    task = TRAIN[3]
    untouched = next(o for o in task.orders if o.order_id not in task.targets)
    write = command("update_order", order_id=untouched.order_id,
                    version=untouched.version, address=untouched.address)
    read = command("get_order", order_id=untouched.order_id)
    trace = run_fixture([write, write] + [read] * 14, task, **LIMITS)
    assert trace.reward < -.5 and not trace.progress.protected_ok
    assert first_error(trace, 0, 16, allow_success=True) is None
    stale = command("update_order", order_id=task.target_id, version=100, address=task.destination)
    late = run_fixture([read] * 7 + [stale] + [read] * 8, task, **LIMITS)
    assert first_error(late, 0, 16, allow_success=True) is None
    tight = run_fixture([read] * 6 + [stale] + [read] * 9, task, **LIMITS)
    assert first_error(tight, 0, 16).origin.error_turn == 7
    assert first_error(tight, 0, 16, min_spare_calls=1) is None
    guarded = CFG | {"training": CFG["training"] | {"min_spare_calls": 1}}
    assert select_points([tight] * 4, guarded, 1) == ([], 0)
    with pytest.raises(ValueError, match="min_spare_calls"):
        select_points([tight] * 4, CFG | {"training": CFG["training"] | {"min_spare_calls": -1}}, 1)

"""Protocol tests use prescribed actions for reachability, never as policy results."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from recoveragent.challenge import case_seed, challenge_tasks, protocol_digest
from recoveragent.environment import OrderEnv
from recoveragent.experiment import sampling_seed, start_run
from recoveragent.protocol import Call, parse_call
from recoveragent.recovery import first_error
from recoveragent.tasks import evaluation_tasks, make_tasks
from scripts.audit import replay_batch
from scripts.challenge import check_report, factor_effects, replay_split
from test_rollout import CharTokenizer, command, run_fixture


ROOT = Path(__file__).parents[1]
REPORT = ROOT / "reports/challenge"
CFG = yaml.safe_load((ROOT / "configs/challenge.yaml").read_text())
DEV = evaluation_tasks(CFG | {"evaluation_split": "dev"})
LIMIT = CFG["rollout"]["max_tool_calls"]


def test_matched_design_and_split_isolation():
    test = evaluation_tasks(CFG | {"evaluation_split": "test"})
    assert test == challenge_tasks("test", 8, CFG["seed"])
    assert len(DEV) == 16 and len(test) == len({t.task_id for t in test}) == 64
    assert {t.template for t in test} & {t.template for t in DEV} == {"direct"}
    assert Counter(t.template for t in test) == {"direct": 32, "ticket": 16, "letter": 16}
    assert len({t.seed for t in test}) == 8
    worlds = [make_tasks("train", 100) + make_tasks("test", 50) + make_tasks("demo", 4),
              challenge_tasks("train", 8, CFG["seed"]), DEV, test]
    for field in ("customer", "order_id"):
        seen = set()
        for group in worlds:
            ids = {getattr(o, field) for t in group for o in t.orders}
            assert seen.isdisjoint(ids)
            seen.update(ids)
    for i in range(0, len(test), 8):
        block = test[i:i + 8]
        assert len({(t.orders, t.seed, t.target_id, t.destination) for t in block}) == 1
        assert len({sampling_seed(CFG, 0, int(t.task_id.split("-")[-1]), 0) for t in block}) == 1
        assert len({(len(t.targets), len(t.fault_plan), t.template) for t in block}) == 8
        assert len({t.instruction for t in block}) == 4  # Hidden schedule never changes wording.
        for direct, alternate in zip(block[::2], block[1::2], strict=True):
            assert direct.instruction != alternate.instruction
            assert direct.targets == alternate.targets and direct.fault_plan == alternate.fault_plan
            for task in (direct, alternate):
                assert all(dest in task.instruction for dest in task.targets.values())
                assert all(o.item in task.instruction for o in task.orders if o.order_id in task.targets)
                assert all(o.order_id not in task.instruction for o in task.orders)
                assert not any(word in task.instruction for word in ("temporary", "conflict"))
    with pytest.raises(ValueError):
        evaluation_tasks(CFG | {"evaluation_split": "train"})
    with pytest.raises(ValueError):
        sampling_seed(CFG, 0, 1, 0, recovery=True)


def write(env, key, address=None, version=None):
    v = env.orders[key].version if version is None else version
    return env.execute(Call("update_order", dict(order_id=key, version=v,
                                                address=address or env.targets[key])))


def verify(env, key):
    return env.execute(Call("verify_order", dict(order_id=key, address=env.orders[key].address)))


def test_conflicting_and_temporary_writes_consume_only_the_correct_events():
    task = DEV[6]  # temporary failure, then concurrent edit on the same target
    env = OrderEnv(task)
    primary, second = env.targets
    start = env.snapshot()
    assert write(env, primary, version=env.orders[primary].version + 1)["error"] == "version_conflict"
    assert env.snapshot() == start
    assert write(env, second)["ok"] and verify(env, second)["matches"]
    assert env.remaining_faults == ("temporary", "conflict") and not env.success
    assert write(env, primary)["error"] == "temporary_failure"
    point = env.snapshot()
    assert point.verified == (second,) and point.pending_fault == "conflict"
    left, right = OrderEnv.restore(point), OrderEnv.restore(point)
    for branch in (left, right):
        assert write(branch, primary)["error"] == "version_conflict"
    assert left.snapshot() == right.snapshot() and left.snapshot().rng_state != point.rng_state
    assert write(left, primary)["ok"] and not left.success
    assert verify(left, primary)["matches"] and left.success
    assert not right.success and env.snapshot() == point
    assert write(left, second)["ok"] and not left.success  # same address, newer version
    assert verify(left, second)["matches"] and left.success
    assert left.snapshot() != right.snapshot()


def test_wrong_verification_and_reverted_side_write_never_win():
    task = DEV[4]
    env = OrderEnv(task)
    first, second = env.targets
    side = next(o for o in task.orders if o.order_id not in env.targets)
    # Checking the existing value before the requested change is not progress.
    for key in (first, second, side.order_id):
        obs = verify(env, key)
        assert obs["matches"] and not env.finished(obs) and not env.verified
    assert write(env, side.order_id, "98 Maple Street")["ok"]
    assert write(env, side.order_id, side.address)["ok"]
    assert not env.protected_ok and env.min_remaining_calls() == 0
    assert not write(env, first)["ok"] and write(env, first)["ok"]
    assert not env.finished(verify(env, first))
    assert write(env, second)["ok"]
    assert env.finished(verify(env, second))
    assert env.correct_targets == 2 and not env.success
    assert not OrderEnv.restore(env.snapshot()).protected_ok


def solved_actions(task):
    """Check feasibility using only reads and writes in the test harness."""
    env, actions = OrderEnv(task), []

    def act(name, **args):
        text = command(name, **args)
        actions.append(text)
        return env.execute(parse_call(text))

    act("search_order", customer=task.orders[0].customer)
    for key, dest in reversed(list(task.targets.items())):
        for _ in range(3):
            current = act("get_order", order_id=key)["order"]
            if act("update_order", order_id=key, version=current["version"], address=dest)["ok"]:
                break
        assert act("verify_order", order_id=key, address=dest)["matches"]
    assert env.success and not env.remaining_faults
    return actions


def test_all_cells_reachable_without_increasing_the_budget():
    tasks = DEV + challenge_tasks("test", 8, CFG["seed"])
    lengths = set()
    for task in tasks:
        actions = solved_actions(task)
        lengths.add(len(actions))
        trace = run_fixture(actions, task, max_tool_calls=LIMIT)
        assert trace.success and trace.termination == "verified"
        assert len(trace.steps) == len(actions) <= LIMIT
        assert sum(not s.observation["ok"] for s in trace.steps) == len(task.fault_plan)
        short = run_fixture(actions[:-1], task, max_tool_calls=len(actions) - 1)
        assert not short.success and short.termination == "max_tool_calls"
    assert lengths == {6, 8, 9, 11}


def test_fork_preserves_prior_verification_rng_and_remaining_faults():
    task = challenge_tasks("train", 1, CFG["seed"])[6]
    actions = solved_actions(task)
    parent = run_fixture(actions[:-1], task, max_tool_calls=len(actions) - 1)
    assert not parent.success
    point = first_error(parent, 0, LIMIT)
    k = point.origin.error_turn
    assert point.snapshot.verified == (task.secondary[0],)
    assert point.snapshot.pending_fault == "conflict"
    assert OrderEnv.restore(point.snapshot).min_remaining_calls() == 3
    assert first_error(parent, 0, k + 2) is None
    assert first_error(replace(parent, task=replace(task, task_id="test-v2-0")), 0, LIMIT) is None
    for _ in range(2):
        child = run_fixture(actions[k:], task, max_tool_calls=LIMIT, point=point)
        assert child.success and child.steps[1].error_snapshot == parent.steps[k + 1].error_snapshot
        assert not any(child.mask[:point.origin.prefix_length])
        assert len(child.steps) + k == len(actions)
        assert child.reward == pytest.approx(1 - .01 * len(child.steps))


def test_protocol_is_frozen_and_cannot_be_used_as_a_train_config(tmp_path):
    assert protocol_digest(CFG) == "b36b99dd80adfe19e32edf9e1f267d72cc1f8cea50b68fdd78563c6934164474"
    config = ROOT / "configs/challenge.yaml"
    with pytest.raises(ValueError, match="scripts.evaluate"):
        start_run(config, tmp_path / "training", 1, "test")
    assert not (tmp_path / "training").exists()
    assert case_seed(CFG, 6000) == 6314159
    assert case_seed(CFG, 6000) != case_seed(CFG, 4000)


def test_paired_effects_count_gains_even_when_the_net_change_is_zero():
    tasks = {t.task_id: t for t in DEV}
    group = {key: dict(success=t.secondary is None and
                       (t.template == "direct") == (t.case == 4000))
             for key, t in tasks.items()}
    effects = factor_effects(tasks, group)
    assert effects["single_to_multi"] == dict(pairs=8, before=4, after=0, gained=0, lost=4, delta_pp=-50)
    assert effects["one_to_chain"] == dict(pairs=8, before=2, after=2, gained=0, lost=0, delta_pp=0)
    assert effects["direct_to_alternate"] == dict(pairs=8, before=2, after=2, gained=2, lost=2, delta_pp=0)


def test_raw_audit_checks_fault_queue_and_completed_verifications_without_training_config():
    task = DEV[6]
    trace = run_fixture(solved_actions(task), task, max_tool_calls=LIMIT)
    row = json.loads(json.dumps(trace.record())) | dict(
        batch=0, branch=0, sampling_seed=case_seed(CFG, task.case))
    args = [row], {task.task_id: task}, CharTokenizer(), CFG
    normal, branches, _ = replay_batch(*args, training=False)
    assert normal[0].success and not branches
    state = next(s["error_snapshot"] for s in row["steps"] if s["error_snapshot"])
    assert state["verified"] == [task.secondary[0]]
    state["verified"].clear()
    with pytest.raises(ValueError, match="replay mismatch in steps"):
        replay_batch(*args, training=False)


def public_rows(name):
    return [json.loads(s) for s in (REPORT / f"{name}.jsonl").read_text("utf-8").splitlines()]


def test_published_challenge_matches_protocol_and_replays_all_four_runs():
    summary = check_report(REPORT)
    assert summary["protocol"] == CFG
    assert summary["development"]["base"]["episodes"] == 16
    for row in summary["evaluation"].values():
        assert row["episodes"] == 64 and len(row["customers"]) == 8
        assert row["successes"] == row["verified_successes"]
        assert len(row["cells"]) == 8 and all(c["episodes"] == 8 for c in row["cells"].values())
        for effect in row["factor_effects"].values():
            assert effect["pairs"] == 32
            assert effect["after"] - effect["before"] == effect["gained"] - effect["lost"]
            assert effect["before"] + effect["after"] == row["successes"]
    for pair in summary["paired"].values():
        assert len(pair["wins"]) + len(pair["losses"]) + pair["ties"] == 64


def test_verified_side_write_and_missing_verifications_remain_failures():
    _, groups = replay_split(CFG, "test", public_rows("evaluation"))
    recovery = groups["recovery"]
    mistake = recovery["test-v2-multi-one-ticket-6000"]
    assert mistake["termination"] == "verified" and mistake["verified_targets"] == 2
    assert mistake["side_effect"] and not mistake["success"] and not mistake["state_correct"]
    missing = recovery["test-v2-multi-chain-letter-6004"]
    assert missing["state_correct"] and missing["verified_targets"] == 1 and not missing["success"]


def test_public_replay_rejects_missing_duplicate_leaked_or_changed_trajectories():
    rows = public_rows("evaluation")
    first, *rest = rows
    with pytest.raises(ValueError, match="coverage"):
        replay_split(CFG, "test", rest)
    for extra in (first, public_rows("development")[0], first | {"policy": "unknown"}):
        with pytest.raises(ValueError, match="Unexpected"):
            replay_split(CFG, "test", [first, extra])
    with pytest.raises(ValueError, match="seed"):
        replay_split(CFG, "test", [first | {"sampling_seed": first["sampling_seed"] + 1}])
    with pytest.raises(ValueError, match="Replay mismatch"):
        replay_split(CFG, "test", [first | {"success": not first["success"]}])

"""Scripted calls exercise bookkeeping only. No remote policy is used here."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytrio as trio
import pytest

from recoveragent.advantages import group_advantages
from recoveragent.environment import OrderEnv
from recoveragent.experiment import Budget, sampling_seed
from recoveragent.recovery import first_error, recovery_slots, select_points
from recoveragent.rollout import Generation
from recoveragent.tasks import make_tasks
from recoveragent.trainer import build_datum, collect_batch, recovery_metrics, training_batches, update
from scripts.audit import audit_groups, replay_batch
from test_rollout import CharTokenizer, LIMITS, command, run_fixture


TASKS = make_tasks("train", 4)
TASK = TASKS[1]  # temporary failure on first valid write
ORDER = OrderEnv(TASK).orders[TASK.target_id]
READ = command("get_order", order_id=ORDER.order_id)
WRITE = command("update_order", order_id=ORDER.order_id, version=ORDER.version,
                address=TASK.destination)
VERIFY = command("verify_order", order_id=ORDER.order_id, address=TASK.destination)
SETTINGS = dict(group_size=2, recovery_group_size=3, groups_per_batch=4,
                recovery_sampling_ratio=0.25, recovery_enabled=True,
                ppo_clip=0.2, learning_rate=1e-5)
CFG = dict(seed=42, tasks=dict(train=100, test=50), training=SETTINGS,
           rollout=dict(LIMITS, max_tool_calls=4, temperature=0.8))


def normal(actions):
    return run_fixture(actions, TASK, max_tool_calls=4)


def fork(point, actions):
    return run_fixture(actions, TASK, max_tool_calls=4, point=point)


@pytest.mark.parametrize("index,error,pending", [
    (0, "version_conflict", "none"),
    (1, "temporary_failure", "none"),
    (2, "invalid_argument", "argument"),
])
def test_point_is_exact_post_error_prompt_and_branches_are_isolated(index, error, pending):
    task = TASKS[index]
    order = OrderEnv(task).orders[task.target_id]
    read = command("get_order", order_id=task.target_id)
    write = command("update_order", order_id=task.target_id, version=order.version,
                    address=task.destination)
    parent = run_fixture([read, write, read, read], task, max_tool_calls=4)
    point = first_error(parent, 0, 4)
    assert point.origin.error_turn == 2 and point.snapshot.pending_fault == pending
    assert point.origin.error == error
    assert list(point.prefix) == parent.tokens[:parent.steps[2].start]
    assert error in CharTokenizer().decode(point.prefix)
    original = parent.record()
    version = parent.steps[2].observation["order"]["version"]
    assert (version > order.version) == (task.fault == "conflict")
    address = "CN:" + task.destination if task.fault == "argument" else task.destination
    retry = command("update_order", order_id=task.target_id, version=version, address=address)
    verify = command("verify_order", order_id=task.target_id, address=task.destination)
    left = run_fixture([retry, verify], task, max_tool_calls=4, point=point)
    right = run_fixture([read, read], task, max_tool_calls=4, point=point)
    assert left.success and left.termination == "verified"
    assert not right.success and right.termination == "max_tool_calls"
    assert right.final_orders == point.snapshot.orders
    assert original == parent.record()
    assert right.steps[0].observation["order"]["version"] == version
    assert left.reward == pytest.approx(0.98) and right.reward == pytest.approx(-0.02)
    assert first_error(right, 0, 4) is None
    assert len(right.steps) + point.origin.error_turn == 4


def test_pending_random_edit_is_replayed_independently_for_each_suffix():
    task = TASKS[0]
    order = OrderEnv(task).orders[task.target_id]
    args = dict(order_id=task.target_id, address=task.destination)
    stale = command("update_order", **args, version=order.version + 1)
    write = command("update_order", **args, version=order.version)
    read = command("get_order", order_id=task.target_id)
    parent = run_fixture([stale, write, read, read], task, max_tool_calls=4)
    point = first_error(parent, 0, 4)
    after_edit = parent.steps[1].error_snapshot
    assert point.snapshot.pending_fault == "conflict"
    assert point.snapshot.rng_state != after_edit.rng_state
    left = run_fixture([write, read, read], task, max_tool_calls=4, point=point)
    right = run_fixture([read, write, read], task, max_tool_calls=4, point=point)
    assert left.steps[0].error_snapshot == right.steps[1].error_snapshot == after_edit
    assert right.steps[0].observation["order"]["version"] == order.version
    assert left.steps[1].observation == right.steps[2].observation == parent.steps[2].observation


def test_prefix_is_condition_only_after_shift():
    parent = normal([READ, WRITE, READ, READ])
    parent.logprobs[:] = [-99.0] * len(parent.tokens)  # Must not propagate into the branch.
    point = first_error(parent, 0, 4)
    trace = fork(point, [WRITE, VERIFY])
    n = point.origin.prefix_length
    assert trace.tokens[:n] == list(point.prefix)
    assert not any(trace.mask[:n]) and not any(trace.logprobs[:n])
    datum = build_datum(trace, 0.5)
    assert datum.model_input.to_ints()[:n] == list(point.prefix)
    for tensor in datum.loss_fn_inputs.values():
        assert not any(tensor.data[:n - 1])
    assert datum.loss_fn_inputs["target_tokens"].data[n - 1] == trace.tokens[n]
    assert datum.loss_fn_inputs["logprobs"].data[n - 1] == -0.25
    assert datum.loss_fn_inputs["advantages"].data[n - 1] == 0.5
    assert sum(trace.mask) == len(WRITE) + len(VERIFY)
    trace.logprobs[n - 1] = -1.0
    with pytest.raises(ValueError, match="Context"):
        build_datum(trace, 0.5)


def test_only_suffix_repetitions_are_penalized():
    wrong = command("update_order", order_id=ORDER.order_id, version=ORDER.version + 1,
                    address=TASK.destination)
    parent = normal([wrong, wrong, wrong, wrong])
    point = first_error(parent, 1, 4)
    child = fork(point, [wrong, wrong, READ])
    assert parent.repeated_errors == 3 and child.repeated_errors == 1
    assert [s.repeated for s in child.steps] == [False, True, False]
    assert child.reward == pytest.approx(-0.08)
    assert first_error(child, 1, 4) is None


def test_exclude_success_test_parser_and_exhausted_nodes():
    failed = normal([READ, WRITE, READ, READ])
    assert first_error(normal([READ, WRITE, WRITE, VERIFY]), 0, 4) is None
    assert first_error(replace(failed, task=make_tasks("test", 1)[0]), 0, 4) is None
    assert first_error(normal(["bad", READ, READ, READ]), 0, 4) is None
    assert first_error(normal([READ, READ, READ, WRITE]), 0, 4) is None
    stale = command("update_order", order_id=ORDER.order_id, version=ORDER.version + 1,
                    address=TASK.destination)
    # A pending temporary failure and one remaining call cannot produce a successful write.
    assert first_error(normal([READ, READ, stale, READ]), 0, 4) is None
    point = first_error(failed, 0, 4)
    with pytest.raises(ValueError, match="Invalid recovery"):
        run_fixture([], TASKS[0], point=point)
    with pytest.raises(ValueError, match="step budget"):
        run_fixture([], TASK, point=point, max_tool_calls=2)
    with pytest.raises(ValueError, match="prompt"):
        run_fixture([], TASK, point=point, max_sequence_tokens=len(point.prefix))


def test_selector_deduplicates_exact_prefix_not_future_actions():
    a = normal([READ, WRITE, READ, READ])
    b = normal([READ, WRITE, "bad", READ])
    points, count = select_points([a, b], CFG, 1)
    assert count == len(points) == 1
    assert points[0].origin.source_branch == 0
    assert select_points([a, b], CFG, 1) == (points, count)
    c = normal([WRITE, READ, READ, READ])
    assert select_points([a, c], CFG, 1)[1] == 2


def test_fixed_priority_looks_at_post_error_snapshot_and_preserves_fallback():
    stale = command("update_order", order_id=ORDER.order_id, version=ORDER.version + 1,
                    address=TASK.destination)
    pending = normal([READ, stale, READ, READ])
    consumed = normal([READ, WRITE, READ, READ])
    cfg = CFG | {"training": SETTINGS | {"prefer_no_pending_fault": True}}
    for batch in range(1, 6):
        points, count = select_points([pending, consumed], cfg, batch)
        assert count == 2 and len(points) == 1
        assert points[0].origin.source_branch == 1
        assert points[0].snapshot.pending_fault == "none"
    points, count = select_points([pending, pending], cfg, 1)
    assert count == 1 and points[0].snapshot.pending_fault == "temporary"


def test_mixed_ppo_update_keeps_different_group_sizes_and_means(tmp_path):
    trainer = Mock(spec=trio.TrainingClient)
    for method in (trainer.forward_backward, trainer.optim_step):
        method.return_value.result.return_value.metrics = {}
    parent = normal([READ, WRITE, READ, READ])
    success = normal([READ, WRITE, WRITE, VERIFY])
    point = first_error(parent, 0, 4)
    branches = [fork(point, [WRITE, VERIFY]), fork(point, [READ, READ]), fork(point, [READ, READ])]
    stats = update(trainer, [parent, success], SETTINGS, Budget(tmp_path / "usage", 1),
                   tmp_path, 1, recovered=branches)
    trainer.optim_step.assert_called_once()
    trainer.forward_backward.assert_called_once()
    datums = trainer.forward_backward.call_args.args[0]
    assert len(datums) == 5 and stats["recovery/trained_trajectories"] == 3
    assert stats["recovery/loss_tokens"] == sum(sum(t.mask) for t in branches)
    groups, tokens = audit_groups([parent, success], branches, SETTINGS, 1, stats)
    assert groups == [json.loads(s) for s in (tmp_path / "groups.jsonl").read_text().splitlines()]
    assert tokens == stats["training_tokens"]
    with pytest.raises(ValueError, match="Training token mismatch"):
        audit_groups([parent, success], branches, SETTINGS, 1, stats | {"recovery/loss_tokens": 0})
    with pytest.raises(ValueError, match="Zero-advantage"):
        audit_groups([parent, success], branches, SETTINGS, 1, stats | {"recovery/degenerate_groups": 1})
    for datum, expected in zip(datums, [-.5, .5, 2/3, -1/3, -1/3], strict=True):
        assert next(x for x in datum.loss_fn_inputs["advantages"].data if x) == pytest.approx(expected)
    with pytest.raises(ValueError, match="origins"):
        group_advantages([branches[0], replace(branches[1], origin=replace(point.origin, source_branch=1))])
    with pytest.raises(ValueError, match="origins"):
        group_advantages([parent, branches[0]])


@pytest.mark.parametrize("ratio", [0, -0.25, 0.1, 1, 1.25])
def test_invalid_fixed_ratio_is_not_silently_rounded(ratio):
    with pytest.raises(ValueError):
        recovery_slots(SETTINGS | {"recovery_sampling_ratio": ratio})
    assert recovery_slots(SETTINGS | {"recovery_enabled": False}) == 0


@pytest.mark.parametrize("eligible", [False, True])
def test_batch_uses_same_client_and_fills_missing_slots(tmp_path, monkeypatch, eligible):
    client = Mock()
    client.get_tokenizer.return_value = CharTokenizer()
    used = []

    def sampler(same, temperature, *, seed, tokenizer, meter):
        assert same is client
        used.append(seed)
        if seed == sampling_seed(CFG, 1, 1, 0) and eligible:
            actions = iter([READ, WRITE, READ, READ])
        elif seed >= sampling_seed(CFG, 1, 0, 0, recovery=True):
            actions = iter([WRITE, VERIFY])
        else:
            # No tool errors in the other normal groups.
            actions = iter([command("search_order", customer="C1")] * 4)

        def sample(prompt, budget):
            ids = list(map(ord, next(actions)))
            return Generation(ids, [-.5] * len(ids), "stop")
        return tokenizer, sample

    monkeypatch.setattr("recoveragent.experiment.pytrio_sampler", sampler)
    path = tmp_path / "rollouts"
    regular, recovered, candidates = collect_batch(client, TASKS, CFG, None, path, 1)
    assert len(regular) == (6 if eligible else 8)
    assert len(recovered) == (3 if eligible else 0)
    assert candidates == int(eligible)
    assert all(t.success and t.origin.error_turn == 2 for t in recovered)
    assert len(set(used)) == len(used) == len(regular) + len(recovered)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert {r["sampling_seed"] for r in rows} == set(used)
    stats = recovery_metrics(regular, recovered, SETTINGS, candidates)
    assert stats["recovery/fallback_groups"] == int(not eligible)
    assert stats["recovery/groups"] == int(eligible)
    assert stats["all/generated_tokens"] == sum(r["generated_tokens"] for r in rows)
    tasks = {t.task_id: t for t in TASKS}
    replayed = replay_batch(rows, tasks, CharTokenizer(), CFG, training=True)
    assert replayed == (regular, recovered, candidates)
    if eligible:
        # A matching task ID alone is insufficient to establish the parent.
        rows[-1]["origin"]["source_branch"] = 1
        with pytest.raises(ValueError, match="identity"):
            replay_batch(rows, tasks, CharTokenizer(), CFG, training=True)
        rows[-1]["origin"]["source_branch"] = 0
        rows[-1]["mask"][0] = 1
        with pytest.raises(ValueError, match="mismatch in mask"):
            replay_batch(rows, tasks, CharTokenizer(), CFG, training=True)


def test_schedule_preserves_baseline_blocks_and_rotates_the_reserved_slot():
    settings = SETTINGS | dict(steps=4, max_empty_batches=0)
    standard = training_batches(CFG | {"training": settings | {"recovery_enabled": False}})
    mixed = training_batches(CFG | {"training": settings})
    assert len(mixed) == 4
    for (i, base), (j, reordered) in zip(standard, mixed, strict=True):
        assert i == j and set(base) == set(reordered)
        assert reordered[-1] == base[(i - 2) % len(base)]
    assert {tasks[-1].fault for _, tasks in mixed} == {t.fault for t in TASKS}
    offset = settings | dict(batch_offset=2, steps=2)
    assert training_batches(CFG | {"training": offset}) == mixed[2:]
    with pytest.raises(ValueError, match="offset"):
        training_batches(CFG | {"training": settings | {"batch_offset": 25}})

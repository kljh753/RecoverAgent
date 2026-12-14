"""Replay published tool calls with standard Python. No network, model or tokenizer."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from itertools import combinations
from math import comb
from pathlib import Path
from statistics import fmean

from recoveragent.environment import OrderEnv
from recoveragent.reward import progress, reward
from recoveragent.rollout import execute_action
from recoveragent.tasks import make_tasks


def replay_episode(row, task, limits, *, show=False, fork_at=None, snapshot=None, env=None):
    if env is None:
        env = OrderEnv(task) if snapshot is None else OrderEnv.restore(snapshot)
    elif env.task != task or snapshot is not None:
        raise ValueError("Expected a matching environment without another snapshot")
    fork = None
    failures, errors = set(), []
    repeats = 0
    initial_faults, exempt = env.fault_count, 0
    actions = row["actions"]
    if not 0 < len(actions) <= limits["max_tool_calls"]:
        raise ValueError("Invalid attempt count")
    if show:
        print(f"\n{row['policy']} | {task.task_id} | {task.instruction}")
    for index, text in enumerate(actions, 1):
        action = text.rsplit("</think>", 1)[-1] if limits["enable_thinking"] else text
        before = env.fault_count
        _, obs, repeated = execute_action(env, action, failures)
        exempt += int(repeated and env.fault_count < before)
        repeats += repeated
        errors.append(obs.get("error"))
        if index == fork_at and not obs["ok"]:
            fork = env.snapshot()
        if show:
            print(f"  {index}. {action}\n     {json.dumps(obs)}")
        if env.finished(obs) and index != len(actions):
            raise ValueError("Extra actions after matching verification")
    end = ("verified" if env.finished(obs) else
           "max_tool_calls" if len(actions) == limits["max_tool_calls"] else "context_limit")
    state = progress(env, initial_faults, exempt)
    expected = dict(success=env.success, errors=errors, repeated_errors=repeats, termination=end,
                    reward=reward(env.success, repeats, len(actions), state))
    if state is not None:
        expected["progress"] = asdict(state)
    if not expected.items() <= row.items():
        raise ValueError(f"Replay mismatch: {row['policy']} {task.task_id}")
    if show:
        print(f"  success={env.success} reward={row['reward']:.2f} repeated_errors={repeats}")
    return fork


def check_branches(examples, cfg, training, show_task=None):
    tasks = {t.task_id: t for t in make_tasks("train", cfg["train_tasks"], cfg["seed"])}
    limits = cfg["rollout"]
    active_tokens = successes = 0
    for example in examples:
        parent, origin, branches = example["parent"], example["origin"], example["branches"]
        task = tasks[parent["task_id"]]
        show = task.task_id == show_task
        turn = origin["error_turn"]
        snapshot = replay_episode(parent, task, limits, show=show, fork_at=turn)
        if (parent["success"] or snapshot is None or parent["errors"][turn - 1] != origin["error"]
                or len(branches) != cfg["training"]["recovery_group_size"]):
            raise ValueError("Invalid failure prefix or branch count")
        if show:
            print(f"  Fork after attempt {turn}: {origin['error']} | batch {example['batch']}")
        remaining = limits | {"max_tool_calls": limits["max_tool_calls"] - turn}
        mean = fmean(b["reward"] for b in branches)
        for row, advantage in zip(branches, example["advantages"], strict=True):
            if row["task_id"] != task.task_id or abs(row["reward"] - mean - advantage) > 1e-12:
                raise ValueError("Branch identity or advantage mismatch")
            replay_episode(row, task, remaining, snapshot=snapshot, show=show)
            successes += row["success"]
            if advantage:
                active_tokens += row["generated_tokens"]
            if show:
                print(f"  advantage={advantage:+.4f}")
    if (len(examples) != training["recovery_groups"] or successes != training["recovery_successes"]
            or active_tokens != training["recovery_loss_tokens"]):
        raise ValueError("Recovery totals mismatch")
    print(f"Training: {len(examples)} recovery groups, {successes} successful suffixes, "
          f"{active_tokens} logged recovery loss tokens")


def counts(rows):
    errors = [r for r in rows if any(r["errors"])]
    return dict(episodes=len(rows), successes=sum(r["success"] for r in rows),
                verified_successes=sum(r["success"] and r["termination"] == "verified" for r in rows),
                error_episodes=len(errors), recovered=sum(r["success"] for r in errors),
                repeated_errors=sum(r["repeated_errors"] for r in rows),
                tool_calls=sum(len(r["actions"]) for r in rows))


def paired(left, right):
    """Exact two-sided McNemar test, conditioning on discordant task outcomes."""
    if left.keys() != right.keys() or any(left[k]["sampling_seed"] != right[k]["sampling_seed"]
                                          for k in left):
        raise ValueError("Unpaired test tasks or sampling seeds")
    wins = [k for k in left if left[k]["success"] and not right[k]["success"]]
    losses = [k for k in left if not left[k]["success"] and right[k]["success"]]
    n = len(wins) + len(losses)
    tail = sum(comb(n, i) for i in range(min(len(wins), len(losses)) + 1))
    return dict(wins=wins, losses=losses, ties=len(left) - n,
                exact_p=min(1.0, 2 * tail / 2**n))


def comparisons(groups):
    return {f"{left}_vs_{right}": paired(groups[left], groups[right])
            for right, left in combinations(groups, 2)}


def by_fault(group, tasks):
    return {fault: counts([group[k] for k, t in tasks.items() if t.fault == fault])
            for fault in sorted({t.fault for t in tasks.values()})}


def check_report(directory: Path, task_id=None):
    summary = json.loads((directory / "summary.json").read_text("utf-8"))
    cfg = summary["protocol"]
    tasks = {t.task_id: t for t in make_tasks("test", cfg["test_tasks"], cfg["seed"])}
    examples = json.loads((directory / "branches.json").read_text("utf-8"))
    if task_id is not None and task_id not in tasks and not any(
            e["parent"]["task_id"] == task_id for e in examples):
        raise ValueError(f"Unknown recorded task: {task_id}")
    check_branches(examples, cfg, summary["training"]["recovery"], task_id)
    groups = defaultdict(dict)
    for line in (directory / "evaluation.jsonl").read_text("utf-8").splitlines():
        row = json.loads(line)
        group = groups[row["policy"]]
        key = row["task_id"]
        if key not in tasks or key in group:
            raise ValueError("Unexpected or duplicate evaluation task")
        replay_episode(row, tasks[key], cfg["rollout"], show=key == task_id)
        group[key] = row
    if not groups or groups.keys() != summary["evaluation"].keys():
        raise ValueError("Policy coverage mismatch")
    for policy, group in groups.items():
        totals = counts(group.values())
        result = summary["evaluation"][policy]
        n, err, calls = totals["episodes"], totals["error_episodes"], totals["tool_calls"]
        totals.update(success_rate=totals["successes"] / n,
                      error_recovery_rate=totals["recovered"] / err if err else None,
                      repeated_error_rate=totals["repeated_errors"] / calls, avg_tool_calls=calls / n,
                      mean_reward=sum(r["reward"] for r in group.values()) / n,
                      generated_tokens=sum(r["generated_tokens"] for r in group.values()),
                      prefill_tokens=sum(r["prefill_tokens"] for r in group.values()))
        if (group.keys() != tasks.keys() or not totals.items() <= result.items()
                or by_fault(group, tasks) != result["by_fault"]):
            raise ValueError(f"Incomplete or inconsistent results for {policy}")
        print(f"{policy:10}  success {totals['successes']}/{totals['episodes']}  "
              f"recovered {totals['recovered']}/{totals['error_episodes']}  "
              f"repeats {totals['repeated_errors']}/{totals['tool_calls']} calls")
    if comparisons(groups) != summary["paired"]:
        raise ValueError("Paired results mismatch")
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/mvp"))
    parser.add_argument("--task", help="Show one test case or a training parent and its recovery branches")
    args = parser.parse_args()
    check_report(args.report, args.task)

"""Offline replay of the hard training groups and paired development tasks. Standard library only."""

import argparse
import json
from collections import Counter
from itertools import batched, groupby
from math import isfinite
from pathlib import Path
from statistics import fmean

from recoveragent.environment import OrderEnv
from recoveragent.hard_tasks import KINDS, protocol_digest
from recoveragent.protocol import parse_call
from recoveragent.recovery import SEMANTIC_ERRORS, Origin, first_semantic_error, recovery_slots
from recoveragent.schedule import sampling_seed, training_batches
from recoveragent.tasks import evaluation_tasks
from scripts.replay import counts, paired, replay_episode


def usage(rows, train_tokens=0):
    prefill = sum(r["prefill_tokens"] for r in rows)
    generated = sum(r["generated_tokens"] for r in rows)
    for r in rows:
        if any(type(r[key]) is not int or r[key] <= 0 for key in ("prefill_tokens", "generated_tokens")):
            raise ValueError("Invalid token count")
    return dict(prefill_tokens=prefill, generated_tokens=generated,
                estimated_cny=(149 * prefill + 454 * (generated + train_tokens)) / 1e8)


def episode_stats(rows):
    report = counts(rows)
    n, errors, calls = report["episodes"], report["error_episodes"], report["tool_calls"]
    states = [r["progress"] for r in rows]
    exempt = sum(s["exempt_repeats"] for s in states)
    return report | dict(
        success_rate=report["successes"] / n if n else None,
        error_recovery_rate=report["recovered"] / errors if errors else None,
        repeated_error_rate=report["repeated_errors"] / calls if calls else None,
        avg_tool_calls=calls / n if n else None,
        mean_reward=fmean(r["reward"] for r in rows) if n else None,
        requested_targets=sum(s["requested"] for s in states),
        correct_targets=sum(s["correct"] for s in states),
        verified_targets=sum(s["verified"] for s in states),
        protected_violations=sum(not s["protected_ok"] for s in states),
        faults_triggered=sum(s["faults_triggered"] for s in states),
        exempt_repeats=exempt, penalized_repeats=report["repeated_errors"] - exempt)


def development_results(cfg, rows, show):
    tasks = evaluation_tasks(cfg | {"evaluation_split": "dev"})
    policies = {"base": {}, "trained": {}}
    totals = {}
    for row in rows:
        policy, key = row["policy"], row["task_id"]
        if policy not in policies or key in policies[policy] or "origin" in row:
            raise ValueError("Unknown policy, duplicate development task or unexpected branch")
        policies[policy][key] = row
    for policy, group in policies.items():
        if group.keys() != {t.task_id for t in tasks}:
            raise ValueError("Incomplete development coverage")
        for i, task in enumerate(tasks):
            row = group[task.task_id]
            if row["sampling_seed"] != sampling_seed(cfg, 0, i, 0):
                raise ValueError("Unexpected development seed")
            replay_episode(row, task, cfg["rollout"], show=task.task_id == show)
        episodes = group.values()
        results = episode_stats(episodes) | usage(episodes)
        results["by_kind"] = {k: counts([group[t.task_id] for t in tasks if t.kind == k]) for k in KINDS}
        totals[policy] = results
    return totals, paired(policies["trained"], policies["base"])


def semantic_event(row, task, cfg):
    """Find the first pre-action split using the same parsed calls as public replay."""
    limits = cfg["rollout"]

    def calls():
        for text in row["actions"]:
            try:
                yield parse_call(text.rsplit("</think>", 1)[-1] if limits["enable_thinking"] else text)
            except ValueError:
                yield None

    return first_semantic_error(task, calls(), limits["max_tool_calls"],
                                min_spare_calls=cfg["training"]["min_spare_calls"])


def restore_parent(parent, task, origin, cfg):
    turn = origin["error_turn"]
    limits = cfg["rollout"]
    settings = cfg["training"]
    if (not 0 < turn <= len(parent["actions"]) or origin["prefix_length"] <= 0
            or (parent["success"] and settings["recovery_selection"] == "failed_only")):
        raise ValueError("Invalid recovery parent or error")
    if origin["error"] in SEMANTIC_ERRORS:
        if (cfg["suite"] != "phase7" or settings["recovery_selection"] != "semantic_first"
                or parent["success"]):
            raise ValueError("Ineligible semantic parent")

        event = semantic_event(parent, task, cfg)
        if not event or event[:2] != (turn, origin["error"]):
            raise ValueError("Semantic decision mismatch")
        state = event[2]
    else:
        if (turn == len(parent["actions"]) or parent["errors"][turn - 1] != origin["error"]
                or origin["error"] in (None, "invalid_format")):
            raise ValueError("Invalid recovery parent or error")
        state = replay_episode(parent, task, limits, fork_at=turn)
    remaining = limits["max_tool_calls"] - Origin(**origin).consumed_calls
    minimum = OrderEnv.restore(state).min_remaining_calls()
    if not 0 < minimum <= remaining - cfg["training"].get("min_spare_calls", 0):
        raise ValueError("Ineligible recovery point")
    return state, limits | {"max_tool_calls": remaining}, remaining - minimum


def replay_group(group, task, policy, cfg, batch, slot, limits, snapshot, show):
    """All branches start from one state and use advantages from their own group only."""
    mean = fmean(r["reward"] for r in group)
    for branch, row in enumerate(group):
        seed = sampling_seed(cfg, batch, slot, branch, recovery=bool(snapshot))
        if (row["task_id"] != task.task_id or row["policy"] != policy or row["branch"] != branch
                or row["sampling_seed"] != seed or row.get("origin") != group[0].get("origin")
                or ("origin" in row) != bool(snapshot)):
            raise ValueError("Training identity, origin or seed mismatch")
        replay_episode(row, task, limits, snapshot=snapshot, show=show)
        diff = row["reward"] - mean
        if row["advantage"] != (diff if abs(diff) > 1e-12 else 0.0):
            raise ValueError("Group advantage mismatch")
        if show:
            print(f"  branch={branch} advantage={row['advantage']:+.4f}")
    return sum(r["generated_tokens"] for r in group if r["advantage"])


def training_results(cfg, rows, evidence, show):
    settings = cfg["training"]
    width, slots = settings["groups_per_batch"], recovery_slots(settings)
    plan = dict(training_batches(cfg))
    batches = [(i, list(g)) for i, g in groupby(rows, key=lambda r: r["batch"])]
    if not batches or [i for i, _ in batches] != list(plan)[:len(batches)]:
        raise ValueError("Training schedule mismatch")
    signals = Counter()
    forks = []
    updates = with_recovery = 0
    for (index, batch), log in zip(batches, evidence["batches"], strict=True):
        ordinary = [r for r in batch if r["policy"] == "normal"]
        suffixes = [r for r in batch if r["policy"] == "recovery"]
        size, branches = settings["group_size"], settings["recovery_group_size"]
        reserved, remainder = divmod(len(suffixes), branches)
        if (reserved > slots or remainder or len(ordinary) != (width - reserved) * size
                or ordinary + suffixes != batch or log["batch"] != index
                or min(slots, log["recovery/eligible_prefixes"] if slots else 0) != reserved):
            raise ValueError("Inconsistent batch composition")
        parents = {}
        tokens = recovery_tokens = 0
        for i, group in enumerate(batched(ordinary, size)):
            task = plan[index][i]
            slot = int(task.task_id.split("-")[-1])
            loss = replay_group(group, task, "normal", cfg, index, slot, cfg["rollout"], None,
                                task.task_id == show)
            if i < width - slots:
                parents[task.task_id] = task, group
            tokens += loss
            signals["active_normal_groups"] += int(loss > 0)
        for i, group in enumerate(batched(suffixes, branches)):
            task, candidates = parents[group[0]["task_id"]]
            origin = group[0]["origin"]
            if not 0 <= origin["source_branch"] < size:
                raise ValueError("Invalid source branch")
            parent = candidates[origin["source_branch"]]
            state, limits, spare = restore_parent(parent, task, origin, cfg)
            loss = replay_group(group, task, "recovery", cfg, index, i, limits, state,
                                task.task_id == show)
            successes = sum(r["success"] for r in group)
            forks.append(dict(batch=index, task=task.task_id, origin=origin,
                              parent_success=parent["success"], spare_calls_over_lower_bound=spare,
                              successes=successes, loss_tokens=loss))
            recovery_tokens += loss
            signals["active_recovery_groups"] += int(loss > 0)
            signals["mixed_recovery_groups"] += int(0 < successes < branches)
        tokens += recovery_tokens
        signals["loss_tokens"] += tokens
        signals["recovery_loss_tokens"] += recovery_tokens
        updates += int(tokens > 0)
        with_recovery += int(recovery_tokens > 0)
        if (updates != log["updates"] or (log["training_tokens"] > 0) != (tokens > 0)
                or log["training_tokens"] < tokens or updates > settings["steps"]):
            raise ValueError("Invalid optimizer step or token totals")
    if (updates != settings["steps"] or evidence["probe_tokens"] <= 0
            or not 0 < evidence["initial_final_max_delta"] < float("inf")
            or not 0 <= evidence["reload_max_delta"] < float("inf")
            or not all(isfinite(x) for m in evidence["batches"] for x in m.values())):
        raise ValueError("Incomplete training evidence")
    normal = [r for r in rows if r["policy"] == "normal"]
    recovery = [r for r in rows if r["policy"] == "recovery"]
    tokens = sum(m["training_tokens"] for m in evidence["batches"])
    return dict(
        updates=updates, updates_with_recovery=with_recovery, distinct_tasks=len({r["task_id"] for r in normal}),
        normal=episode_stats(normal), recovery=episode_stats(recovery), recovery_groups=len(forks),
        recovery_fallback_groups=len(batches) * slots - len(forks),
        recovery_from_success_groups=sum(f["parent_success"] for f in forks), forks=forks,
        training_tokens=tokens, **signals, **usage(rows, tokens + evidence["probe_tokens"]))


def summarize(cfg, development, training, evidence, show=None):
    if cfg.get("suite") != "phase5" or set(cfg["tasks"]) != {"train", "dev"}:
        raise ValueError("Expected only Phase 5 train and dev")
    if show and not any(row["task_id"] == show for row in development + training):
        raise ValueError("Unknown recorded task")
    results, comparison = development_results(cfg, development, show)
    trained = training_results(cfg, training, evidence, show)
    total = trained["estimated_cny"] + sum(item["estimated_cny"] for item in results.values())
    return dict(protocol=cfg, protocol_digest=protocol_digest(cfg), development=results,
                trained_vs_base=comparison, training=trained, optimizer_evidence=evidence,
                estimated_cny=round(total, 8))


def check_report(directory, show=None):
    def read(name):
        return [json.loads(s) for s in (directory / f"{name}.jsonl").read_text("utf-8").splitlines()]

    data = json.loads((directory / "summary.json").read_text("utf-8"))
    replayed = summarize(data["protocol"], read("development"), read("training"),
                         data["optimizer_evidence"], show)
    if replayed != data:
        raise ValueError("Phase 5 summary mismatch")
    for name, stats in data["development"].items():
        print(f"Dev {name}: {stats['successes']}/{stats['episodes']} successes, "
              f"{stats['verified_targets']}/{stats['requested_targets']} verified targets, "
              f"{stats['protected_violations']} side writes (episodes)")
    t = data["training"]
    print(f"Training: {t['updates']} updates, {t['active_recovery_groups']}/{t['recovery_groups']} "
          f"active recovery groups, {t['recovery_loss_tokens']} recovery loss tokens")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/phase5"))
    parser.add_argument("--task", help="Show a development task or training group with its branches")
    args = parser.parse_args()
    check_report(args.report, args.task)

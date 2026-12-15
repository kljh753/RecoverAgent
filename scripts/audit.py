"""Offline replay of normal and recovery trajectories, PPO groups and costs."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import batched
from math import isclose
from pathlib import Path

import numpy as np

from recoveragent.advantages import group_advantages
from recoveragent.experiment import sampling_seed, summarize
from recoveragent.recovery import SEMANTIC_ERRORS, recovery_slots, select_points
from recoveragent.rollout import Generation, rollout
from recoveragent.schedule import arm_config
from recoveragent.tasks import evaluation_tasks, training_tasks
from recoveragent.trainer import build_datum, recovery_metrics, training_batches


def replay(row, task, tokenizer, options, point=None):
    steps = iter(row["steps"])

    def sample(prompt, budget):
        step = next(steps)
        start, end = step["start"], step["end"]
        if prompt != row["tokens"][:start] or end - start > budget:
            raise ValueError(f"Prompt mismatch in {task.task_id}")
        return Generation(row["tokens"][start:end], row["logprobs"][start:end], step["stop_reason"])

    trace = rollout(task, tokenizer, sample, point=point, **options)
    expected = json.loads(json.dumps(trace.record(), allow_nan=False))
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"{task.task_id}: replay mismatch in {key}")
    return trace


def replay_batch(rows, tasks, tokenizer, cfg, training):
    """Reconstruct the selected points from normal actions, never from suffix logprobs."""
    options = cfg["rollout"].copy()
    options.pop("temperature")
    size = cfg["training"]["group_size"] if training else 1
    batch = rows[0]["batch"]
    normal, recovered = [], []
    suffixes = [row for row in rows if "origin" in row]
    for row in rows[:len(rows) - len(suffixes)]:
        task = tasks[row["task"]["task_id"]]
        branch = len(normal) % size
        index = int(task.task_id.split("-")[-1])
        if ("origin" in row or row["branch"] != branch
                or row["sampling_seed"] != sampling_seed(cfg, batch, index, branch)):
            raise ValueError("Normal branch identity mismatch")
        normal.append(replay(row, task, tokenizer, options))
    if not training:
        if suffixes:
            raise ValueError("Recovery is not permitted during evaluation")
        return normal, recovered, 0

    settings = cfg["training"]
    slots = recovery_slots(settings)
    initial_count = (settings["groups_per_batch"] - slots) * size
    points, candidates = select_points(normal[:initial_count], cfg, batch)
    width = settings["recovery_group_size"]
    if (len(normal) != (settings["groups_per_batch"] - len(points)) * size
            or len(suffixes) != len(points) * width):
        raise ValueError("Incorrect number of normal or recovery samples")
    for i, row in enumerate(suffixes):
        slot, branch = divmod(i, width)
        point = points[slot]
        if (row["branch"] != branch or row["origin"] != asdict(point.origin)
                or row["sampling_seed"] != sampling_seed(cfg, batch, slot, branch, recovery=True)):
            raise ValueError("Recovery branch identity mismatch")
        recovered.append(replay(row, point.snapshot.task, tokenizer, options, point))
    return normal, recovered, candidates


def audit_groups(normal, recovered, settings, index, logged):
    records = []
    active = []
    for traces, width in [(normal, settings["group_size"]),
                          (recovered, settings["recovery_group_size"])]:
        for group in batched(traces, width):
            adv = group_advantages(group)
            entry = dict(batch=index, task=group[0].task.task_id,
                         rewards=[t.reward for t in group], advantages=adv)
            if group[0].origin:
                entry["origin"] = asdict(group[0].origin)
            records.append(entry)
            for t, a in zip(group, adv, strict=True):
                if not a:
                    continue
                active.append(t)
                if t.origin:
                    tensors = build_datum(t, a).loss_fn_inputs
                    first = t.origin.prefix_length - 1  # shifted target index
                    if (any(any(x.data[:first]) for x in tensors.values())
                            or not tensors["advantages"].data[first]):
                        raise ValueError("Recovery prefix leaked or first new token was masked")
    tokens = sum(len(t.tokens) - 1 for t in active)
    flat = [row for row in records if not any(row["advantages"])]
    if (len(flat) != logged["degenerate_groups"]
            or sum("origin" in row for row in flat) != logged.get("recovery/degenerate_groups", 0)):
        raise ValueError("Zero-advantage group count mismatch")
    if (tokens != logged["training_tokens"] or len(active) != logged["trained_trajectories"]
            or logged.get("ppo/token_count", tokens) != tokens
            or sum(t.origin is not None for t in active) != logged.get("recovery/trained_trajectories", 0)
            or sum(sum(t.mask) for t in active) != logged["loss_tokens"]
            or sum(sum(t.mask) for t in active if t.origin) != logged.get("recovery/loss_tokens", 0)):
        raise ValueError("Training token mismatch")
    return records, tokens


def compare_selection(traces, cfg, batch):
    """Replay both selectors on the same pre-fallback candidates, without sampling branches."""
    settings = cfg["training"]
    slots = recovery_slots(settings)
    if not slots:
        raise ValueError("Selection comparison requires reserved recovery groups")
    initial = traces[:(settings["groups_per_batch"] - slots) * settings["group_size"]]
    results = {}
    for mode in ("failed_only", "failed_first"):
        variant = cfg | {"training": settings | {"recovery_selection": mode}}
        results[mode] = select_points(initial, variant, batch)
    (original, old_count), (wider, new_count) = results["failed_only"], results["failed_first"]
    if original != wider[:len(original)] or new_count < old_count:
        raise ValueError("Successful parents displaced a higher-priority failed prefix")
    guard = settings | {"recovery_selection": "failed_only", "min_spare_calls": 1}
    guarded, guarded_count = select_points(initial, cfg | {"training": guard}, batch)
    return Counter(batches=1, slots=slots, failed_only_groups=len(original),
                   failed_first_groups=len(wider), extra_groups=len(wider) - len(original),
                   failed_candidates=old_count, failed_candidates_one_spare=guarded_count,
                   failed_groups_one_spare=len(guarded),
                   extra_candidates_when_short=new_count - old_count if len(original) < slots else 0)


def compare_margins(traces, cfg, batch):
    """Hold the ordinary draws fixed. Never include a fourth task sampled as a fallback."""
    original = arm_config(cfg, "recovery")
    settings = original["training"]
    size = (settings["groups_per_batch"] - recovery_slots(settings)) * settings["group_size"]
    first = traces[:size]
    regular, before = select_points(first, original, batch)
    guarded, after = select_points(first, arm_config(cfg, "margin"), batch)
    return Counter(batches=1, candidates_before=before, candidates_after=after,
                   fewer_candidates=int(after < before), changed_choice=int(regular != guarded),
                   lost_slot=int(bool(regular) and not guarded))


def compare_semantic(traces, cfg, batch):
    """Compare actual pre-update prompts, not just the labels or source branches."""
    settings = cfg["training"] | {"recovery_enabled": True, "min_spare_calls": 0}
    width = (settings["groups_per_batch"] - recovery_slots(settings)) * settings["group_size"]

    def select(mode):
        trial = cfg | {"training": settings | {"recovery_selection": mode}}
        return select_points(traces[:width], trial, batch)

    old, old_n = select("failed_first")
    new, new_n = select("semantic_first")
    changed = [p.prefix for p in old] != [p.prefix for p in new]
    return Counter(batches=1, tool_candidates=old_n, semantic_policy_candidates=new_n,
                   semantic_picks=sum(p.origin.error in SEMANTIC_ERRORS for p in new),
                   changed_prompts=int(changed), gained_slots=len(new) - len(old))


def audit(root: Path, tokenizer, *, allow_short=False, compare_selectors=False):
    def read(name):
        return [json.loads(s) for s in (root / f"{name}.jsonl").read_text("utf-8").splitlines()]

    run, = read("run")
    cfg = run["config"]
    if cfg.get("suite") in ("phase5", "phase6", "phase7"):
        from recoveragent.hard_tasks import protocol_digest

        if (run.get("protocol_digest") != protocol_digest(cfg)
                or (cfg["suite"] in ("phase6", "phase7") and run["protocol_digest"] != cfg["protocol_digest"])):
            raise ValueError("Task or prompt protocol mismatch")
    metrics = read("metrics")
    training = "updates" in metrics[0]
    selection, margins, semantic = Counter(), Counter(), Counter()
    if compare_selectors and not training:
        raise ValueError("Selector comparison is for training logs only")
    dataset = training_tasks(cfg) if training else evaluation_tasks(cfg)
    tasks = {t.task_id: t for t in dataset}
    rows = defaultdict(list)
    for row in read("rollouts"):
        rows[row["batch"]].append(row)
    if list(rows) != [m.get("batch", 0) for m in metrics]:
        raise ValueError("Batch coverage mismatch")

    if training:
        continuations = run.get("continuations", [])
        plan = dict(training_batches(cfg, sum(c["extra_batches"] for c in continuations)))
        if list(rows) != list(plan)[:len(rows)]:
            raise ValueError("Training batch order mismatch")
    groups, all_traces = [], []
    train_tokens = 0
    updates = 0
    for (index, batch_rows), logged in zip(rows.items(), metrics, strict=True):
        traces, recovered, candidates = replay_batch(batch_rows, tasks, tokenizer, cfg, training)
        all_traces.extend(traces + recovered)
        if not training and [t.task.task_id for t in traces] != list(tasks):
            raise ValueError("Evaluation set coverage mismatch")
        if not summarize(traces).items() <= logged.items():
            raise ValueError("Metric mismatch")
        if training:
            size = cfg["training"]["group_size"]
            expected = [task for task in plan[index] for _ in range(size)]
            if [t.task for t in traces] != expected[:len(traces)]:
                raise ValueError("Training task order mismatch")
            extra = recovery_metrics(traces, recovered, cfg["training"], candidates)
            if not extra.items() <= logged.items():
                raise ValueError("Recovery metric mismatch")
            if compare_selectors:
                if cfg.get("suite") == "phase6":
                    margins.update(compare_margins(traces, cfg, index))
                if cfg.get("suite") in ("phase6", "phase7"):
                    semantic.update(compare_semantic(traces, cfg, index))
                if cfg.get("suite") not in ("phase6", "phase7") or (
                        cfg.get("suite") == "phase6" and recovery_slots(cfg["training"])):
                    selection.update(compare_selection(traces, cfg, index))
            records, tokens = audit_groups(traces, recovered, cfg["training"], index, logged)
            if updates >= cfg["training"]["steps"]:
                raise ValueError("Batch after final update")
            updates += int(tokens > 0)
            if logged["updates"] != updates:
                raise ValueError("Optimizer step count mismatch")
            groups.extend(records)
            train_tokens += tokens

    if training:
        if groups != read("groups"):
            raise ValueError("Group assignment mismatch")
        probes = read("probes")
        check, = read("verification")
        state, sampler = read("checkpoints")
        complete = updates == cfg["training"]["steps"]
        if (not complete and not (allow_short and len(rows) == len(plan) and updates > 0)):
            raise ValueError("Training did not reach the requested update count")
        if (updates != check["updates"]
                or state["step"] != updates or sampler["step"] != updates
                or not state["state"] or not sampler["sampler"] or state["bytes"] <= 0):
            raise ValueError("Checkpoint metadata mismatch")
        signal = sum(m.get("recovery/loss_tokens", 0) > 0 for m in metrics)
        if check.get("updates_with_recovery", signal) != signal:
            raise ValueError("Wrong number of updates with recovery signal")
        scores = np.array([p["logprobs"] for p in probes])
        expected = [(i, False, False) for i in range(updates + 1)]
        exhausted = cfg["training"]["steps"] + cfg["training"]["max_empty_batches"]
        for i, entry in enumerate(continuations):
            step = entry["updates"]
            pos = step + 2 * i + 1
            if (entry["batches"] != exhausted or exhausted >= len(metrics)
                    or metrics[exhausted - 1]["updates"] != step or entry["extra_batches"] < 1
                    or not np.allclose(scores[pos:pos + 2], scores[pos - 1], atol=1e-5, rtol=1e-5)):
                raise ValueError("Continuation boundary mismatch")
            expected[pos:pos] = [(step, True, False), (step, False, True)]
            exhausted += entry["extra_batches"]
        expected.append((updates, True, False))
        actual = [(p["step"], p.get("reloaded", False), p.get("resumed", False)) for p in probes]
        if (actual != expected
                or probes[0]["ids"] != all_traces[0].tokens or scores.shape[1] != len(probes[0]["ids"]) - 1
                or np.max(abs(scores[0] - scores[-2])) != check["initial_final_max_delta"]
                or not np.isfinite(scores).all() or np.array_equal(scores[0], scores[-2])
                or not np.allclose(scores[-2], scores[-1], rtol=1e-5, atol=1e-5)
                or np.max(abs(scores[-1] - scores[-2])) != check["reload_max_delta"]):
            raise ValueError("Checkpoint verification mismatch")
        train_tokens += scores.size
    else:
        check = metrics[0]
    usage = read("usage")
    totals = summarize(all_traces)
    cost = (149 * totals["prefill_tokens"] + 454 * (totals["generated_tokens"] + train_tokens)) / 1e8
    if (sum(r["train"] for r in usage) != train_tokens
            or sum(r["prefill"] for r in usage) != totals["prefill_tokens"]
            or sum(r["generated"] for r in usage) != totals["generated_tokens"]
            or not isclose(cost, sum(r["units"] for r in usage) / 1e8)
            or not isclose(cost, check["estimated_cny"]) or cost > run["budget_cny"]):
        raise ValueError("Usage mismatch")
    print(root, "replay OK", len(all_traces), "traces including",
          sum(t.origin is not None for t in all_traces), "suffixes, recovery loss tokens",
          sum(m.get("recovery/loss_tokens", 0) for m in metrics), "estimated CNY", cost)
    if selection:
        print("Counterfactual selection only, no new rollouts or gradients:", dict(selection))
    if margins:
        print("Zero vs one spare call on the same ordinary groups:", dict(margins))
    if semantic:
        print("Tool vs semantic selection on the same ordinary prompts:", dict(semantic))
    if margins or semantic:
        # Keep Phase 6's frozen margin evidence separate from the later offline comparison.
        return dict(margins or semantic)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path(".local/tokenizer"))
    parser.add_argument("--compare-selectors", action="store_true",
                        help="Compare candidate availability on the same recovery training log")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
    for directory in args.runs:
        audit(directory, tok, compare_selectors=args.compare_selectors)

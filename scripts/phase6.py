"""Recompute the frozen high-difficulty comparison from public actions. No SDK required."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from recoveragent.environment import OrderEnv
from recoveragent.hard_tasks import protocol_digest
from recoveragent.protocol import SCHEMAS
from recoveragent.rollout import execute_action
from recoveragent.schedule import ARMS, arm_config, sampling_seed
from recoveragent.tasks import evaluation_tasks, training_tasks
from scripts.phase5 import episode_stats, training_results, usage
from scripts.replay import counts, paired, replay_episode


POLICIES = ("base", *ARMS)
CONTRASTS = (("margin", "recovery"), ("recovery", "grpo"), ("margin", "grpo"))
SUITE, SPLIT, EVAL_FILE, REVIEW_KEY = "phase6", "test", "evaluation", "margin_replay"
TRAIN_CAP, EVAL_CAP = 11.20, 2.10


def check_protocol(cfg):
    if (cfg.get("suite") != "phase6" or cfg["tasks"] != {"train": 128, "test": 64}
            or cfg["training"]["steps"] != 20 or cfg != arm_config(cfg, "grpo")
            or cfg.get("protocol_digest") != protocol_digest(cfg)):
        raise ValueError("Expected the frozen Phase 6 protocol")


def paired_comparisons(groups):
    """Exact two-sided McNemar tests. Adjust only the three prespecified LoRA contrasts."""
    results = {}
    for left, right in CONTRASTS:
        pair = paired(groups[left], groups[right])
        delta = len(pair["wins"]) - len(pair["losses"])
        pair.update(delta_pp=100 * delta / len(groups[left]))
        results[f"{left}_vs_{right}"] = pair
    floor = 0.0
    for i, pair in enumerate(sorted(results.values(), key=lambda p: p["exact_p"])):
        floor = max(floor, min(1.0, (len(results) - i) * pair["exact_p"]))
        pair["holm_p"] = floor
    return results


def score_policies(cfg, rows, split, policies, cap, show=None):
    tasks = evaluation_tasks(cfg | {"evaluation_split": split})
    groups = {p: {} for p in policies}
    for row in rows:
        policy, key = row["policy"], row["task_id"]
        if (policy not in groups or key in groups[policy] or "origin" in row
                or "advantage" in row or "batch" in row):
            raise ValueError("Duplicate, unknown or non-evaluation trajectory")
        groups[policy][key] = row
    results = {}
    for policy, group in groups.items():
        if group.keys() != {t.task_id for t in tasks}:
            raise ValueError(f"Incomplete {split} set for {policy}")
        categories = defaultdict(list)
        for index, task in enumerate(tasks):
            row = group[task.task_id]
            if row["sampling_seed"] != sampling_seed(cfg, 0, index, 0):
                raise ValueError(f"Unexpected {split} sampling seed")
            replay_episode(row, task, cfg["rollout"], show=task.task_id == show)
            for category in (task.kind, task.template, "-".join(task.fault_plan)):
                categories[category].append(row)
        episodes = group.values()
        stats = episode_stats(episodes) | usage(episodes)
        if stats["estimated_cny"] > cap:
            raise ValueError("Evaluation spend above limit")
        stats.update(
            by_condition={k: counts(v) for k, v in categories.items()},
            missing_verification=sum(p["protected_ok"] and p["correct"] == p["requested"] > p["verified"]
                                     for p in (r["progress"] for r in episodes)),
            errors=dict(Counter(e for r in episodes for e in r["errors"] if e)),
            terminations=dict(Counter(r["termination"] for r in episodes)),
        )
        results[policy] = stats
    return results, groups


def test_results(cfg, rows, show=None):
    results, groups = score_policies(cfg, rows, SPLIT, POLICIES, EVAL_CAP, show)
    return results, paired_comparisons(groups)


def action_feedback(env, cfg, actions):
    failures = set()
    for text in actions:
        action = text.rsplit("</think>", 1)[-1] if cfg["rollout"]["enable_thinking"] else text
        call, obs, _ = execute_action(env, action, failures)
        yield call, obs


def first_error_margins(cfg, rows):
    """Count viable first errors before token-prefix deduplication in the shared slots."""
    tasks = {t.task_id: t for t in training_tasks(cfg)}
    settings = cfg["training"]
    width = (settings["groups_per_batch"] - 1) * settings["group_size"]
    seen, margins = Counter(), Counter()
    for row in rows:
        if "origin" in row or seen[row["batch"]] >= width:
            continue
        seen[row["batch"]] += 1
        env = OrderEnv(tasks[row["task_id"]])
        # An error needs a following turn to provide the sampled post-error prompt.
        for turn, (call, obs) in enumerate(action_feedback(env, cfg, row["actions"][:-1]), 1):
            if obs["ok"] or call is None or call.name not in SCHEMAS:
                continue
            left = cfg["rollout"]["max_tool_calls"] - turn
            minimum = env.min_remaining_calls()
            if 0 < minimum <= left:
                margins[left - minimum] += 1
                break
    return margins


def copy_diagnostics(cfg, rows, *, split="test", policies=POLICIES):
    """Post hoc counts for cross-order copies, separate from the prespecified endpoints."""
    cases = {t.task_id: t for t in evaluation_tasks(cfg | {"evaluation_split": split})
             if t.kind == "copy"}
    totals = {policy: Counter() for policy in policies}
    for row in rows:
        task = cases.get(row["task_id"])
        if task is None:
            continue
        env = OrderEnv(task)
        reference = env.orders[task.reference_id]
        read = wrong_match = False
        for call, obs in action_feedback(env, cfg, row["actions"]):
            order = obs.get("order", {})
            if order.get("order_id") == task.reference_id and order["address"] == task.destination:
                read = True
            # matches only compares against the model's proposed address.
            if (obs.get("matches") and call.arguments["order_id"] == task.target_id
                    and env.orders[task.target_id].address != task.destination):
                wrong_match = True
        copied = env.orders[task.target_id].address == task.destination
        totals[row["policy"]].update(
            episodes=1, successes=env.success, read_reference=read, copied=copied,
            read_but_not_copied=read and not copied, wrong_address_match=wrong_match,
            edited_reference=env.orders[task.reference_id] != reference)
    return totals


def train_arm(cfg, arm, rows, evidence, show=None):
    """Reuse the strict Phase 5 replay and preserve zero-advantage groups."""
    config = arm_config(cfg, arm)
    stats = training_results(config, rows, evidence, show)
    review = evidence["margin_replay"]
    if (review["batches"] != len(evidence["batches"])
            or not 0 <= review["candidates_after"] <= review["candidates_before"]
            or not 0 <= review["lost_slot"] <= review["changed_choice"]
            <= review["fewer_candidates"] <= review["batches"]):
        raise ValueError("Invalid offline margin comparison")
    if arm != "grpo":
        key = "candidates_before" if arm == "recovery" else "candidates_after"
        if review[key] != sum(b["recovery/eligible_prefixes"] for b in evidence["batches"]):
            raise ValueError("Inconsistent candidate count")
    if stats["estimated_cny"] > TRAIN_CAP:
        raise ValueError("Training spend above limit")
    for key in ("active_recovery_groups", "mixed_recovery_groups"):
        stats.setdefault(key, 0)
    stats.update(
        batches=len(evidence["batches"]),
        trained_trajectories=sum(r["advantage"] != 0 for r in rows),
        recovery_prefix_tokens=sum(r["origin"]["prefix_length"] for r in rows if "origin" in r),
        active_from_success_groups=sum(bool(f["loss_tokens"]) and f["parent_success"] for f in stats["forks"]),
        tight_forks=sum(f["spare_calls_over_lower_bound"] == 0 for f in stats["forks"]),
        normal_by_kind=dict(Counter(r["task_id"].split("-")[2] for r in rows if "origin" not in r)),
    )
    return stats


def training_alignment(cfg, training):
    """Compare the same planned ordinary draws. Matching seeds need not give identical actions."""
    settings = cfg["training"]
    width = (settings["groups_per_batch"] - 1) * settings["group_size"]
    steps = settings["steps"]
    common = {}
    for arm, rows in training.items():
        batches = defaultdict(list)
        for r in rows:
            if "origin" not in r:
                batches[r["batch"]].append(r)
        common[arm] = [r for i in range(1, steps + 1) for r in batches[i][:width]]
        if len(common[arm]) != steps * width:
            raise ValueError("Incomplete shared ordinary draws")
    pairs = {}
    for a, b in combinations(training, 2):
        equal = []
        for left, right in zip(common[a], common[b], strict=True):
            if any(left[k] != right[k] for k in ("task_id", "batch", "branch", "sampling_seed")):
                raise ValueError("Task or seed drift between training arms")
            equal.append(left["actions"] == right["actions"])
        pairs[f"{a}_vs_{b}"] = dict(same_actions=sum(equal), same_actions_before_first_update=sum(equal[:width]))
    return dict(ordinary_draws=width * steps, before_first_update=width, pairs=pairs)


def summarize(cfg, training, evidence, evaluation, show=None):
    check_protocol(cfg)
    if set(training) != set(ARMS) or set(evidence) != set(ARMS):
        raise ValueError("Missing or unexpected policy")
    if show and not any(r["task_id"] == show for rows in (*training.values(), evaluation) for r in rows):
        raise ValueError("Unknown recorded task")
    results = {}
    for arm in ARMS:
        if show and show.startswith("train-"):
            print(f"--- {arm} ---")
        results[arm] = train_arm(cfg, arm, training[arm], evidence[arm], show)
    scores, contrasts = test_results(cfg, evaluation, show)
    total = sum(m["estimated_cny"] for m in (*results.values(), *scores.values()))
    return dict(protocol=cfg, training=results, training_alignment=training_alignment(cfg, training),
                optimizer_evidence=evidence, evaluation=scores,
                comparisons=contrasts, estimated_cny=round(total, 8))


def check_report(directory, show=None, *, diagnose_copy=False):
    def read(name):
        return [json.loads(s) for s in (directory / f"{name}.jsonl").read_text("utf-8").splitlines()]

    recorded = json.loads((directory / "summary.json").read_text("utf-8"))
    training = {arm: read(f"training-{arm}") for arm in ARMS}
    evaluation = read("evaluation")
    report = summarize(recorded["protocol"], training, recorded["optimizer_evidence"], evaluation, show)
    if report != recorded:
        raise ValueError("Phase 6 summary mismatch")
    for name, stats in report["training"].items():
        margins = first_error_margins(recorded["protocol"], training[name])
        review = recorded["optimizer_evidence"][name]["margin_replay"]
        if (review["candidates_before"] > margins.total()
                or (not margins[0] and (review["fewer_candidates"]
                                        or review["candidates_before"] != review["candidates_after"]))):
            raise ValueError("Margin replay inconsistent with first viable errors")
        print(f"{name:9} {stats['updates']} updates, {stats['active_recovery_groups']}/"
              f"{stats['recovery_groups']} active recovery groups, "
              f"{stats['recovery_loss_tokens']} recovery loss tokens, "
              f"{margins[0]}/{margins.total()} first viable errors with zero spare calls")
    for name, stats in report["evaluation"].items():
        print(f"{name:9} {stats['successes']}/{stats['episodes']} strict successes, "
              f"{stats['verified_targets']}/{stats['requested_targets']} verified targets, "
              f"{stats['protected_violations']} episodes with side writes")
    for name, pair in report["comparisons"].items():
        print(f"{name:22} W/T/L {len(pair['wins'])}/{pair['ties']}/{len(pair['losses'])}  "
              f"delta {pair['delta_pp']:+.3f} pp  exact p={pair['exact_p']:.5g}  "
              f"Holm p={pair['holm_p']:.5g}")
    print(f"Estimated CNY {report['estimated_cny']:.8f}")
    if diagnose_copy:
        print("Post hoc copy diagnostics (counts of customers, indicators may overlap)")
        for policy, stats in copy_diagnostics(recorded["protocol"], evaluation).items():
            print(f"{policy:9} {dict(stats)}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/phase6"))
    parser.add_argument("--task", help="Replay one test customer or training task across policies")
    parser.add_argument("--diagnose-copy", action="store_true",
                        help="Show post hoc reference-read, write and verification counts")
    args = parser.parse_args()
    check_report(args.report, args.task, diagnose_copy=args.diagnose_copy)

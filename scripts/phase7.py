"""Replay the semantic selection pilot on public training and development actions."""

import argparse
import json
from collections import Counter
from pathlib import Path

from recoveragent.environment import OrderEnv
from recoveragent.hard_tasks import protocol_digest
from recoveragent.recovery import SEMANTIC_ERRORS, semantic_error
from recoveragent.schedule import PILOT_ARMS as ARMS, arm_config
from recoveragent.tasks import training_tasks
from scripts.phase5 import restore_parent, semantic_event, training_results
from scripts.phase6 import action_feedback, copy_diagnostics, score_policies, training_alignment
from scripts.replay import paired

SUITE, SPLIT, EVAL_FILE, REVIEW_KEY = "phase7", "dev", "development", "selector_replay"
POLICIES = ("base", *ARMS)
TRAIN_CAP, EVAL_CAP = 2.65, .90


def check_protocol(cfg):
    if (cfg.get("suite") != SUITE or cfg["tasks"] != {"train": 24, "dev": 32}
            or cfg["training"]["steps"] != 4 or cfg != arm_config(cfg, "recovery")
            or cfg.get("protocol_digest") != protocol_digest(cfg)):
        raise ValueError("Expected the frozen Phase 7 pilot")


def opportunities(cfg, rows):
    """Count failed sources before prefix deduplication. Exclude the fallback slot."""
    tasks = {t.task_id: t for t in training_tasks(cfg)}
    settings = cfg["training"]
    width = (settings["groups_per_batch"] - 1) * settings["group_size"]
    used, reasons, kinds = Counter(), Counter(), Counter()
    failed = no_prior_error = 0
    eligible = set()
    for row in rows:
        batch = row["batch"]
        if "origin" in row or used[batch] >= width:
            continue
        used[batch] += 1
        if row["success"]:
            continue
        failed += 1
        task = tasks[row["task_id"]]
        event = semantic_event(row, task, cfg)
        if event:
            turn, reason, _ = event
            reasons[reason] += 1
            kinds[task.kind] += 1
            no_prior_error += int(not any(row["errors"][:turn - 1]))
            eligible.add(batch)
    if not used or any(n != width for n in used.values()):
        raise ValueError("Incomplete ordinary groups")
    return dict(ordinary=used.total(), failed=failed, viable=reasons.total(), by_reason=dict(reasons),
                by_kind=dict(kinds), no_prior_error=no_prior_error, eligible_batches=sorted(eligible))


def train_arm(cfg, arm, rows, evidence, show=None):
    config = arm_config(cfg, arm)
    stats = training_results(config, rows, evidence, show)
    review = evidence[REVIEW_KEY]
    candidates = opportunities(config, rows)
    semantic = [f for f in stats["forks"] if f["origin"]["error"] in SEMANTIC_ERRORS]
    expected = candidates["eligible_batches"] if arm == "semantic" else []
    key = "semantic_policy_candidates" if arm == "semantic" else "tool_candidates"
    n = len(evidence["batches"])
    if (review["batches"] != n or review["semantic_picks"] != len(candidates["eligible_batches"])
            or any(type(x) is not int or x < 0 for x in review.values())
            or max(review["tool_candidates"], review["semantic_policy_candidates"]) > candidates["ordinary"]
            or review["semantic_policy_candidates"] < review["semantic_picks"]
            or [f["batch"] for f in semantic] != expected
            or not 0 <= review["gained_slots"] <= review["changed_prompts"] <= review["semantic_picks"]
            or review[key] != sum(b["recovery/eligible_prefixes"] for b in evidence["batches"])):
        raise ValueError("Inconsistent selector comparison")
    if stats["estimated_cny"] > TRAIN_CAP:
        raise ValueError("Training spend above limit")
    for k in ("active_recovery_groups", "mixed_recovery_groups"):
        stats.setdefault(k, 0)
    size = cfg["training"]["recovery_group_size"]
    stats.update(batches=n, opportunities=candidates,
                 trained_trajectories=sum(r["advantage"] != 0 for r in rows),
                 semantic_groups=len(semantic), semantic_successes=sum(f["successes"] for f in semantic),
                 semantic_active=sum(f["loss_tokens"] > 0 for f in semantic),
                 semantic_mixed=sum(0 < f["successes"] < size for f in semantic),
                 semantic_loss_tokens=sum(f["loss_tokens"] for f in semantic))
    return stats


def summarize(cfg, training, evidence, development, show=None):
    check_protocol(cfg)
    if set(training) != set(ARMS) or set(evidence) != set(ARMS):
        raise ValueError("Missing or unexpected training arm")
    if show and not any(r["task_id"] == show for group in (*training.values(), development) for r in group):
        raise ValueError("Unknown recorded task")
    results = {}
    for arm in ARMS:
        if show and show.startswith("train-"):
            print(f"--- {arm} ---")
        results[arm] = train_arm(cfg, arm, training[arm], evidence[arm], show)
    scores, groups = score_policies(cfg, development, SPLIT, POLICIES, EVAL_CAP, show)
    pair = paired(groups["semantic"], groups["recovery"])
    pair["delta_pp"] = 100 * (len(pair["wins"]) - len(pair["losses"])) / len(groups["semantic"])
    cost = sum(r["estimated_cny"] for r in (*results.values(), *scores.values()))
    return dict(protocol=cfg, training=results, training_alignment=training_alignment(cfg, training),
                optimizer_evidence=evidence, development=scores, semantic_vs_recovery=pair,
                copy_diagnostics=copy_diagnostics(cfg, development, split=SPLIT, policies=POLICIES),
                estimated_cny=round(cost, 8))


def read(directory, name):
    return [json.loads(x) for x in (directory / f"{name}.jsonl").read_text("utf-8").splitlines()]


def diagnose_forks(cfg, rows):
    """Post-hoc diagnosis of the new suffix only. A repeated risk counts once per branch."""
    tasks = {t.task_id: t for t in training_tasks(cfg)}
    parents = {(r["batch"], r["task_id"], r["branch"]): r for r in rows if "origin" not in r}
    by_task = {}
    for row in rows:
        origin = row.get("origin")
        if not origin or origin["error"] not in SEMANTIC_ERRORS:
            continue
        task = tasks[row["task_id"]]
        parent = parents[row["batch"], task.task_id, origin["source_branch"]]
        snapshot, _, _ = restore_parent(parent, task, origin, cfg)
        env = OrderEnv.restore(snapshot)
        risks = {semantic_error(env, call, obs) for call, obs in action_feedback(env, cfg, row["actions"])}
        counts = by_task.setdefault(task.task_id, Counter())
        counts.update(branches=1, succeeded=env.success, same_risk=origin["error"] in risks,
                      side_write=not env.protected_ok, positive_failure=not env.success and row["advantage"] > 0)
        if task.kind == "copy":
            copied = env.orders[task.target_id].address == task.destination
            counts.update(copy_tasks=1, copied=copied, copied_without_side_write=copied and env.protected_ok)
    return by_task


def check_report(directory, show=None, *, diagnose=False):
    recorded = json.loads((directory / "summary.json").read_text("utf-8"))
    training = {a: read(directory, f"training-{a}") for a in ARMS}
    report = summarize(recorded["protocol"], training, recorded["optimizer_evidence"],
                       read(directory, EVAL_FILE), show)
    if report != recorded:
        raise ValueError("Phase 7 summary mismatch")
    for arm, s in report["training"].items():
        review = report["optimizer_evidence"][arm][REVIEW_KEY]
        print(f"{arm}: {s['updates']} updates, {s['active_recovery_groups']}/{s['recovery_groups']} "
              f"active recovery groups, {s['semantic_groups']} semantic groups, "
              f"{s['semantic_loss_tokens']} semantic loss tokens, "
              f"{review['changed_prompts']}/{s['batches']} prompts differ between selection rules")
    for name, s in report["development"].items():
        copy = report["copy_diagnostics"][name]
        print(f"Dev {name}: {s['successes']}/{s['episodes']} strict, "
              f"{copy['successes']}/{copy['episodes']} copies, {s['protected_violations']} side-write cases")
    pair = report["semantic_vs_recovery"]
    print(f"Semantic vs. recovery W/T/L {len(pair['wins'])}/{pair['ties']}/{len(pair['losses'])}, "
          f"delta {pair['delta_pp']:+.3f} pp, exact p={pair['exact_p']:.5g}")
    print(f"Estimated CNY {report['estimated_cny']:.8f}")
    if diagnose:
        by_task = diagnose_forks(arm_config(recorded["protocol"], "semantic"), training["semantic"])
        total = Counter()
        for key, counts in by_task.items():
            print(key, dict(counts))
            total.update(counts)
        print("Pre-action suffixes only (post-hoc):", dict(total))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/phase7"))
    parser.add_argument("--task", help="Inspect one development customer or training task")
    parser.add_argument("--diagnose-forks", action="store_true", help="Count repeated risks on semantic suffixes")
    parser.add_argument("--history", action="store_true", help="Only recount Phase 6 training opportunities")
    args = parser.parse_args()
    if args.history:
        folder = Path("reports/phase6")
        cfg = json.loads((folder / "summary.json").read_text("utf-8"))["protocol"]
        for arm in ("grpo", "recovery", "margin"):
            print(arm, opportunities(cfg, read(folder, f"training-{arm}")))
    else:
        check_report(args.report, args.task, diagnose=args.diagnose_forks)

"""Audit a matched comparison, then export only synthetic actions and numeric metrics."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from recoveragent.tasks import make_tasks
from scripts.audit import audit
from scripts.evaluate import saved_sampler
from scripts.replay import by_fault, check_report, comparisons, counts


def read(root, name):
    return [json.loads(s) for s in (root / f"{name}.jsonl").read_text("utf-8").splitlines()]


def public_episode(policy, row):
    episode = dict(policy=policy, task_id=row["task"]["task_id"], sampling_seed=row["sampling_seed"],
                   actions=[s["text"] for s in row["steps"]],
                   errors=[s["observation"].get("error") for s in row["steps"]],
                   **{k: row[k] for k in ("success", "termination", "repeated_errors", "reward",
                                         "prefill_tokens", "generated_tokens")})
    if "progress" in row:
        episode["progress"] = {k: row["progress"][k] for k in (
            "requested", "correct", "verified", "protected_ok", "faults_triggered", "exempt_repeats")}
    return episode


def recovery_examples(directory):
    """Keep each selected parent and all its branches, including zero-advantage groups."""
    parents, branches = {}, defaultdict(list)
    for row in read(directory, "rollouts"):
        key = (row["batch"], row["task"]["task_id"])
        if "origin" in row:
            origin = row["origin"]
            branches[key + (origin["source_branch"], origin["error_turn"])].append(row)
        else:
            parents[key + (row["branch"],)] = row
    examples = []
    for group in read(directory, "groups"):
        if "origin" not in group:
            continue
        origin = group["origin"]
        key = (group["batch"], group["task"], origin["source_branch"])
        children = branches[key + (origin["error_turn"],)]
        examples.append(dict(batch=group["batch"], origin=origin, advantages=group["advantages"],
                             parent=public_episode("parent", parents[key]),
                             branches=[public_episode(f"branch-{r['branch']}", r) for r in children]))
    return examples


def training_summary(directory, metrics):
    run, = read(directory, "run")
    check, = read(directory, "verification")
    settings = run["config"]["training"]
    groups = len(metrics) * settings["groups_per_batch"]
    # audit() has already checked group order. Distinguish process-only signal
    # from groups that actually contain both successes and failures.
    rows = read(directory, "rollouts")
    tasks = {r["task"]["task_id"]: r["task"]["fault"] for r in rows if "origin" not in r}
    stream = iter(rows)
    outcomes = Counter()
    for group in read(directory, "groups"):
        successes = [next(stream)["success"] for _ in group["rewards"]]
        if any(group["advantages"]):
            key = "all_success" if all(successes) else "mixed" if any(successes) else "all_failure"
            outcomes[key] += 1
    normal = sum(m["episodes"] for m in metrics)
    suffixes = sum(m.get("recovery/episodes", 0) for m in metrics)
    tokens = sum(m["training_tokens"] for m in metrics)
    probes = sum(len(p["logprobs"]) for p in read(directory, "probes"))
    return dict(
        recovery_enabled=settings.get("recovery_enabled", False), updates=check["updates"],
        batches=len(metrics), resumed_after_batches=[c["batches"] for c in run.get("continuations", [])],
        groups=groups, active_groups=groups - sum(m["degenerate_groups"] for m in metrics),
        active_groups_by_outcome=dict(outcomes), distinct_tasks=len(tasks),
        distinct_tasks_by_fault=dict(Counter(tasks.values())), normal_episodes=normal,
        trained_trajectories=sum(m["trained_trajectories"] for m in metrics),
        recovery_episodes=suffixes,
        recovery_successes=sum(m.get("recovery/successes", 0) for m in metrics),
        recovery_groups=sum(m.get("recovery/groups", 0) for m in metrics),
        active_recovery_groups=sum(m.get("recovery/groups", 0) - m.get("recovery/degenerate_groups", 0)
                                   for m in metrics),
        recovery_fallback_groups=sum(m.get("recovery/fallback_groups", 0) for m in metrics),
        updates_with_recovery=sum(m.get("recovery/loss_tokens", 0) > 0 for m in metrics),
        normal_mean_reward=sum(m["mean_reward"] * m["episodes"] for m in metrics) / normal,
        recovery_mean_reward=(sum(m.get("recovery/mean_reward", 0) *
                                  m.get("recovery/episodes", 0) for m in metrics) / suffixes
                              if suffixes else None),
        ppo_loss_mean=sum(m.get("ppo/loss_sum", 0) for m in metrics) / tokens,
        prefill_tokens=sum(m.get("all/prefill_tokens", m["prefill_tokens"]) for m in metrics),
        generated_tokens=sum(m.get("all/generated_tokens", m["generated_tokens"]) for m in metrics),
        training_tokens=tokens, probe_tokens=probes, loss_tokens=sum(m["loss_tokens"] for m in metrics),
        recovery_prefix_tokens=sum(m.get("recovery/prefix_tokens", 0) for m in metrics),
        recovery_loss_tokens=sum(m.get("recovery/loss_tokens", 0) for m in metrics),
        initial_final_max_delta=check["initial_final_max_delta"],
        reload_max_delta=check["reload_max_delta"], estimated_cny=check["estimated_cny"])


def matched_config(base_cfg, configs):
    for cfg in configs.values():
        if any(cfg[k] != base_cfg[k] for k in ("model", "tasks", "seed", "rollout")):
            raise ValueError("Different model, split or rollout protocol")
    standard = configs["grpo"]["training"]
    mixed = configs["recovery"]["training"]
    if (standard.get("recovery_enabled") or not mixed.get("recovery_enabled")
            or (standard | {"recovery_enabled": True}) != mixed):
        raise ValueError("Training setups must differ only in recovery_enabled")


def export(base, grpo, recovery, out, tokenizer):
    runs = {"grpo": grpo, "recovery": recovery}
    evaluations = {"base": base, **{policy: paths[1] for policy, paths in runs.items()}}
    base_cfg = read(base, "run")[0]["config"]
    configs = {key: read(train, "run")[0]["config"] for key, (train, _) in runs.items()}
    matched_config(base_cfg, configs)
    training = {k: v for k, v in configs["grpo"]["training"].items()
                if k != "recovery_enabled" and isinstance(v, (int, float))}
    protocol = dict(model=base_cfg["model"], seed=base_cfg["seed"],
                    train_tasks=base_cfg["tasks"]["train"], test_tasks=base_cfg["tasks"]["test"],
                    rollout=base_cfg["rollout"], training=training)
    tasks = {t.task_id: t for t in make_tasks("test", protocol["test_tasks"], protocol["seed"])}
    summary = dict(protocol=protocol, training={}, evaluation={}, paired={})
    curves, episodes = [], {}
    paths = {"base": None}
    for policy, (train, _) in runs.items():
        audit(train, tokenizer)
        paths[policy] = saved_sampler(train)
        metrics = read(train, "metrics")
        summary["training"][policy] = training_summary(train, metrics)
        for metric in metrics:
            # Drop SDK strings, checkpoint references, workspace info and file paths.
            numeric = {k: v for k, v in metric.items() if isinstance(v, (int, float))}
            curves.append(dict(policy=policy, **numeric))
    if paths["grpo"] == paths["recovery"]:
        raise ValueError("Trained policies point to the same sampler")
    for policy, directory in evaluations.items():
        cfg = read(directory, "run")[0]["config"]
        if any(cfg[k] != base_cfg[k] for k in ("model", "tasks", "seed", "rollout")):
            raise ValueError("Evaluation protocol mismatch")
        stats, = read(directory, "metrics")
        if stats["sampler"] != paths[policy]:
            raise ValueError(f"Incorrect checkpoint for {policy}")
        audit(directory, tokenizer)
        rows = read(directory, "rollouts")
        episodes[policy] = {r["task"]["task_id"]: public_episode(policy, r) for r in rows}
        summary["evaluation"][policy] = {k: v for k, v in stats.items()
                                         if k != "sampler" and (isinstance(v, (int, float)) or v is None)}
        summary["evaluation"][policy].update(counts(episodes[policy].values()))
        summary["evaluation"][policy]["by_fault"] = by_fault(episodes[policy], tasks)
    summary["paired"] = comparisons(episodes)

    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", "utf-8")
    examples = recovery_examples(recovery[0])
    (out / "branches.json").write_text(json.dumps(examples, indent=2, allow_nan=False) + "\n", "utf-8")
    for name, rows in (("training", curves), ("evaluation", [r for g in episodes.values() for r in g.values()])):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for item in rows:
                f.write(json.dumps(item, allow_nan=False) + "\n")
    check_report(out)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Base evaluation directory")
    for policy in ("grpo", "recovery"):
        parser.add_argument("--" + policy, type=Path, nargs=2, required=True, metavar=("TRAIN", "EVAL"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path(".local/tokenizer"))
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
    export(args.base, args.grpo, args.recovery, args.out, tok)

"""Offline paired replay of the challenge. Only exporting raw runs needs third-party packages."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from recoveragent.challenge import case_seed, challenge_tasks, protocol_digest
from recoveragent.environment import OrderEnv
from scripts.replay import counts, replay_episode


POLICIES = ("base", "grpo", "recovery")
FACTORS = (("single", "multi"), ("one", "chain"), ("direct", "alternate"))


def factors(task):
    return (task.secondary is not None, task.follow_up is not None, task.template != "direct")


def replay_split(cfg, split, rows, show=None):
    """Require exactly one trajectory per policy and task, with the prescribed common seed."""
    tasks = {t.task_id: t for t in challenge_tasks(split, cfg["tasks"][split], cfg["seed"])}
    groups = {policy: {} for policy in (POLICIES if split == "test" else ("base",))}
    for row in rows:
        key, policy = row["task_id"], row["policy"]
        if key not in tasks or policy not in groups or key in groups[policy]:
            raise ValueError("Unexpected policy, task or duplicate trajectory")
        task = tasks[key]
        if row["sampling_seed"] != case_seed(cfg, task.case):
            raise ValueError(f"Unpaired sampling seed: {key}")
        if any(type(row[k]) is not int or row[k] <= 0 for k in ("generated_tokens", "prefill_tokens")):
            raise ValueError("Invalid token counts")
        env = OrderEnv(task)
        replay_episode(row, task, cfg["rollout"], env=env, show=key == show)
        groups[policy][key] = row | dict(
            state_correct=env.protected_ok and env.correct_targets == len(task.targets),
            side_effect=not env.protected_ok,
            correct_targets=env.correct_targets, verified_targets=len(env.verified),
            faults_triggered=len(task.fault_plan) - len(env.remaining_faults))
        if key == show:
            print(f"  correct={env.correct_targets}/{len(task.targets)} "
                  f"verified={len(env.verified)} protected_ok={env.protected_ok} "
                  f"untriggered_faults={len(env.remaining_faults)}")
    if any(group.keys() != tasks.keys() for group in groups.values()):
        raise ValueError(f"Incomplete policy coverage on {split}")
    return tasks, groups


def factor_effects(tasks, group):
    """Hold customer and two other factors fixed. Never pair across customers."""
    outcomes = {(t.case, *factors(t)): group[key]["success"] for key, t in tasks.items()}
    effects = {}
    for i, (control, challenge) in enumerate(FACTORS, 1):
        pairs = [(ok, outcomes[k[:i] + (True,) + k[i + 1:]])
                 for k, ok in outcomes.items() if not k[i]]
        lost = sum(before and not after for before, after in pairs)
        gained = sum(after and not before for before, after in pairs)
        effects[f"{control}_to_{challenge}"] = dict(
            pairs=len(pairs), before=sum(a for a, _ in pairs), after=sum(b for _, b in pairs),
            lost=lost, gained=gained, delta_pp=100 * (gained - lost) / len(pairs))
    return effects


def summarize_policy(tasks, group):
    rows = group.values()
    totals = counts(rows)
    correct = sum(r["state_correct"] for r in rows)
    prefill = sum(r["prefill_tokens"] for r in rows)
    generated = sum(r["generated_tokens"] for r in rows)
    cells, templates, worlds = defaultdict(list), defaultdict(list), defaultdict(list)
    for key, task in tasks.items():
        name = "-".join(pair[flag] for flag, pair in zip(factors(task), FACTORS, strict=True))
        cells[name].append(group[key])
        templates[task.template].append(group[key])
        worlds[str(task.case)].append(group[key])

    def scores(buckets):
        return {k: dict(successes=sum(r["success"] for r in g), episodes=len(g),
                        state_correct=sum(r["state_correct"] for r in g))
                for k, g in buckets.items()}

    return totals | dict(
        state_correct=correct, missing_verification=correct - totals["successes"],
        protected_violations=sum(r["side_effect"] for r in rows),
        requested_targets=sum(len(t.targets) for t in tasks.values()),
        correct_targets=sum(r["correct_targets"] for r in rows),
        verified_targets=sum(r["verified_targets"] for r in rows),
        faults_scheduled=sum(len(t.fault_plan) for t in tasks.values()),
        faults_triggered=sum(r["faults_triggered"] for r in rows),
        terminations=dict(Counter(r["termination"] for r in rows)),
        errors=dict(Counter(e for r in rows for e in r["errors"] if e)),
        prefill_tokens=prefill, generated_tokens=generated,
        estimated_cny=(149 * prefill + 454 * generated) / 1e8,
        cells=scores(cells), templates=scores(templates), customers=scores(worlds),
        factor_effects=factor_effects(tasks, group))


def policy_pairs(tasks, groups):
    """Describe discordances. Eight variants of a customer are correlated."""
    pairs = {}
    for reference, candidate in combinations(POLICIES, 2):
        old, new = groups[reference], groups[candidate]
        wins = [k for k in tasks if new[k]["success"] and not old[k]["success"]]
        losses = [k for k in tasks if old[k]["success"] and not new[k]["success"]]
        pairs[f"{candidate}_vs_{reference}"] = dict(wins=wins, losses=losses,
                                                    ties=len(tasks) - len(wins) - len(losses))
    return pairs


def summarize(cfg, development, evaluation, show=None):
    dev_tasks, dev = replay_split(cfg, "dev", development, show)
    tasks, groups = replay_split(cfg, "test", evaluation, show)
    if show and show not in tasks and show not in dev_tasks:
        raise ValueError(f"Unknown task: {show}")
    return dict(protocol=cfg, protocol_sha256=protocol_digest(cfg),
                development=dict(base=summarize_policy(dev_tasks, dev["base"])),
                evaluation={k: summarize_policy(tasks, group) for k, group in groups.items()},
                paired=policy_pairs(tasks, groups))


def check_report(directory: Path, task_id=None):
    def read(name):
        return [json.loads(s) for s in (directory / name).read_text("utf-8").splitlines()]

    expected = json.loads((directory / "summary.json").read_text("utf-8"))
    actual = summarize(expected["protocol"], read("development.jsonl"), read("evaluation.jsonl"), task_id)
    if actual != expected:
        raise ValueError("Challenge protocol or results mismatch")
    dev = actual["development"]["base"]
    print(f"Development (base only): {dev['successes']}/{dev['episodes']}")
    for policy, r in actual["evaluation"].items():
        print(f"{policy:10}  strict {r['successes']}/{r['episodes']}  "
              f"state {r['state_correct']}/{r['episodes']}  "
              f"protected violations {r['protected_violations']}  calls {r['tool_calls']}")
        for factor, stats in r["factor_effects"].items():
            print(f"  {factor:21}  {stats['before']} -> {stats['after']} of {stats['pairs']}  "
                  f"lost {stats['lost']} gained {stats['gained']}  {stats['delta_pp']:+.3f} pp")
    for name, pair in actual["paired"].items():
        print(f"{name}  W/T/L {len(pair['wins'])}/{pair['ties']}/{len(pair['losses'])}")
    return actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/challenge"))
    parser.add_argument("--task", help="Show the actions and feedback for one development or test task")
    args = parser.parse_args()
    check_report(args.report, args.task)

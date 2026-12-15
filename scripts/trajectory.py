"""Rebuild the self-contained trajectory viewer using audited public actions only."""

import argparse
import base64
import json
import zlib
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from recoveragent.environment import OrderEnv
from recoveragent.recovery import Origin, semantic_error
from recoveragent.rollout import execute_action
from recoveragent.tasks import evaluation_tasks, training_tasks
from scripts import challenge, phase5, phase6, phase7, replay

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "assets/trajectory.html"
MARKER = '<script id="archive" type="application/octet-stream">'
# Only include files checked by each protocol's public replay. Ignore any local experiments.
SOURCES = {
    "mvp": (replay, ("evaluation",)),
    "challenge": (challenge, ("development", "evaluation")),
    "phase5": (phase5, ("development", "training")),
    "phase6": (phase6, ("evaluation", "training-grpo", "training-margin", "training-recovery")),
    "phase7": (phase7, ("development", "training-recovery", "training-semantic")),
}


def episode(task, limits, row, snapshot=None, at=0):
    """Reconstruct only the new actions of a suffix. Its shared steps live on the parent."""
    replay.replay_episode(row, task, limits | {"max_tool_calls": limits["max_tool_calls"] - at},
                          snapshot=snapshot)
    env = OrderEnv(task) if snapshot is None else OrderEnv.restore(snapshot)
    frames, failures = [], set()
    for text in row["actions"]:
        action = text.rsplit("</think>", 1)[-1] if limits["enable_thinking"] else text
        call, response, repeated = execute_action(env, action, failures)
        frames.append(dict(text=text, tool=call.name if call else None,
                           args=call.arguments if call else {}, response=response, repeated=repeated,
                           risk=semantic_error(env, call, response), verified=sorted(env.verified),
                           protected=env.protected_ok, correct=env.correct_targets,
                           orders=[[o.address, o.version] for o in env.orders.values()]))
    return dict(label=row["policy"], outcome=row["success"], reward=row["reward"],
                advantage=row.get("advantage"), branch=row.get("branch"),
                generated=row["generated_tokens"], termination=row["termination"], frames=frames)


def case(task, cfg, rows, phase, arm=""):
    ordinary = [r for r in rows if "origin" not in r]
    children = [r for r in rows if "origin" in r]
    limits = cfg["rollout"]
    tracks = [episode(task, limits, row) for row in ordinary]
    fork = None
    if children:
        origin = Origin(**children[0]["origin"])
        source, = [j for j, row in enumerate(ordinary) if row["branch"] == origin.source_branch]
        parent, at = ordinary[source], origin.consumed_calls
        if not 0 <= at < len(parent["actions"]) or any(r["origin"] != children[0]["origin"] for r in children):
            raise ValueError("Invalid fork")
        env, failures = OrderEnv(task), set()
        for action in parent["actions"][:at]:
            execute_action(env, action.rsplit("</think>", 1)[-1] if limits["enable_thinking"] else action, failures)
        snapshot = env.snapshot()
        fork = dict(parent=source, count=len(tracks), at=at, turn=origin.error_turn, error=origin.error,
                    tokens=origin.prefix_length)
        tracks.extend(episode(task, limits, row, snapshot, at) for row in children)
    return dict(phase=phase, arm=arm, id=task.task_id, batch=rows[0].get("batch"),
                kind=getattr(task, "kind", "redirect" if len(task.targets) > 1 else "single"),
                strict=task.strict, instruction=task.instruction, customer=task.orders[0].customer,
                targets=task.targets, reference=getattr(task, "reference_id", None),
                orders=[[o.order_id, o.item, o.address, o.version] for o in task.orders],
                limit=limits["max_tool_calls"], fork=fork, tracks=tracks)


def archive():
    cases = []
    for name, (module, files) in SOURCES.items():
        folder = ROOT / "reports" / name
        with redirect_stdout(StringIO()):
            module.check_report(folder)
        cfg = json.loads((folder / "summary.json").read_text("utf-8"))["protocol"]
        if name == "mvp":
            cfg["tasks"] = {"train": cfg["train_tasks"], "test": cfg["test_tasks"]}
        train = {t.task_id: t for t in training_tasks(cfg)} if name != "challenge" else {}
        if name == "mvp":
            for b in json.loads((folder / "branches.json").read_text("utf-8")):
                parent = b["parent"] | dict(batch=b["batch"], branch=b["origin"]["source_branch"])
                children = [r | dict(origin=b["origin"], branch=i, advantage=b["advantages"][i])
                            for i, r in enumerate(b["branches"])]
                cases.append(case(train[parent["task_id"]], cfg, [parent, *children], name, "recovery"))
        for stem in files:
            path = folder / f"{stem}.jsonl"
            arm = ""
            if stem.startswith("training"):
                tasks = train
                arm = stem.partition("-")[2] or "recovery"
            else:
                split = {"development": "dev", "evaluation": "test"}[stem]
                tasks = {t.task_id: t for t in evaluation_tasks(cfg | {"evaluation_split": split})}
            groups = defaultdict(list)
            for line in path.read_text("utf-8").splitlines():
                row = json.loads(line)
                groups[row["task_id"], row.get("batch")].append(row)
            for (key, _), rows in groups.items():
                cases.append(case(tasks[key], cfg, rows, name, arm))
    return cases


def rebuild(check=False, path=VIEWER):
    cases = archive()
    raw = json.dumps(cases, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    page = path.read_text("utf-8")
    head, marker, rest = page.partition(MARKER)
    old, end, tail = rest.partition("</script>")
    if not (marker and end) or MARKER in tail:
        raise ValueError("Expected one inline archive in the trajectory viewer")
    if check:
        if zlib.decompress(base64.b64decode(old, validate=True)) != raw:
            raise ValueError("Stale trajectory data. Run python -m scripts.trajectory")
    else:
        encoded = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
        path.write_text(head + marker + encoded + end + tail, encoding="utf-8", newline="\n")
    print(f"{len(cases)} cases, {sum(len(c['tracks']) for c in cases)} trajectories, "
          f"{sum(bool(c['fork']) for c in cases)} forks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    rebuild(parser.parse_args().check)

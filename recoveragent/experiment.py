"""Shared evaluation and rollout accounting. One writer process per run directory."""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import swanlab
import yaml

from .recovery import RecoveryPoint
from .rollout import rollout
from .sampling import pytrio_sampler
from .schedule import ARMS, PILOT_ARMS, sampling_seed


def append(path: Path, data: dict):
    line = json.dumps(data, allow_nan=False)
    with path.open("a", encoding="utf-8") as out:
        out.write(line + "\n")


class Budget:
    """Reserve the maximum before submission. Failed requests retain their reservation."""

    def __init__(self, path: Path, limit: float):
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("A positive finite CNY budget is required")
        self.path = path
        self.limit = int(limit * 100_000_000)
        self.lock = Lock()
        self.units = 0
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                self.units += json.loads(line)["units"]

    @property
    def cny(self):
        return self.units / 100_000_000

    def charge(self, *, prefill=0, generated=0, train=0):
        # Qwen3.5-4B 64K, 2026-12-13, fen per million tokens, no cache discount.
        units = 149 * prefill + 454 * (generated + train)
        with self.lock:
            if self.units + units > self.limit:
                raise RuntimeError("Estimated PyTRIO spending limit reached before submission")
            append(self.path, dict(prefill=prefill, generated=generated, train=train, units=units))
            self.units += units


def start_run(config_path, out, limit, name, *, recovery=None, batch_offset=0, steps=None,
              evaluation_split=None, recovery_selection=None, min_spare_calls=None):
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if cfg.get("suite", "mvp") not in {"mvp", "challenge", "phase5", "phase6", "phase7"}:
        raise ValueError("Unknown task suite")
    if cfg.get("suite") == "phase6":
        if evaluation_split not in (None, "test"):
            raise ValueError("Phase 6 has only a held-out test split")
        if evaluation_split:
            cfg["evaluation_split"] = evaluation_split
    elif cfg.get("suite") in ("phase5", "phase7"):
        if evaluation_split not in (None, "dev"):
            raise ValueError("Use --split dev for this pilot. No final test data is loaded.")
        if evaluation_split:
            cfg["evaluation_split"] = evaluation_split
    elif cfg.get("suite") == "challenge":
        if evaluation_split not in {"dev", "test"}:
            raise ValueError("Use scripts.evaluate with a dev or test split for the challenge")
        cfg["evaluation_split"] = evaluation_split
    elif evaluation_split not in (None, "test"):
        raise ValueError("The MVP has only a test evaluation split")
    if steps is not None:
        if steps < 1:
            raise ValueError("Steps must be positive")
        cfg["training"]["steps"] = steps
    if recovery is not None:
        cfg["training"]["recovery_enabled"] = recovery
    if recovery_selection is not None:
        cfg["training"]["recovery_selection"] = recovery_selection
    if min_spare_calls is not None:
        if min_spare_calls < 0:
            raise ValueError("min_spare_calls cannot be negative")
        cfg["training"]["min_spare_calls"] = min_spare_calls
    modes = {"failed_only", "failed_first"}
    if cfg.get("suite") == "phase7":
        modes.add("semantic_first")
    if cfg.get("training", {}).get("recovery_selection", "failed_only") not in modes:
        raise ValueError("Unknown recovery selection strategy")
    if batch_offset:
        cfg["training"]["batch_offset"] = batch_offset
    if cfg["model"] != "Qwen/Qwen3.5-4B":
        raise ValueError("Check model pricing before using this budget meter")
    meta = dict(config=cfg, budget_cny=limit, experiment=name)
    if cfg.get("suite") in ("phase5", "phase6", "phase7"):
        from .hard_tasks import protocol_digest

        meta["protocol_digest"] = protocol_digest(cfg)
        if cfg["suite"] in ("phase6", "phase7"):
            arms = PILOT_ARMS if cfg["suite"] == "phase7" else ARMS
            if (meta["protocol_digest"] != cfg.get("protocol_digest")
                    or not any(arm.items() <= cfg["training"].items() for arm in arms.values())):
                raise ValueError("Settings differ from the frozen experiment protocol")
    out.mkdir(parents=True, exist_ok=False)
    return cfg, open_log(out, meta)


def open_log(out, meta):
    # A continuation copies the original ledger before opening the same budget.
    meter = Budget(out / "usage.jsonl", meta["budget_cny"])
    append(out / "run.jsonl", meta)
    swanlab.init(project="RecoverAgent", name=meta["experiment"], config=meta, mode="offline",
                 log_dir=str((out / "swanlog").resolve()))
    return meter


def collect(client, tasks, cfg, meter, path, *, batch=0, group_size=1):
    """Separate seeds and independent OrderEnv instances, one frozen sampler per batch."""
    tokenizer = client.get_tokenizer()
    options = cfg["rollout"].copy()
    temp = options.pop("temperature")
    jobs = [(i, source, branch) for i, source in enumerate(tasks) for branch in range(group_size)]

    def run(job):
        i, source, branch = job
        point = source if isinstance(source, RecoveryPoint) else None
        task = point.snapshot.task if point else source
        index = i if point else int(task.task_id.split("-")[-1])
        seed = sampling_seed(cfg, batch, index, branch, recovery=point is not None)
        _, sample = pytrio_sampler(client, temp, tokenizer=tokenizer, seed=seed, meter=meter)
        return rollout(task, tokenizer, sample, point=point, **options), seed

    traces = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for (_, _, branch), (trace, seed) in zip(jobs, pool.map(run, jobs), strict=True):
            append(path, trace.record() | dict(batch=batch, branch=branch, sampling_seed=seed))
            traces.append(trace)
    return traces


def summarize(traces):
    n = len(traces)
    errors = [t for t in traces if any(not s.observation["ok"] for s in t.steps)]
    calls = sum(len(t.steps) for t in traces)
    repeats = sum(t.repeated_errors for t in traces)
    recovered = sum(t.success for t in errors)
    successes = sum(t.success for t in traces)
    metrics = {
        "episodes": n, "successes": successes, "success_rate": successes / n,
        "error_episodes": len(errors), "recovered": recovered,
        "error_recovery_rate": recovered / len(errors) if errors else None,
        "tool_calls": calls, "avg_tool_calls": calls / n, "repeated_errors": repeats,
        "repeated_error_rate": repeats / calls if calls else None,
        "mean_reward": sum(t.reward for t in traces) / n,
        "prefill_tokens": sum(s.start for t in traces for s in t.steps),
        "generated_tokens": sum(sum(t.mask) for t in traces),
    }
    if traces[0].progress is not None:
        states = [t.progress for t in traces]
        exempt = sum(s.exempt_repeats for s in states)
        metrics.update(
            requested_targets=sum(s.requested for s in states),
            correct_targets=sum(s.correct for s in states),
            verified_targets=sum(s.verified for s in states),
            protected_violations=sum(not s.protected_ok for s in states),
            missing_verification=sum(s.protected_ok and s.correct == s.requested > s.verified
                                     for s in states),
            faults_triggered=sum(s.faults_triggered for s in states),
            exempt_repeats=exempt, penalized_repeats=repeats - exempt,
        )
    return metrics


def log_metrics(out, metrics, step):
    append(out / "metrics.jsonl", metrics)
    swanlab.log({k: v for k, v in metrics.items() if isinstance(v, (float, int))}, step=step)

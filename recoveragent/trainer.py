"""On-policy GRPO with PyTRIO's clipped token-level PPO objective."""

from dataclasses import asdict
from itertools import batched
from pathlib import Path

import numpy as np
import pytrio as trio

from .advantages import group_advantages
from .experiment import Budget, append, collect, log_metrics, summarize
from .recovery import SEMANTIC_ERRORS, recovery_slots, select_points
from .rollout import Trajectory
from .schedule import training_batches


def build_datum(trace: Trajectory, advantage: float) -> trio.Datum:
    """Align each target with the preceding input. Context has zero PPO weight."""
    n = len(trace.tokens)
    if n < 2 or n != len(trace.logprobs) or n != len(trace.mask):
        raise ValueError("Invalid trajectory lengths")
    expected = np.zeros(n, dtype=np.int64)
    end = 0
    for step in trace.steps:
        if not end < step.start < step.end <= n:
            raise ValueError("Invalid assistant boundaries")
        expected[step.start:step.end] = 1
        end = step.end
    if not expected.any() or not np.array_equal(expected, trace.mask):
        raise ValueError("Mask does not match assistant spans")
    if trace.origin and trace.steps[0].start != trace.origin.prefix_length:
        raise ValueError("Recovery suffix does not start after its full prefix")
    lp = np.asarray(trace.logprobs, dtype=np.float32)
    if not np.isfinite(advantage) or not np.isfinite(lp).all() or (lp > 0).any():
        raise ValueError("Invalid advantage or logprobs")
    if np.any(lp[expected == 0]):
        raise ValueError("Context must not carry old policy logprobs")
    mask = expected[1:].astype(bool)
    return trio.Datum(
        model_input=trio.ModelInput.from_ints(trace.tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": np.where(mask, np.asarray(trace.tokens[1:], dtype=np.int64), 0),
            "logprobs": np.where(mask, lp[1:], np.float32(0)),
            "advantages": mask.astype(np.float32) * np.float32(advantage),
        },
    )


def collect_batch(sampler, selected, cfg, meter, path, batch):
    """Reserve slots first. Draw suffixes before any update, on the same sampler."""
    settings = cfg["training"]
    slots = recovery_slots(settings)
    count = len(selected) - slots
    normal = collect(sampler, selected[:count], cfg, meter, path, batch=batch,
                     group_size=settings["group_size"])
    points, candidates = select_points(normal, cfg, batch)
    missing = slots - len(points)
    if missing:
        normal.extend(collect(sampler, selected[count:count + missing], cfg, meter, path,
                              batch=batch, group_size=settings["group_size"]))
    recovered = []
    if points:
        recovered = collect(sampler, points, cfg, meter, path, batch=batch,
                            group_size=settings["recovery_group_size"])
    return normal, recovered, candidates


def recovery_metrics(normal, recovered, settings, candidates):
    slots = recovery_slots(settings)
    if not slots:
        return {}
    count = len(recovered) // settings["recovery_group_size"]
    metrics = {
        "recovery/eligible_prefixes": candidates, "recovery/groups": count,
        "recovery/fallback_groups": slots - count, "recovery/episodes": len(recovered),
        "recovery/prefix_tokens": sum(t.origin.prefix_length for t in recovered),
        "all/episodes": len(normal) + len(recovered),
        "all/generated_tokens": sum(sum(t.mask) for t in normal + recovered),
        "all/prefill_tokens": sum(s.start for t in normal + recovered for s in t.steps),
    }
    if recovered:
        metrics.update({f"recovery/{k}": v for k, v in summarize(recovered).items()})
    if "recovery_selection" in settings:
        parents = {(t.task.task_id, branch): t for group in batched(normal, settings["group_size"])
                   for branch, t in enumerate(group)}
        metrics["recovery/mixed_outcome_groups"] = 0
        if settings["recovery_selection"] == "semantic_first":
            metrics.update({"semantic/groups": 0, "semantic/successes": 0, "semantic/loss_tokens": 0})
        for source in ("failure", "success"):
            metrics[f"recovery/from_{source}_groups"] = 0
            metrics[f"recovery/from_{source}_loss_tokens"] = 0
        for group in batched(recovered, settings["recovery_group_size"]):
            first = group[0]
            parent = parents[first.task.task_id, first.origin.source_branch]
            source = "success" if parent.success else "failure"
            metrics[f"recovery/from_{source}_groups"] += 1
            tokens = sum(
                sum(t.mask) for t, adv in zip(group, group_advantages(group), strict=True) if adv)
            metrics[f"recovery/from_{source}_loss_tokens"] += tokens
            if first.origin.error in SEMANTIC_ERRORS:
                metrics["semantic/groups"] += 1
                metrics["semantic/successes"] += sum(t.success for t in group)
                metrics["semantic/loss_tokens"] += tokens
            metrics["recovery/mixed_outcome_groups"] += int(0 < sum(t.success for t in group) < len(group))
    return metrics


def update(trainer, traces, config, meter, out, batch, *, recovered=()):
    datums, loss_tokens, flat = [], 0, 0
    recovery_loss_tokens = recovery_active = recovery_flat = 0
    if any(t.origin for t in traces) or any(not t.origin for t in recovered):
        raise ValueError("Expected separate normal and recovery trajectories")
    groups = list(batched(traces, config["group_size"]))
    if recovered:
        groups.extend(batched(recovered, config["recovery_group_size"]))
    for group in groups:
        origin = group[0].origin
        if len(group) != config["recovery_group_size" if origin else "group_size"]:
            raise ValueError("Incomplete group")
        advantages = group_advantages(group)
        entry = dict(batch=batch, task=group[0].task.task_id,
                     rewards=[t.reward for t in group], advantages=advantages)
        if origin:
            entry["origin"] = asdict(origin)
            recovery_flat += int(not any(advantages))
        append(out / "groups.jsonl", entry)
        flat += int(not any(advantages))
        for trace, adv in zip(group, advantages, strict=True):
            if adv:
                datums.append(build_datum(trace, adv))
                loss_tokens += sum(trace.mask)
                if origin:
                    recovery_active += 1
                    recovery_loss_tokens += sum(trace.mask)

    tokens = sum(len(d.model_input.to_ints()) for d in datums)
    stats = dict(degenerate_groups=flat, training_tokens=tokens, loss_tokens=loss_tokens,
                 trained_trajectories=len(datums))
    if config.get("recovery_enabled"):
        stats.update({"recovery/degenerate_groups": recovery_flat,
                      "recovery/trained_trajectories": recovery_active,
                      "recovery/loss_tokens": recovery_loss_tokens})
    if not datums:
        return stats
    clip = config["ppo_clip"]
    meter.charge(train=tokens)
    result = trainer.forward_backward(
        datums, loss_fn="ppo", auto_shift=False,
        loss_fn_config={"clip_low_threshold": 1 - clip, "clip_high_threshold": 1 + clip},
    ).result()
    if not all(np.isfinite(v) for v in result.metrics.values()):
        raise ValueError("Non-finite PPO metrics, refusing optimizer step")
    opt = trainer.optim_step(trio.AdamParams(learning_rate=config["learning_rate"])).result()
    stats.update({f"ppo/{k}": v for k, v in result.metrics.items()})
    stats.update({f"optim/{k}": v for k, v in opt.metrics.items()})
    return stats


def probe(trainer, ids: list[int], meter: Budget):
    """Forward-only scores on the exact same token sequence before/after/reload."""
    datum = trio.Datum(model_input=trio.ModelInput.from_ints(ids[:-1]),
                       loss_fn_inputs={"target_tokens": ids[1:], "weights": [1.] * (len(ids) - 1)})
    meter.charge(train=len(ids) - 1)
    response = trainer.forward([datum], loss_fn="cross_entropy").result()
    scores = np.asarray(response.loss_fn_outputs[0]["logprobs"].data)
    if len(scores) != len(ids) - 1 or not np.isfinite(scores).all():
        raise ValueError("Invalid probe logprobs")
    return scores


def train(service, cfg, out: Path, meter: Budget, *, resume=None):
    settings = cfg["training"]
    seed = cfg["seed"]
    size = settings["groups_per_batch"]
    steps = settings["steps"]
    group_size = settings["group_size"]
    if min(size, steps) < 1 or group_size < 2 or not 0 < settings["ppo_clip"] < 1:
        raise ValueError("Invalid training configuration")
    slots = recovery_slots(settings)
    updates = 0
    recovery_updates = 0
    probe_ids = None
    if resume is None:
        batches = training_batches(cfg)
        trainer = service.create_lora_training_client(
            base_model=cfg["model"], rank=settings["lora_rank"], seed=seed,
            display_name=out.name, description=f"OrderEnv GRPO, {slots}/{size} recovery groups per batch")
    else:
        batches = training_batches(cfg, resume["extra_batches"])[resume["batches"]:]
        updates = resume["updates"]
        recovery_updates = resume["recovery_updates"]
        probe_ids = resume["ids"]
        initial = np.asarray(resume["initial"])
        trainer = service.create_training_client_from_state_with_optimizer(
            path=resume["state"], display_name=out.name, description="OrderEnv GRPO continuation")
        previous = probe(trainer, probe_ids, meter)
        if not np.allclose(previous, resume["previous"], atol=1e-5, rtol=1e-5):
            raise RuntimeError("Restored policy differs from the saved checkpoint")
        append(out / "probes.jsonl", dict(step=updates, resumed=True, logprobs=previous.tolist()))
    sampler = trainer.save_weights_and_get_sampling_client()
    for batch, selected in batches:
        traces, recovered, candidates = collect_batch(
            sampler, selected, cfg, meter, out / "rollouts.jsonl", batch)
        if probe_ids is None:
            probe_ids = traces[0].tokens
            previous = initial = probe(trainer, probe_ids, meter)
            append(out / "probes.jsonl", dict(step=0, ids=probe_ids, logprobs=initial.tolist()))
        stats = update(trainer, traces, settings, meter, out, batch, recovered=recovered)
        stats.update(recovery_metrics(traces, recovered, settings, candidates))
        if stats["trained_trajectories"]:
            updates += 1
            recovery_updates += int(stats.get("recovery/loss_tokens", 0) > 0)
            current = probe(trainer, probe_ids, meter)
            stats["probe_max_delta"] = float(np.max(np.abs(current - previous)))
            append(out / "probes.jsonl", dict(step=updates, logprobs=current.tolist()))
            previous = current
            if updates < steps:
                sampler = trainer.save_weights_and_get_sampling_client()
        metrics = summarize(traces) | stats | dict(batch=batch, updates=updates, estimated_cny=meter.cny)
        log_metrics(out, metrics, batch)
        print(metrics, flush=True)
        if updates == steps:
            break
    if not updates:
        raise RuntimeError("No informative groups. No optimizer step was submitted.")

    name = f"step-{updates}"
    state = trainer.save_state(name=f"{name}-state").result()
    append(out / "checkpoints.jsonl", dict(step=updates, state=state.path, bytes=state.size))
    weights = trainer.save_weights_for_sampler(name=f"{name}-sampler").result()
    append(out / "checkpoints.jsonl", dict(step=updates, sampler=weights.path))
    restored = service.create_training_client_from_state_with_optimizer(
        path=state.path, display_name=out.name + "-reload", description="Forward-only reload check")
    reloaded = probe(restored, probe_ids, meter)
    delta = float(np.max(np.abs(previous - initial)))
    reload_delta = float(np.max(np.abs(previous - reloaded)))
    append(out / "probes.jsonl", dict(step=updates, reloaded=True, logprobs=reloaded.tolist()))
    check = dict(updates=updates, initial_final_max_delta=delta,
                 reload_max_delta=reload_delta, estimated_cny=meter.cny)
    if slots:
        check["updates_with_recovery"] = recovery_updates
        if not recovery_updates:
            print("WARNING: no nonzero recovery advantages, only normal trajectories trained.")
    append(out / "verification.jsonl", check)
    print(check, flush=True)
    if delta == 0 or not np.allclose(previous, reloaded, atol=1e-5, rtol=1e-5):
        raise RuntimeError("Check policy change and checkpoint probe")
    if updates != steps:
        raise RuntimeError(f"Only {updates}/{steps} updates. Checkpoint saved. See scripts.resume.")

"""Shared deterministic schedule and seed allocation for live training and offline replay."""

from itertools import batched
from random import Random

from .challenge import case_seed
from .recovery import recovery_slots
from .tasks import training_tasks


def sampling_seed(cfg, batch, index, branch, recovery=False):
    """Disjoint ranges for ordinary task IDs and recovery slots, including later turns."""
    turns = max(10, cfg["rollout"]["max_tool_calls"])
    if cfg.get("suite") == "challenge":
        if batch or branch or recovery:
            raise ValueError("The challenge uses one evaluation trajectory per variant")
        return case_seed(cfg, index)
    train = cfg["training"]
    stride = max(1000, turns * max(train["group_size"], train["recovery_group_size"]))
    width = max(500, train["groups_per_batch"], *cfg["tasks"].values())
    slot = (2 * batch + int(recovery)) * width + index
    return cfg["seed"] + slot * stride + branch * turns


def training_batches(cfg, extra_batches=0):
    """Plan the ordinary task slots, including possible fallback and extra batches."""
    settings = cfg["training"]
    size = settings["groups_per_batch"]
    seed = cfg["seed"]
    tasks = training_tasks(cfg)
    if len(tasks) < size:
        raise ValueError("Insufficient training tasks")
    if cfg.get("suite") == "phase5" and len(tasks) % size:
        raise ValueError("Phase 5 training tasks must fill complete batches")
    blocks = [b for b in batched(tasks, size) if len(b) == size]
    Random(seed).shuffle(blocks)
    offset = settings.get("batch_offset", 0)
    if not 0 <= offset < len(blocks):
        raise ValueError("Batch offset is outside the training split")
    if settings["max_empty_batches"] < 0 or extra_batches < 0:
        raise ValueError("Extra batch count must be non-negative")
    slots = recovery_slots(settings)
    plan = []
    attempts = settings["steps"] + settings["max_empty_batches"] + extra_batches
    for batch in range(offset + 1, offset + attempts + 1):
        block = blocks[(batch - 1) % len(blocks)]
        # Rotate which fault type yields its slot, keeping the baseline block order.
        shift = (batch - 1) % size if slots else 0
        plan.append((batch, block[shift:] + block[:shift]))
    return plan

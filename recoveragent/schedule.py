"""Shared deterministic schedule and seed allocation for live training and offline replay."""

from itertools import batched
from random import Random

from .challenge import case_seed
from .recovery import recovery_slots
from .tasks import training_tasks


ARMS = {
    "grpo": {"recovery_enabled": False, "min_spare_calls": 0},
    "recovery": {"recovery_enabled": True, "min_spare_calls": 0},
    "margin": {"recovery_enabled": True, "min_spare_calls": 1},
}
PILOT_ARMS = {
    "recovery": {"recovery_selection": "failed_first"},
    "semantic": {"recovery_selection": "semantic_first"},
}


def arm_config(cfg, arm):
    arms = PILOT_ARMS if cfg.get("suite") == "phase7" else ARMS
    return cfg | {"training": cfg["training"] | arms[arm]}


def formal_blocks(tasks, seed):
    """Rotate through every reserved skill × fault pair once per 16 batches."""
    if len(tasks) % 64:
        raise ValueError("Formal training requires whole 64-customer blocks")
    blocks = list(batched(tasks, 4))
    # A block at offset b has chain (b - skill) mod 4. Stratify before shuffling.
    rng = Random(seed)
    buckets = [blocks[i::4] for i in range(4)]
    for bucket in buckets:
        rng.shuffle(bucket)
    order = []
    for i in range(len(blocks)):
        skill = i % 4
        chain = (skill + i // 4) % 4
        block = buckets[(skill + chain) % 4].pop()
        # Put the potential replacement last, even in the all-ordinary control.
        order.append(block[skill + 1:] + block[:skill + 1])
    return order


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
    formal = cfg.get("suite") == "phase6"
    pilot = cfg.get("suite") == "phase7"
    if formal:
        if size != 4:
            raise ValueError("Phase 6 expects four groups per batch")
        blocks = formal_blocks(tasks, seed)
    else:
        blocks = [b for b in batched(tasks, size) if len(b) == size]
        if not pilot:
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
        shift = (batch - 1) % size if slots and not (formal or pilot) else 0
        plan.append((batch, block[shift:] + block[:shift]))
    return plan

"""Select current-batch failures without passing old policy scores to the branches."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import batched
from random import Random
from typing import TYPE_CHECKING

from .environment import Snapshot
from .protocol import SCHEMAS

if TYPE_CHECKING:
    from .rollout import Trajectory


@dataclass(frozen=True)
class Origin:
    """Identify the parent within the same batch and task."""

    source_branch: int  # zero-based
    error_turn: int  # one-based, counts attempts already spent
    error: str
    prefix_length: int


@dataclass(frozen=True)
class RecoveryPoint:
    origin: Origin
    snapshot: Snapshot
    prefix: tuple[int, ...]


def recovery_slots(settings: dict) -> int:
    """A fixed fraction of group slots, not additional groups on top of the batch."""
    if not settings.get("recovery_enabled"):
        return 0
    total = settings["groups_per_batch"]
    slots = total * settings["recovery_sampling_ratio"]
    if not 0 < slots < total or not float(slots).is_integer():
        raise ValueError("Recovery ratio must reserve a whole number of groups and leave normal groups")
    if settings["recovery_group_size"] < 2:
        raise ValueError("A recovery group needs at least two branches")
    return int(slots)


def _min_writes(state: Snapshot) -> int:
    """Lower bound only. No actions or ground-truth hints are passed to the model."""
    task = state.task
    expected = {o.order_id: o.address for o in task.orders}
    expected[task.target_id] = task.destination
    wrong = {o.order_id for o in state.orders if o.address != expected[o.order_id]}
    pending = task.target_id in wrong and state.pending_fault in {"temporary", "conflict"}
    return len(wrong) + int(pending)


def first_error(trace: Trajectory, branch: int, max_tool_calls: int) -> RecoveryPoint | None:
    """Keep the first viable tool error, without copying any future action or score."""
    if not trace.task.task_id.startswith("train-") or trace.origin is not None or trace.success:
        return None
    for turn, step in enumerate(trace.steps[:-1], start=1):
        state = step.error_snapshot
        if (state is None or step.observation["ok"] or step.call is None
                or step.call.name not in SCHEMAS):
            continue
        if state.task != trace.task:
            raise ValueError("Snapshot belongs to a different task")
        if not 0 < _min_writes(state) <= max_tool_calls - turn:
            continue
        # This is the exact next prompt including the error observation and assistant header.
        end = trace.steps[turn].start
        if not step.end < end < len(trace.tokens):
            raise ValueError("Missing post-error prompt")
        origin = Origin(branch, turn, step.observation["error"], end)
        return RecoveryPoint(origin, state, tuple(trace.tokens[:end]))
    return None


def select_points(traces: list[Trajectory], cfg: dict, batch: int) -> tuple[list[RecoveryPoint], int]:
    settings = cfg["training"]
    slots = recovery_slots(settings)
    if not slots:
        return [], 0
    candidates = {}
    for group in batched(traces, settings["group_size"]):
        for branch, trace in enumerate(group):
            point = first_error(trace, branch, cfg["rollout"]["max_tool_calls"])
            if point is not None:
                candidates.setdefault((trace.task.task_id, point.prefix), point)
    rng = Random(f"{cfg['seed']}/recovery/{batch}")
    pool = list(candidates.values())
    if settings.get("prefer_no_pending_fault"):
        # Fixed priority, random ties. The policy never sees the injection schedule.
        rng.shuffle(pool)
        pool.sort(key=lambda p: p.snapshot.pending_fault != "none")
        return pool[:slots], len(pool)
    return rng.sample(pool, min(slots, len(pool))), len(pool)

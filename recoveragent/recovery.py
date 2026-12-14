"""Select current-batch error prefixes without leaking future actions into branches."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import batched
from random import Random
from typing import TYPE_CHECKING

from .environment import OrderEnv, Snapshot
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
    margin = settings.get("min_spare_calls", 0)
    if type(margin) is not int or margin < 0:
        raise ValueError("min_spare_calls must be a nonnegative integer")
    if not settings.get("recovery_enabled"):
        return 0
    total = settings["groups_per_batch"]
    slots = total * settings["recovery_sampling_ratio"]
    if not 0 < slots < total or not float(slots).is_integer():
        raise ValueError("Recovery ratio must reserve a whole number of groups and leave normal groups")
    if settings["recovery_group_size"] < 2:
        raise ValueError("A recovery group needs at least two branches")
    return int(slots)


def first_error(trace: Trajectory, branch: int, max_tool_calls: int, *,
                allow_success=False, min_spare_calls=0) -> RecoveryPoint | None:
    """Keep the first viable tool error, without copying any future action or score."""
    if (not trace.task.task_id.startswith("train-") or trace.origin is not None
            or (trace.success and not allow_success)):
        return None
    for turn, step in enumerate(trace.steps[:-1], start=1):
        state = step.error_snapshot
        if (state is None or step.observation["ok"] or step.call is None
                or step.call.name not in SCHEMAS):
            continue
        if state.task != trace.task:
            raise ValueError("Snapshot belongs to a different task")
        # A margin leaves room to read back a version instead of having to guess.
        if not 0 < OrderEnv.restore(state).min_remaining_calls() <= max_tool_calls - turn - min_spare_calls:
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
    selection = settings.get("recovery_selection", "failed_only")
    if selection not in {"failed_only", "failed_first"}:
        raise ValueError("Unknown recovery selection strategy")
    failed, successful = {}, {}
    for group in batched(traces, settings["group_size"]):
        for branch, trace in enumerate(group):
            point = first_error(trace, branch, cfg["rollout"]["max_tool_calls"],
                                allow_success=selection == "failed_first",
                                min_spare_calls=settings.get("min_spare_calls", 0))
            if point is not None:
                pool = successful if trace.success else failed
                pool.setdefault((trace.task.task_id, point.prefix), point)
    # A shared prefix can have both outcomes. Keep its failed parent even if seen second.
    for key in failed:
        successful.pop(key, None)
    rng = Random(f"{cfg['seed']}/recovery/{batch}")
    chosen = []
    for tier in (failed, successful):
        if len(chosen) == slots:
            break
        pool = list(tier.values())
        take = min(slots - len(chosen), len(pool))
        if settings.get("prefer_no_pending_fault"):
            rng.shuffle(pool)
            pool.sort(key=lambda p: OrderEnv.restore(p.snapshot).fault_count > 0)
            chosen.extend(pool[:take])
        else:
            chosen.extend(rng.sample(pool, take))
    return chosen, len(failed) + len(successful)

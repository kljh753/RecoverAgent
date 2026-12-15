"""Select current-batch error prefixes without leaking future actions into branches."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import batched
from random import Random
from typing import TYPE_CHECKING

from .environment import OrderEnv, Snapshot
from .protocol import SCHEMAS, Call

if TYPE_CHECKING:
    from .rollout import Trajectory


SEMANTIC_ERRORS = ("side_write", "wrong_address", "wrong_match")


@dataclass(frozen=True)
class Origin:
    """Identify the parent within the same batch and task."""

    source_branch: int  # zero-based
    error_turn: int  # one-based index of the triggering action in the ordinary parent
    error: str
    prefix_length: int

    @property
    def consumed_calls(self):
        # A semantic branch resamples the decision itself. A tool branch keeps its feedback.
        return self.error_turn - int(self.error in SEMANTIC_ERRORS)


@dataclass(frozen=True)
class RecoveryPoint:
    origin: Origin
    snapshot: Snapshot
    prefix: tuple[int, ...]


def semantic_error(env: OrderEnv, call: Call | None, observation: dict) -> str | None:
    """Inspect a successful tool response against the simulator goal, after execution."""
    if not env.task.strict or not observation["ok"] or call is None:
        return None
    key = call.arguments.get("order_id")
    if call.name == "update_order":
        if key not in env.targets:
            return "side_write"
        if env.orders[key].address != env.targets[key]:
            return "wrong_address"
    if (call.name == "verify_order" and observation["matches"] and key in env.targets
            and env.orders[key].address != env.targets[key]):
        return "wrong_match"
    return None


def first_semantic_error(task, calls, max_tool_calls, *, min_spare_calls=0):
    """Replay only as far as the first risky decision, preserving the state before it."""
    if not task.strict or not task.task_id.startswith("train-"):
        return None
    env = OrderEnv(task)
    for turn, call in enumerate(calls, 1):
        if call is None:  # Malformed assistant text costs a turn but cannot change an order.
            continue
        before = env.snapshot() if call.name in ("update_order", "verify_order") else None
        reason = semantic_error(env, call, env.execute(call))
        if reason:
            minimum = OrderEnv.restore(before).min_remaining_calls()
            if 0 < minimum <= max_tool_calls - (turn - 1) - min_spare_calls:
                return turn, reason, before
            return None
    return None


def semantic_point(trace: Trajectory, branch: int, max_tool_calls: int, *, min_spare_calls=0):
    if trace.success or trace.origin is not None:
        return None
    event = first_semantic_error(trace.task, (s.call for s in trace.steps), max_tool_calls,
                                 min_spare_calls=min_spare_calls)
    if event is None:
        return None
    turn, reason, before = event
    step = trace.steps[turn - 1]
    if not step.observation["ok"] or not 0 < step.start < step.end <= len(trace.tokens):
        raise ValueError("Invalid pre-action boundary")
    origin = Origin(branch, turn, reason, step.start)
    return RecoveryPoint(origin, before, tuple(trace.tokens[:step.start]))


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
    if selection not in {"failed_only", "failed_first", "semantic_first"}:
        raise ValueError("Unknown recovery selection strategy")
    semantic, failed, successful = {}, {}, {}
    limit = cfg["rollout"]["max_tool_calls"]
    spare = settings.get("min_spare_calls", 0)
    for group in batched(traces, settings["group_size"]):
        for branch, trace in enumerate(group):
            if selection == "semantic_first":
                point = semantic_point(trace, branch, limit, min_spare_calls=spare)
                if point is not None:
                    semantic.setdefault((trace.task.task_id, point.prefix), point)
                    continue
            point = first_error(trace, branch, limit, allow_success=selection != "failed_only",
                                min_spare_calls=spare)
            if point is not None:
                pool = successful if trace.success else failed
                pool.setdefault((trace.task.task_id, point.prefix), point)
    # A shared prefix can have both outcomes. Keep its failed parent even if seen second.
    for key in semantic:
        failed.pop(key, None)
        successful.pop(key, None)
    for key in failed:
        successful.pop(key, None)
    rng = Random(f"{cfg['seed']}/recovery/{batch}")
    chosen = []
    for tier in (semantic, failed, successful):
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
    return chosen, len(semantic) + len(failed) + len(successful)

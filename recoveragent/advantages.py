"""Group-relative outcome advantages following the ALFWorld reference."""

from math import isfinite
from statistics import fmean

from .rollout import Trajectory


def group_advantages(group: list[Trajectory]) -> list[float]:
    if len(group) < 2 or any(t.task != group[0].task or not t.steps for t in group):
        raise ValueError("GRPO requires at least two trajectories of the same task")
    if any(t.origin != group[0].origin for t in group):
        raise ValueError("Different recovery origins cannot share advantages")
    prompt = group[0].tokens[:group[0].steps[0].start]
    if any(t.tokens[:t.steps[0].start] != prompt for t in group):
        raise ValueError("A group must share the initial prompt")
    rewards = [t.reward for t in group]
    if not all(map(isfinite, rewards)):
        raise ValueError("Non-finite reward")
    mean = fmean(rewards)
    return [r - mean if abs(r - mean) > 1e-12 else 0.0 for r in rewards]

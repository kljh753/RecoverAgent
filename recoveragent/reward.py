"""Terminal state and segment-local process costs. Earlier protocols keep the MVP scale."""

from dataclasses import dataclass

from .hard_tasks import HardTask


@dataclass(frozen=True)
class Progress:
    requested: int
    correct: int
    verified: int
    protected_ok: bool
    faults_triggered: int
    exempt_repeats: int


def progress(env, initial_faults: int, exempt_repeats: int) -> Progress | None:
    if not isinstance(env.task, HardTask):
        return None
    return Progress(len(env.targets), env.correct_targets, len(env.verified), env.protected_ok,
                    initial_faults - env.fault_count, exempt_repeats)


def reward(success: bool, repeated_errors: int, tool_calls: int,
           state: Progress | None = None) -> float:
    if state is None:
        return float(success) - 0.05 * repeated_errors - 0.01 * tool_calls
    if not 0 <= state.exempt_repeats <= repeated_errors:
        raise ValueError("Invalid repeat exemption count")
    # Preserve the ordering: verified success > safe partial work > any side write.
    terminal = 1.0 if success else 0.30 * state.verified / state.requested
    if not state.protected_ok:
        terminal = -0.50
    cost = 0.05 * (repeated_errors - state.exempt_repeats) + 0.01 * tool_calls
    return terminal - min(0.30, cost)

"""Append sampled tokens verbatim. Only the policy chooses the next action."""

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Callable

from .environment import OrderEnv, Snapshot
from .protocol import STRICT_SYSTEM, SYSTEM, Call, error, parse_call
from .recovery import SEMANTIC_ERRORS, Origin, RecoveryPoint
from .reward import Progress, progress, reward
from .tasks import Task


@dataclass(frozen=True)
class Generation:
    tokens: list[int]
    logprobs: list[float]
    stop_reason: str


@dataclass
class Step:
    start: int  # [start, end) selects the raw assistant span in the flat trace.
    end: int
    text: str
    stop_reason: str
    call: Call | None
    observation: dict
    repeated: bool
    error_snapshot: Snapshot | None


@dataclass
class Trajectory:
    task: Task
    tokens: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    mask: list[int] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    termination: str = "max_tool_calls"
    success: bool = False
    final_orders: tuple = ()
    origin: Origin | None = None
    progress: Progress | None = None

    def append_context(self, ids: list[int]) -> None:
        self.tokens.extend(ids)
        self.logprobs.extend([0.0] * len(ids))
        self.mask.extend([0] * len(ids))

    @property
    def repeated_errors(self) -> int:
        return sum(step.repeated for step in self.steps)

    @property
    def reward(self) -> float:
        return reward(self.success, self.repeated_errors, len(self.steps), self.progress)

    def record(self) -> dict:
        row = asdict(self)
        if self.origin is None:
            row.pop("origin")  # Preserve the Phase 2 format for normal trajectories.
        if self.progress is None:
            row.pop("progress")
        return row | dict(reward=self.reward, tool_calls=len(self.steps),
                          repeated_errors=self.repeated_errors,
                          generated_tokens=sum(self.mask),
                          prefill_tokens=sum(s.start for s in self.steps))


def _encode(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def execute_action(env: OrderEnv, action: str, failures: set) -> tuple[Call | None, dict, bool]:
    """Use the same parser and repeat accounting for live actions and text replays."""
    try:
        call = parse_call(action)
    except ValueError as exc:
        call = None
        obs = error("invalid_format", str(exc))
    else:
        obs = env.execute(call)
    if obs["ok"]:
        return call, obs, False
    key = (obs["error"], json.dumps(asdict(call), sort_keys=True) if call else action.strip())
    repeated = key in failures
    failures.add(key)
    return call, obs, repeated


def _feedback_tokens(tokenizer, initial: list, observation: dict, thinking: bool,
                     completion: list[int]) -> list[int]:
    # Adapted from Datawhale ALFWorld build_next_prompt (see THIRD_PARTY.md).
    # Use a placeholder to isolate just the template suffix, never re-encode actions.
    marker = "__END_OF_ASSISTANT_93aa__"
    content = json.dumps(observation, ensure_ascii=True).replace("<", r"\u003c")
    rendered = tokenizer.apply_chat_template(
        [*initial, {"role": "assistant", "content": marker}, {"role": "tool", "content": content}],
        tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
    )
    head, sep, tail = rendered.partition(marker)
    if not head or not sep or not tail.startswith(tokenizer.eos_token) or content not in tail:
        raise ValueError("Unsupported chat template: check assistant and tool boundaries")
    if completion[-1] == tokenizer.eos_token_id:
        tail = tail[len(tokenizer.eos_token):]
    return _encode(tokenizer, tail)


def rollout(task: Task, tokenizer, sample: Callable[[list[int], int], Generation], *,
            max_tool_calls: int, max_assistant_tokens: int, max_sequence_tokens: int,
            enable_thinking: bool = False, point: RecoveryPoint | None = None) -> Trajectory:
    if min(max_tool_calls, max_assistant_tokens, max_sequence_tokens) < 1:
        raise ValueError("Rollout budgets must be positive")
    trace = Trajectory(task)
    initial = [{"role": "system", "content": STRICT_SYSTEM if task.strict else SYSTEM},
               {"role": "user", "content": task.instruction}]
    if point is None:
        env = OrderEnv(task)
        prompt = tokenizer.apply_chat_template(initial, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=enable_thinking)
        trace.append_context(_encode(tokenizer, prompt))
    else:
        if (point.snapshot.task != task or not point.prefix or len(point.prefix) != point.origin.prefix_length
                or point.origin.error_turn < 1 or point.origin.consumed_calls >= max_tool_calls
                or (point.origin.error in SEMANTIC_ERRORS and not (task.strict and task.task_id.startswith("train-")))):
            raise ValueError("Invalid recovery point for this task or step budget")
        # Every sibling restores its own environment. Even prior assistant tokens are context.
        env = OrderEnv.restore(point.snapshot)
        trace.origin = point.origin
        trace.append_context(list(point.prefix))
        max_tool_calls -= point.origin.consumed_calls
    if not trace.tokens or len(trace.tokens) >= max_sequence_tokens:
        raise ValueError("Initial prompt does not fit the context budget")

    failures = set()  # Charge repetitions only within the newly generated segment.
    initial_faults, exempt = env.fault_count, 0
    for turn in range(max_tool_calls):
        start = len(trace.tokens)
        budget = min(max_assistant_tokens, max_sequence_tokens - start)
        output = sample(trace.tokens.copy(), budget)
        ids, scores = output.tokens, output.logprobs
        if (not 0 < len(ids) <= budget or len(ids) != len(scores)
                or any(type(t) is not int or t < 0 for t in ids)
                or not all(math.isfinite(p) and p <= 0 for p in scores)):
            raise ValueError("Invalid sampled tokens or logprobs")
        trace.tokens.extend(ids)
        trace.logprobs.extend(scores)
        trace.mask.extend([1] * len(ids))
        # Never execute a separate text field that could disagree with sampled IDs.
        body = ids[:-1] if ids[-1] == tokenizer.eos_token_id else ids
        text = tokenizer.decode(body, skip_special_tokens=False)
        action = text.rsplit("</think>", 1)[-1] if enable_thinking else text
        before = env.fault_count
        call, obs, repeated = execute_action(env, action, failures)
        exempt += int(repeated and env.fault_count < before)
        snapshot = None if obs["ok"] else env.snapshot()
        trace.steps.append(Step(start, len(trace.tokens), text, output.stop_reason,
                                call, obs, repeated, snapshot))
        if env.finished(obs):
            trace.termination = "verified"
            break
        if turn + 1 == max_tool_calls:
            break
        feedback = _feedback_tokens(tokenizer, initial, obs, enable_thinking, ids)
        if len(trace.tokens) + len(feedback) >= max_sequence_tokens:
            trace.termination = "context_limit"
            break
        trace.append_context(feedback)

    trace.success = env.success
    trace.progress = progress(env, initial_faults, exempt)
    trace.final_orders = tuple(env.orders.values())
    return trace

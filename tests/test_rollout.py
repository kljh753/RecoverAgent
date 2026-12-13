import json
from concurrent.futures import Future
from unittest.mock import Mock

import pytrio as trio
import pytest

from recoveragent.environment import OrderEnv
from recoveragent.protocol import Call
from recoveragent.rollout import Generation, rollout
from recoveragent.sampling import pytrio_sampler
from recoveragent.tasks import make_tasks


class CharTokenizer:
    eos_token = "~"
    eos_token_id = ord("~")

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def decode(self, ids, *, skip_special_tokens=False):
        return "".join(map(chr, ids))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt
        return "".join(m["role"] + ":" + m["content"] + "~" for m in messages) + "assistant:"


TASK = make_tasks("demo", 1)[0]
LIMITS = dict(max_tool_calls=6, max_assistant_tokens=256, max_sequence_tokens=8192)


def command(name, **args):
    return json.dumps({"name": name, "arguments": args})


def run_fixture(actions, task=TASK, tokenizer=None, **limits):
    tokenizer = tokenizer or CharTokenizer()
    prompts = []

    def sample(prompt, budget):
        text = actions[len(prompts)]
        prompts.append(prompt)
        ids = list(tokenizer.encode(text, add_special_tokens=False))
        return Generation(ids, [-0.25] * len(ids), "stop")

    trace = rollout(task, tokenizer, sample, **(LIMITS | limits))
    for prompt, step in zip(prompts, trace.steps, strict=True):
        assert prompt == trace.tokens[:step.start]
    return trace


def test_recovery_trace():
    order = next(o for o in TASK.orders if o.order_id == TASK.target_id)
    key = {"order_id": order.order_id}
    args = key | {"address": TASK.destination}
    env = OrderEnv(TASK)
    env.execute(Call("update_order", args | {"version": order.version}))
    latest = env.orders[order.order_id].version
    trace = run_fixture([
        command("search_order", customer=order.customer) + "~",
        command("get_order", **key),
        command("update_order", **args, version=order.version),
        command("get_order", **key),
        command("update_order", **args, version=latest),
        command("verify_order", **args),
    ])
    assert trace.success and trace.termination == "verified"
    assert trace.reward == pytest.approx(0.94)
    assert trace.steps[2].observation["error"] == "version_conflict"
    assert trace.steps[2].error_snapshot == env.snapshot()
    assert all(s.error_snapshot is None for s in trace.steps if s.observation["ok"])
    assert len(trace.tokens) == len(trace.logprobs) == len(trace.mask)
    prev = 0
    for step in trace.steps:
        assert prev < step.start < step.end
        assert set(trace.mask[prev:step.start]) == {0}
        assert set(trace.logprobs[prev:step.start]) == {0.0}
        assert set(trace.mask[step.start:step.end]) == {1}
        assert set(trace.logprobs[step.start:step.end]) == {-0.25}
        prev = step.end
    text = CharTokenizer().decode(trace.tokens)
    assert "~~" not in text and "version_conflict" in text
    assert json.loads(json.dumps(trace.record()))["generated_tokens"] == sum(trace.mask)


def test_claim_cannot_win_and_bad_turns_consume_budget():
    trace = run_fixture(["Done!", "Done!", command("bogus")], max_tool_calls=3)
    assert trace.termination == "max_tool_calls" and not trace.success
    assert trace.repeated_errors == 1 and trace.reward == pytest.approx(-0.08)


def test_repeated_failure_key_is_canonical_and_successful_retry_is_free_of_repeat_penalty():
    task = make_tasks("demo", 2)[1]
    order = next(o for o in task.orders if o.order_id == task.target_id)
    args = dict(order_id=order.order_id, address=task.destination, version=order.version)
    action = command("update_order", **args)
    bad = command("update_order", **(args | {"version": 0}))
    trace = run_fixture([bad, json.dumps(json.loads(bad), sort_keys=True), action, action],
                        task, max_tool_calls=4)
    assert trace.success and trace.termination == "max_tool_calls"
    assert [s.repeated for s in trace.steps] == [False, True, False, False]
    assert trace.reward == pytest.approx(0.91)


def test_verify_wrong_order_does_not_award_success():
    order = TASK.orders[0]
    trace = run_fixture([command("verify_order", order_id=order.order_id, address=order.address)])
    assert not trace.success and trace.reward < 0


@pytest.mark.parametrize("output", [
    Generation([], [], "stop"), Generation([1], [], "length"),
    Generation([1], [float("nan")], "stop"), Generation([1], [0.1], "stop"),
    Generation([1] * 257, [-0.1] * 257, "length"),
])
def test_invalid_generation(output):
    with pytest.raises(ValueError, match="sampled"):
        rollout(TASK, CharTokenizer(), lambda *_: output, **LIMITS)


def test_context_limit():
    n = run_fixture(["x"], max_tool_calls=1).steps[0].start
    trace = run_fixture(["x"], max_sequence_tokens=n + 1)
    assert trace.termination == "context_limit" and len(trace.tokens) == n + 1
    with pytest.raises(ValueError, match="prompt"):
        run_fixture([], max_sequence_tokens=n)


def test_sdk_contract_without_network():
    client = Mock(spec=trio.SamplingClient)
    client.get_tokenizer.return_value = CharTokenizer()
    response = trio.types.SampleResponse(input_tokens=2, output_tokens=1, sequences=[
        dict(stop_reason="stop", tokens=[77], logprobs=[-0.25], text="different text")
    ])
    future = Future()
    future.set_result(response)
    client.sample.return_value = future
    _, sample = pytrio_sampler(client, 0.8)
    assert sample([2, 3], 100) == Generation([77], [-0.25], "stop")
    args = client.sample.call_args.kwargs
    assert args["prompt"].to_ints() == [2, 3]
    assert isinstance(args["sampling_params"], trio.SamplingParams)
    assert args["sampling_params"].max_tokens == 100
    with pytest.raises(ValueError, match="prompt length"):
        sample([3], 100)

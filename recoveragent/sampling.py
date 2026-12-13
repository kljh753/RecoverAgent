"""PyTRIO inference only. No training client is created here."""

import pytrio as trio

from .rollout import Generation


def pytrio_sampler(client: trio.SamplingClient, temperature: float, *, tokenizer=None,
                   seed: int | None = None, meter=None):
    tokenizer = tokenizer if tokenizer is not None else client.get_tokenizer()
    turn = 0

    def sample(prompt: list[int], budget: int) -> Generation:
        nonlocal turn
        params = trio.SamplingParams(max_tokens=budget, temperature=temperature,
                                     seed=None if seed is None else seed + turn,
                                     stop=[tokenizer.eos_token])
        turn += 1
        if meter:
            meter.charge(prefill=len(prompt), generated=budget)
        result = client.sample(prompt=trio.ModelInput.from_ints(prompt), num_samples=1,
                               sampling_params=params).result()
        if result.input_tokens != len(prompt) or len(result.sequences) != 1:
            raise ValueError("Unexpected PyTRIO prompt length or sample count")
        sequence = result.sequences[0]
        if meter and len(sequence.tokens) <= budget:
            meter.charge(generated=len(sequence.tokens) - budget)
        return Generation(sequence.tokens, sequence.logprobs, sequence.stop_reason)

    return tokenizer, sample

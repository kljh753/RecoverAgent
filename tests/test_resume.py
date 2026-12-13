"""Exercise an all-equal batch and a continuation using only local fixtures."""

from itertools import repeat
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from recoveragent.experiment import open_log, sampling_seed
from recoveragent.rollout import Generation
from recoveragent.trainer import train
from scripts.audit import audit
from scripts.evaluate import saved_sampler
from scripts.resume import prepare
from test_rollout import CharTokenizer, LIMITS


def test_continue_after_flat_batch_without_resetting_budget_or_steps(tmp_path, monkeypatch):
    cfg = dict(model="Qwen/Qwen3.5-4B", seed=42, tasks=dict(train=1, test=1),
               rollout=dict(LIMITS, temperature=.8, max_tool_calls=2),
               training=dict(steps=2, max_empty_batches=0, group_size=2, groups_per_batch=1,
                             recovery_group_size=2, ppo_clip=.2, learning_rate=1e-5, lora_rank=16))
    tok = CharTokenizer()
    service, trainer = Mock(), Mock()
    service.create_lora_training_client.return_value = trainer
    service.create_training_client_from_state_with_optimizer.return_value = trainer
    trainer.save_weights_and_get_sampling_client.return_value.get_tokenizer.return_value = tok
    for method in (trainer.forward_backward, trainer.optim_step):
        method.return_value.result.return_value.metrics = {}
    trainer.save_state.return_value.result.return_value = SimpleNamespace(path="state", size=1)
    trainer.save_weights_for_sampler.return_value.result.return_value = SimpleNamespace(path="sampler")

    def probe(client, ids, meter):
        meter.charge(train=len(ids) - 1)
        return np.full(len(ids) - 1, -1.0 - client.optim_step.call_count / 10)

    def sampler(client, temperature, *, seed, tokenizer, meter):
        # Batches 1 and 3 differ in repeat penalty. Batch 2 has zero advantage.
        varied = seed in (sampling_seed(cfg, 1, 0, 1), sampling_seed(cfg, 3, 0, 1))
        actions = iter("xy") if varied else repeat("x")

        def sample(prompt, budget):
            meter.charge(prefill=len(prompt), generated=1)
            return Generation([ord(next(actions))], [-.25], "stop")
        return tokenizer, sample

    monkeypatch.setattr("recoveragent.experiment.pytrio_sampler", sampler)
    monkeypatch.setattr("recoveragent.trainer.probe", probe)
    monkeypatch.setattr("swanlab.init", Mock())
    monkeypatch.setattr("swanlab.log", Mock())
    root, final = tmp_path / "short", tmp_path / "final"
    root.mkdir()
    meter = open_log(root, dict(config=cfg, budget_cny=1, experiment="short"))
    with pytest.raises(RuntimeError, match="1/2 updates"):
        train(service, cfg, root, meter)
    with pytest.raises(ValueError, match="requested update count"):
        audit(root, tok)
    with pytest.raises(ValueError, match="original total budget"):
        prepare(root, final, 1, 2, tok)
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    config, next_meter, resume = prepare(root, final, 1, 1, tok)
    assert next_meter.cny == meter.cny > 0
    assert resume["batches"] == 2 and resume["updates"] == 1
    train(service, config, final, next_meter, resume=resume)
    assert trainer.optim_step.call_count == 2
    service.create_lora_training_client.assert_called_once()
    assert service.create_training_client_from_state_with_optimizer.call_count == 3
    assert next_meter.cny > meter.cny
    assert before == {p.name: p.read_bytes() for p in root.iterdir()}
    assert saved_sampler(final) == "sampler"
    audit(final, tok)
    with pytest.raises(ValueError, match="unfinished"):
        prepare(final, tmp_path / "again", 1, 1, tok)

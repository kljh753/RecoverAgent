import json
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytrio as trio
import pytest

from recoveragent.advantages import group_advantages
from recoveragent.experiment import Budget, start_run, summarize
from recoveragent.rollout import Step, Trajectory
from recoveragent.tasks import make_tasks
from recoveragent.trainer import build_datum, update


def fixture(success):
    return Trajectory(
        make_tasks("train", 1)[0], [11, 12, 13, 14, 15, 16], [0., 0., -1., -2., 0., -3.],
        [0, 0, 1, 1, 0, 1],
        [Step(2, 4, "", "stop", None, {"ok": False}, False, None),
         Step(5, 6, "", "stop", None, {"ok": success}, False, None)], success=success)


def test_group_relative_reward():
    a, b = fixture(True), fixture(False)
    assert group_advantages([a, b, b, b]) == pytest.approx([.75, -.25, -.25, -.25])
    assert group_advantages([a, a]) == [0, 0]
    with pytest.raises(ValueError):
        group_advantages([a, replace(b, task=make_tasks("test", 1)[0])])
    with pytest.raises(ValueError):
        group_advantages([a, replace(b, tokens=[0] * 6)])


def test_real_sdk_datum_shift():
    datum = build_datum(fixture(True), -.5)
    assert datum.model_input.to_ints() == [11, 12, 13, 14, 15]
    tensors = datum.loss_fn_inputs
    assert tensors["target_tokens"].data == [0, 13, 14, 0, 16]
    assert tensors["logprobs"].data == [0, -1, -2, 0, -3]
    assert tensors["advantages"].data == [0, -.5, -.5, 0, -.5]
    assert tensors["advantages"].dtype == "float32"


@pytest.mark.parametrize("bad", [dict(mask=[1] * 6), dict(mask=[]), dict(logprobs=[np.nan] * 6)])
def test_malformed_mask_rejected(bad):
    with pytest.raises(ValueError):
        build_datum(replace(fixture(True), **bad), .5)


def test_update_skips_flat_and_only_calls_optimizer_once(tmp_path):
    cfg = dict(group_size=2, ppo_clip=.2, learning_rate=1e-5)
    trainer = Mock(spec=trio.TrainingClient)
    for method in [trainer.forward_backward, trainer.optim_step]:
        method.return_value = Future()
        method.return_value.set_result(SimpleNamespace(metrics={"loss": .25}))
    meter = Budget(tmp_path / "meter", 1)
    a, b = fixture(True), fixture(False)
    stats = update(trainer, [a, a], cfg, meter, tmp_path, 1)
    assert stats["degenerate_groups"] == 1 and meter.cny == 0
    trainer.forward_backward.assert_not_called()
    trainer.optim_step.assert_not_called()
    stats = update(trainer, [a, b, a, a], cfg, meter, tmp_path, 2)
    assert stats["training_tokens"] == 10 and stats["loss_tokens"] == 6
    assert trainer.forward_backward.call_args.kwargs == dict(
        loss_fn="ppo", auto_shift=False,
        loss_fn_config=dict(clip_low_threshold=.8, clip_high_threshold=1.2))
    trainer.optim_step.assert_called_once()
    assert trainer.optim_step.call_args.args[0].learning_rate == 1e-5


def test_meter_concurrent_limit(tmp_path):
    meter = Budget(tmp_path / "usage", .01)
    def submit(_):
        try:
            meter.charge(train=1000)
        except RuntimeError:
            return False
        return True
    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(submit, range(10))) == 2
    assert meter.cny == pytest.approx(.00908)
    assert Budget(tmp_path / "usage", .01).cny == meter.cny


def test_metric_denominators():
    stats = summarize([fixture(True), fixture(False)])
    assert stats["error_episodes"] == 2 and stats["recovered"] == 1
    assert stats["error_recovery_rate"] == .5
    assert stats["generated_tokens"] == 6 and stats["prefill_tokens"] == 14
    assert stats["tool_calls"] == 4 and stats["avg_tool_calls"] == 2


def test_effective_training_config_is_logged(tmp_path, monkeypatch):
    monkeypatch.setattr("swanlab.init", Mock())
    path = Path(__file__).parents[1] / "configs" / "mvp.yaml"
    out = tmp_path / "mixed"
    cfg, _ = start_run(path, out, 2.6, "mixed", recovery=True, steps=20)
    assert cfg["training"]["steps"] == 20 and cfg["training"]["recovery_enabled"]
    assert json.loads((out / "run.jsonl").read_text())["config"] == cfg
    default, _ = start_run(path, tmp_path / "standard", .3, "standard")
    assert default["training"]["steps"] == 2 and not default["training"]["recovery_enabled"]
    with pytest.raises(ValueError, match="positive"):
        start_run(path, tmp_path / "invalid", .3, "invalid", steps=0)

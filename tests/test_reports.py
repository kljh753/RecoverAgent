import json
from pathlib import Path

import pytest

from recoveragent.tasks import make_tasks
from scripts.compare import matched_config, public_episode
from scripts.evaluate import saved_sampler
from scripts.replay import check_branches, check_report, counts, paired, replay_episode
from test_rollout import LIMITS, run_fixture


def test_text_replay_rejects_changed_actions():
    task = make_tasks("test", 1)[0]
    trace = run_fixture(["bad", "bad"], task, max_tool_calls=2)
    row = public_episode("base", trace.record() | dict(sampling_seed=42, private_field="private"))
    assert "private_field" not in row and "tokens" not in row
    limits = dict(enable_thinking=False, max_tool_calls=2)
    replay_episode(row, task, limits)
    assert counts([row]) == dict(episodes=1, successes=0, verified_successes=0, error_episodes=1, recovered=0,
                                 repeated_errors=1, tool_calls=2)
    with pytest.raises(ValueError, match="mismatch"):
        replay_episode(row | {"actions": ["bad", "different"]}, task, limits)


def test_matched_configs_require_same_start_and_rollout():
    base = dict(model="model", tasks={"train": 4, "test": 1}, seed=42, rollout=LIMITS)
    left = base | {"training": dict(steps=20, recovery_enabled=False)}
    right = base | {"training": dict(steps=20, recovery_enabled=True)}
    matched_config(base, {"grpo": left, "recovery": right})
    with pytest.raises(ValueError, match="rollout"):
        matched_config(base, {"grpo": left, "recovery": right | {"seed": 43}})
    with pytest.raises(ValueError, match="setups"):
        matched_config(base, {"grpo": left, "recovery": right | {
            "training": right["training"] | {"batch_offset": 2}}})


def test_paired_counts_and_exact_binomial_tail():
    a = {str(i): dict(success=True, sampling_seed=i) for i in range(8)}
    b = {str(i): dict(success=i >= 6, sampling_seed=i) for i in range(8)}
    assert paired(a, b) == dict(wins=list("012345"), losses=[], ties=2, exact_p=0.03125)
    assert paired(b, b)["exact_p"] == 1
    with pytest.raises(ValueError, match="Unpaired"):
        paired(a, b | {"1": dict(success=True, sampling_seed=99)})


def test_saved_sampler_requires_matching_step_and_reloaded_scores(tmp_path):
    def save(name, *rows):
        (tmp_path / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)), "utf-8")

    save("run", {"config": {"training": {"steps": 2}}})
    save("verification", dict(updates=2, initial_final_max_delta=1))
    save("checkpoints", dict(step=2), dict(step=2, sampler="local-fixture"))
    before = dict(step=2, logprobs=[-1.0])
    save("probes", before, before | {"reloaded": True})
    assert saved_sampler(tmp_path) == "local-fixture"
    save("probes", before, dict(step=2, logprobs=[-4.0], reloaded=True))
    with pytest.raises(ValueError, match="verified"):
        saved_sampler(tmp_path)
    save("probes", before, before | {"reloaded": True, "step": 1})
    with pytest.raises(ValueError, match="verified"):
        saved_sampler(tmp_path)


def test_published_mvp_replays_and_training_totals_match():
    directory = Path(__file__).parents[1] / "reports" / "mvp"
    summary = json.loads((directory / "summary.json").read_text("utf-8"))
    results = check_report(directory)
    assert set(results) == {"base", "grpo", "recovery"}
    assert all(len(rows) == summary["protocol"]["test_tasks"] for rows in results.values())
    rows = [json.loads(s) for s in (directory / "training.jsonl").read_text("utf-8").splitlines()]
    for policy, expected in summary["training"].items():
        batches = [m for m in rows if m["policy"] == policy]
        assert len(batches) == expected["batches"]
        assert sum(m["training_tokens"] > 0 for m in batches) == expected["updates"] == 20
        assert sum(m["training_tokens"] for m in batches) == expected["training_tokens"]
        assert sum(m.get("recovery/loss_tokens", 0) for m in batches) == expected["recovery_loss_tokens"]
        assert sum(expected["active_groups_by_outcome"].values()) == expected["active_groups"]
        assert expected["groups"] - sum(m["degenerate_groups"] for m in batches) == expected["active_groups"]
        units = 149 * expected["prefill_tokens"] + 454 * (
            expected["generated_tokens"] + expected["training_tokens"] + expected["probe_tokens"])
        assert units / 1e8 == expected["estimated_cny"]

    examples = json.loads((directory / "branches.json").read_text("utf-8"))
    examples[0]["advantages"][0] += 1
    with pytest.raises(ValueError, match="advantage"):
        check_branches(examples, summary["protocol"], summary["training"]["recovery"])

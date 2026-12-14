"""Protocol checks run without API credentials or remote policy calls."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

import pytest
import yaml

from recoveragent.challenge import challenge_tasks
from recoveragent.experiment import start_run
from recoveragent.hard_tasks import CHAINS, KINDS, hard_tasks, protocol_digest
from recoveragent.schedule import ARMS, arm_config, sampling_seed, training_batches
from recoveragent.tasks import evaluation_tasks, make_tasks, training_tasks
from scripts.audit import compare_margins
from scripts.compare import public_episode
from scripts.export_phase6 import verify_optimizer
from scripts.phase6 import (POLICIES, check_report, copy_diagnostics, first_error_margins,
                            paired_comparisons, test_results as replay_test_set, train_arm,
                            training_alignment)
from test_phase5 import DEV, TRAIN, run_fixture, witness
from test_rollout import command


CONFIG = Path("configs/phase6.yaml")
CFG = yaml.safe_load(CONFIG.read_text("utf-8"))
POOL = training_tasks(CFG)
HELD = evaluation_tasks(CFG | {"evaluation_split": "test"})
REPORT = Path("reports/phase6")


def archive_rows(stem):
    return [json.loads(line) for line in (REPORT / f"{stem}.jsonl").read_text("utf-8").splitlines()]


def test_formal_task_namespaces_and_blind_templates():
    historical = (TRAIN + DEV + make_tasks("train", 100) + make_tasks("test", 50)
                  + challenge_tasks("dev", 2, 42) + challenge_tasks("test", 8, 42))
    assert len(POOL) == 128 and len(HELD) == 64
    assert len({t.orders[0].customer for t in POOL + HELD}) == 192
    assert len({o.order_id for t in POOL + HELD for o in t.orders}) == 192 * 6
    assert {o.customer for t in historical for o in t.orders}.isdisjoint(
        o.customer for t in POOL + HELD for o in t.orders)
    assert {o.order_id for t in historical for o in t.orders}.isdisjoint(
        o.order_id for t in POOL + HELD for o in t.orders)
    assert {t.template for t in POOL} == {"dispatch", "agent"}
    for kind, chain, template in product(KINDS, CHAINS, ("manifest", "email")):
        cases = [t for t in HELD if (t.kind, t.fault_plan, t.template) == (kind, chain, template)]
        assert len(cases) == 2 and {t.reverse for t in cases} == {False, True}
        if kind in {"swap", "triple"}:
            assert {t.secondary_fault for t in cases} == {"temporary", "conflict"}
    for t in POOL + HELD:
        assert t.orders[0].customer in t.instruction
        assert all(o.order_id not in t.instruction and o.address not in t.instruction for o in t.orders)
        assert all(o.item in t.instruction for o in t.orders if o.order_id in t.targets
                   or o.order_id == t.reference_id)
    with pytest.raises(ValueError):
        hard_tasks("dev", 16, 42, formal=True)
    with pytest.raises(ValueError, match="test"):
        evaluation_tasks(CFG | {"evaluation_split": "dev"})


def test_witnesses_all_formal_tasks_are_solvable():
    limits = {k: v for k, v in CFG["rollout"].items() if k != "temperature"}
    for t in POOL + HELD:
        trace = run_fixture(witness(t), t, **limits)
        assert trace.success and trace.termination == "verified"
        assert trace.progress.faults_triggered == (2 if t.kind in {"redirect", "copy"} else 3)
        assert len(trace.steps) <= limits["max_tool_calls"]


def test_formal_alignment_and_reservation_balance():
    configs = [arm_config(CFG, name) for name in ARMS]
    assert {protocol_digest(c) for c in configs} == {CFG["protocol_digest"]}
    assert len({sampling_seed(c, 1, 0, 0) for c in configs}) == 1
    plan = training_batches(CFG)
    assert len(plan) == 23 and all(training_batches(c) == plan for c in configs)
    assert len({t.task_id for _, block in plan for t in block}) == 23 * 4
    assert {(b[-1].kind, b[-1].fault_plan) for _, b in plan[:16]} == set(product(KINDS, CHAINS))
    for width in (3, 4):
        tasks = [t for _, block in plan[:20] for t in block[:width]]
        assert Counter(t.kind for t in tasks) == Counter({k: 5 * width for k in KINDS})
        assert Counter(t.fault_plan for t in tasks) == Counter({k: 5 * width for k in CHAINS})
        assert Counter(t.template for t in tasks) == {"dispatch": 10 * width, "agent": 10 * width}
    seeds = [sampling_seed(CFG, 0, i, 0) for i in range(64)]
    seeds.extend(sampling_seed(CFG, batch, int(t.task_id[-4:]), branch)
                 for batch, block in plan for t in block for branch in range(4))
    seeds.extend(sampling_seed(CFG, batch, 0, branch, recovery=True)
                 for batch, _ in plan for branch in range(4))
    assert len({s + turn for s in seeds for turn in range(16)}) == len(seeds) * 16


def test_cli_prohibits_protocol_drift(tmp_path, monkeypatch):
    monkeypatch.setattr("recoveragent.experiment.open_log", lambda _, meta: meta)
    for name, switches in ARMS.items():
        cfg, meta = start_run(CONFIG, tmp_path / name, 11.2, name, recovery=switches["recovery_enabled"],
                              min_spare_calls=switches["min_spare_calls"])
        assert cfg == arm_config(CFG, name)
        assert meta["protocol_digest"] == CFG["protocol_digest"]
    for args in (dict(steps=2), dict(recovery_selection="failed_only"), dict(min_spare_calls=1),
                 dict(recovery=True, min_spare_calls=2), dict(batch_offset=1)):
        with pytest.raises(ValueError, match="frozen"):
            start_run(CONFIG, tmp_path / "invalid", 1, "invalid", **args)
    assert not (tmp_path / "invalid").exists()
    with pytest.raises(ValueError, match="held-out"):
        start_run(CONFIG, tmp_path / "invalid", 1, "invalid", evaluation_split="dev")
    cfg, meta = start_run(CONFIG, tmp_path / "test", 2.1, "test", evaluation_split="test")
    assert meta["protocol_digest"] == CFG["protocol_digest"] and evaluation_tasks(cfg) == HELD


def test_three_planned_contrasts_correct_for_multiple_comparisons():
    # Nested success sets give 6, 6 and 12 discordant pairs, all in the same direction.
    groups = {name: {str(i): dict(success=i < n, sampling_seed=i) for i in range(64)}
              for name, n in zip(ARMS, (40, 46, 52), strict=True)}
    result = paired_comparisons(groups)
    assert set(result) == {"margin_vs_recovery", "recovery_vs_grpo", "margin_vs_grpo"}
    for k in ("margin_vs_recovery", "recovery_vs_grpo"):
        assert result[k]["exact_p"] == 2 / 64
        assert result[k]["holm_p"] == 4 / 64
        assert result[k]["delta_pp"] == 100 * 6 / 64
    assert result["margin_vs_grpo"]["holm_p"] == 3 * 2 / 4096
    groups["margin"] = groups["grpo"]
    result = paired_comparisons(groups)
    assert result["margin_vs_grpo"]["holm_p"] == 1
    assert result["margin_vs_recovery"]["delta_pp"] < 0


def test_replay_requires_all_four_policies_and_identical_seeds():
    # Test fixture only. The toy tokenizer cannot be used to estimate real costs.
    cases = []
    limits = {k: v for k, v in CFG["rollout"].items() if k != "temperature"}
    for i, t in enumerate(HELD):
        trace = run_fixture(witness(t), t, **limits)
        raw = trace.record() | dict(sampling_seed=sampling_seed(CFG, 0, i, 0),
                                    prefill_tokens=1, generated_tokens=1)
        cases.extend(public_episode(p, raw) for p in POLICIES)
    results, comparisons = replay_test_set(CFG, cases)
    assert all(t["successes"] == t["episodes"] == 64 for t in results.values())
    assert all(pair["ties"] == 64 for pair in comparisons.values())
    assert results["grpo"]["by_condition"]["swap"]["episodes"] == 16
    assert results["grpo"]["by_condition"]["manifest"]["episodes"] == 32
    with pytest.raises(ValueError, match="Incomplete"):
        replay_test_set(CFG, cases[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        replay_test_set(CFG, cases + cases[:1])
    with pytest.raises(ValueError, match="non-evaluation"):
        replay_test_set(CFG, [cases[0] | {"origin": {}}] + cases[1:])
    with pytest.raises(ValueError, match="sampling seed"):
        replay_test_set(CFG, [cases[0] | {"sampling_seed": 99}] + cases[1:])
    with pytest.raises(ValueError, match="Replay mismatch"):
        replay_test_set(CFG, [cases[0] | {"success": False}] + cases[1:])


def test_margin_changes_tight_prefix_without_peeking_at_the_fourth_slot():
    limits = {k: v for k, v in CFG["rollout"].items() if k != "temperature"}
    task = POOL[3]
    read = command("get_order", order_id=task.target_id)
    stale = command("update_order", order_id=task.target_id, version=100, address=task.destination)
    tight = run_fixture([read] * 6 + [stale] + [read] * 9, task, **limits)
    ordinary = [tight] * 4
    for other in POOL[:2]:
        ordinary.extend([run_fixture([command("get_order", order_id=other.target_id)] * 16,
                                     other, **limits)] * 4)
    late = run_fixture(witness(POOL[2]), POOL[2], **limits)
    expected = Counter(batches=1, candidates_before=1, candidates_after=0, fewer_candidates=1,
                       changed_choice=1, lost_slot=1)
    for arm in ARMS:
        assert compare_margins(ordinary + [late] * 4, arm_config(CFG, arm), 1) == expected


def test_optimizer_history_matches_forward_probes_and_full_token_loss():
    metrics = {"training_tokens": 10, "updates": 1, "probe_max_delta": .5,
               "optim/learning_rate": 1e-5, "optim/grad_norm": .05,
               "ppo/loss_mean": .25, "ppo/loss_sum": 2.5}
    probes = [{"logprobs": [-1., -1.]}, {"logprobs": [-1.5, -1.]},
              {"logprobs": [-1.5, -1.], "reloaded": True}]
    verify_optimizer([{"training_tokens": 0}, metrics], probes, 1e-5)
    for key in ("training_tokens", "probe_max_delta", "ppo/loss_mean", "optim/learning_rate"):
        with pytest.raises(ValueError, match="optimizer evidence"):
            verify_optimizer([metrics | {key: 12}], probes, 1e-5)


def test_published_comparison_replays_every_update_and_customer():
    report = check_report(REPORT)
    assert report["protocol"] == CFG
    assert report["estimated_cny"] == 29.04291395
    assert report["training_alignment"]["ordinary_draws"] == 240
    assert [report["evaluation"][p]["successes"] for p in POLICIES] == [19, 41, 42, 42]
    expected = {"margin_vs_recovery": (5, 54, 5), "recovery_vs_grpo": (6, 53, 5),
                "margin_vs_grpo": (5, 55, 4)}
    for name, (wins, ties, losses) in expected.items():
        pair = report["comparisons"][name]
        assert (len(pair["wins"]), pair["ties"], len(pair["losses"])) == (wins, ties, losses)
        assert pair["exact_p"] == pair["holm_p"] == 1
    for name, total, active, mixed, tokens in (("grpo", 222, 0, 0, 0),
                                               ("recovery", 225, 14, 6, 17662),
                                               ("margin", 224, 17, 5, 21669)):
        rows = archive_rows(f"training-{name}")
        assert len(rows) == 320
        margins = first_error_margins(CFG, rows)
        assert margins.total() == total and margins[0] == 0
        stats = report["training"][name]
        assert stats["updates"] == stats["batches"] == 20
        assert stats["active_recovery_groups"] == active and stats["mixed_recovery_groups"] == mixed
        assert stats["recovery_loss_tokens"] == tokens
        assert report["optimizer_evidence"][name]["reload_max_delta"] == 0
        assert report["optimizer_evidence"][name]["margin_replay"]["changed_choice"] == 0


def test_post_hoc_copy_counts_distinguish_local_match_and_strict_success():
    rows = archive_rows("evaluation")
    stats = copy_diagnostics(CFG, rows)
    assert [stats[p]["episodes"] for p in POLICIES] == [16] * 4
    assert [stats[p]["read_but_not_copied"] for p in POLICIES] == [7, 7, 7, 6]
    assert [stats[p]["wrong_address_match"] for p in POLICIES] == [4, 8, 7, 6]
    assert [stats[p]["edited_reference"] for p in POLICIES] == [3, 2, 2, 5]
    single = copy_diagnostics(CFG, [r for r in rows if r["task_id"] == "test-p6-copy-0001"])
    assert single["grpo"]["successes"] == single["recovery"]["wrong_address_match"] == 1
    assert single["grpo"]["wrong_address_match"] == single["recovery"]["successes"] == 0


def test_published_training_rejects_changed_seeds_advantages_and_eligibility():
    training = {name: archive_rows(f"training-{name}") for name in ARMS}
    evidence = json.loads((REPORT / "summary.json").read_text("utf-8"))["optimizer_evidence"]["recovery"]
    rows = training["recovery"]
    training["margin"][0]["sampling_seed"] += 1
    with pytest.raises(ValueError, match="seed drift"):
        training_alignment(CFG, training)
    with pytest.raises(ValueError, match="advantage"):
        train_arm(CFG, "recovery", [rows[0] | {"advantage": 10}] + rows[1:], evidence)
    evidence["margin_replay"]["candidates_before"] += 1
    with pytest.raises(ValueError, match="candidate count"):
        train_arm(CFG, "recovery", rows, evidence)


def test_public_action_schema_omits_private_traces_and_sampler_paths():
    public = {"task_id", "policy", "sampling_seed", "actions", "errors", "success", "termination",
              "repeated_errors", "reward", "prefill_tokens", "generated_tokens", "progress"}
    for file in ("evaluation", *(f"training-{a}" for a in ARMS)):
        for row in archive_rows(file):
            expected = public if file == "evaluation" else public | {"batch", "branch", "advantage"}
            if "origin" in row:
                assert file in {"training-recovery", "training-margin"}
                assert set(row["origin"]) == {"source_branch", "error_turn", "error", "prefix_length"}
                expected = expected | {"origin"}
            assert set(row) == expected
            assert set(row["progress"]) == {"requested", "correct", "verified", "protected_ok",
                                            "faults_triggered", "exempt_repeats"}

"""Audit the three final checkpoints before testing, then export the full paired comparison."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path

import yaml

from recoveragent.schedule import arm_config
from scripts import phase6
from scripts.audit import audit
from scripts.compare import public_episode, read
from scripts.evaluate import saved_sampler
from scripts.export_phase5 import optimizer_evidence, public_training


def verify_optimizer(metrics, probes, learning_rate):
    """Compare logged updates with fixed-sequence scores, excluding the reload probe."""
    scores = [p["logprobs"] for p in probes if not p.get("reloaded") and not p.get("resumed")]
    for row in metrics:
        if not row["training_tokens"]:
            continue
        step = row["updates"]
        delta = max(abs(x - y) for x, y in zip(scores[step], scores[step - 1], strict=True))
        if (row["probe_max_delta"] != delta or not isfinite(delta)
                or not isclose(row["optim/learning_rate"], learning_rate)
                or not 0 <= row["optim/grad_norm"] < float("inf")
                or not isclose(row["ppo/loss_mean"], row["ppo/loss_sum"] / row["training_tokens"])):
            raise ValueError(f"Inconsistent optimizer evidence at step {step}")


def verify_training(cfg, root, tokenizer, protocol=phase6):
    protocol.check_protocol(cfg)
    training, evidence = {}, {}
    samplers = {"base": None}
    for arm in protocol.ARMS:
        directory = root / f"{cfg['suite']}-train-{arm}"
        run, = read(directory, "run")
        if run["config"] != arm_config(cfg, arm) or not 0 < run["budget_cny"] <= protocol.TRAIN_CAP:
            raise ValueError(f"Wrong training arm or budget for {arm}")
        comparison = audit(directory, tokenizer, compare_selectors=True)
        final = saved_sampler(directory)
        if final in samplers.values():
            raise ValueError("Each arm requires a distinct final sampler")
        samplers[arm] = final
        training[arm] = public_training(directory)
        evidence[arm] = optimizer_evidence(directory)
        evidence[arm][protocol.REVIEW_KEY] = comparison
        result = protocol.train_arm(cfg, arm, training[arm], evidence[arm])
        check, = read(directory, "verification")
        metrics = read(directory, "metrics")
        verify_optimizer(metrics, read(directory, "probes"), cfg["training"]["learning_rate"])
        if (result["estimated_cny"] != check["estimated_cny"]
                or result["updates_with_recovery"] != check.get("updates_with_recovery", 0)
                or result["loss_tokens"] != sum(m["loss_tokens"] for m in metrics)
                or result["recovery_loss_tokens"] != sum(m.get("recovery/loss_tokens", 0) for m in metrics)
                or result["mixed_recovery_groups"] != sum(m.get("recovery/mixed_outcome_groups", 0)
                                                           for m in metrics)
                or result["trained_trajectories"] != sum(m["trained_trajectories"] for m in metrics)):
            raise ValueError(f"Public training totals differ for {arm}")
        print(f"{arm}: checked {result['updates']} updates, {result['batches']} batches, "
              f"{result['recovery_groups']} recovery groups")
    return training, evidence, samplers


def export(config, root, out, tokenizer, protocol=phase6):
    cfg = yaml.safe_load(config.read_text("utf-8"))
    training, evidence, samplers = verify_training(cfg, root, tokenizer, protocol)
    protocol.training_alignment(cfg, training)
    if out is None:
        print(f"{len(training)} distinct final policies passed training and reload checks.")
        return
    evaluation = []
    for policy in protocol.POLICIES:
        directory = root / f"{cfg['suite']}-{protocol.SPLIT}-{policy}"
        run, = read(directory, "run")
        stats, = read(directory, "metrics")
        if (run["config"] != cfg | {"evaluation_split": protocol.SPLIT}
                or not 0 < run["budget_cny"] <= protocol.EVAL_CAP
                or stats["sampler"] != samplers[policy]):
            raise ValueError(f"Wrong evaluation protocol, budget or final sampler for {policy}")
        audit(directory, tokenizer)
        evaluation.extend(public_episode(policy, r) for r in read(directory, "rollouts"))
    report = protocol.summarize(cfg, training, evidence, evaluation)
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8", newline="\n")
    files = {f"training-{arm}": rows for arm, rows in training.items()}
    for name, rows in (files | {protocol.EVAL_FILE: evaluation}).items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    protocol.check_report(out)


def main(protocol=phase6):
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=protocol.__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs") / f"{protocol.SUITE}.yaml")
    parser.add_argument("--root", type=Path, default=Path("results"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--training-only", action="store_true", help="Verify all policies before evaluation")
    mode.add_argument("--out", type=Path, help="New directory for the full public report")
    parser.add_argument("--tokenizer-dir", type=Path, default=Path(".local/tokenizer"))
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
    export(args.config, args.root, args.out, tok, protocol)


if __name__ == "__main__":
    main()

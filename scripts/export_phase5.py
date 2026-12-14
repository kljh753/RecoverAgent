"""Audit private Phase 5 logs, then publish only synthetic actions and numeric evidence."""

import argparse
import json
from pathlib import Path

import yaml

from scripts.audit import audit
from scripts.compare import public_episode, read
from scripts.evaluate import saved_sampler
from scripts.phase5 import check_report, summarize


def public_training(train):
    stream = iter(read(train, "rollouts"))
    rows = []
    for group in read(train, "groups"):
        for advantage in group["advantages"]:
            trace = next(stream)
            policy = "recovery" if "origin" in trace else "normal"
            row = public_episode(policy, trace)
            row.update(batch=trace["batch"], branch=trace["branch"], advantage=advantage)
            if policy == "recovery":
                row["origin"] = {k: trace["origin"][k] for k in (
                    "source_branch", "error_turn", "error", "prefix_length")}
            rows.append(row)
    if next(stream, None) is not None:
        raise ValueError("Unmatched training rows")
    return rows


def optimizer_evidence(train):
    """Whitelist numeric records after private token and checkpoint verification."""
    check, = read(train, "verification")
    stats = read(train, "metrics")
    keys = ("batch", "updates", "training_tokens", "probe_max_delta",
            "recovery/eligible_prefixes", "ppo/loss_mean", "optim/grad_norm")
    return dict(
        batches=[{k: m[k] for k in keys if k in m} for m in stats],
        probe_tokens=sum(len(p["logprobs"]) for p in read(train, "probes")),
        initial_final_max_delta=check["initial_final_max_delta"],
        reload_max_delta=check["reload_max_delta"])


def export(config, base, train, after, out, tokenizer):
    cfg = yaml.safe_load(config.read_text("utf-8"))
    if cfg.get("suite") != "phase5" or read(train, "run")[0]["config"] != cfg:
        raise ValueError("Expected the specified Phase 5 training run")
    audit(train, tokenizer)
    final = saved_sampler(train)
    development = []
    for policy, directory, expected in (("base", base, None), ("trained", after, final)):
        run, = read(directory, "run")
        metrics, = read(directory, "metrics")
        if run["config"] != cfg | {"evaluation_split": "dev"} or metrics["sampler"] != expected:
            raise ValueError(f"Wrong protocol or sampler for {policy}")
        audit(directory, tokenizer)
        development.extend(public_episode(policy, row) for row in read(directory, "rollouts"))

    training = public_training(train)
    check, = read(train, "verification")
    stats = read(train, "metrics")
    evidence = optimizer_evidence(train)
    report = summarize(cfg, development, training, evidence)
    if (report["training"]["estimated_cny"] != check["estimated_cny"]
            or report["training"]["updates_with_recovery"] != check["updates_with_recovery"]
            or report["training"]["loss_tokens"] != sum(m["loss_tokens"] for m in stats)):
        raise ValueError("Public training totals differ from the original run")
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8", newline="\n")
    for name, rows in (("development", development), ("training", training)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    check_report(out)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase5.yaml"))
    for key in ("base", "train", "after", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path(".local/tokenizer"))
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
    export(args.config, args.base, args.train, args.after, args.out, tok)

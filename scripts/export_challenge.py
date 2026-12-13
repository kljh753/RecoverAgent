"""Check raw model traces and frozen sampler provenance before publishing the challenge."""

import argparse
import json
from pathlib import Path

import yaml

from scripts.audit import audit
from scripts.challenge import check_report, summarize
from scripts.compare import matched_config, public_episode, read
from scripts.evaluate import saved_sampler


def export(config, dev, base, grpo, recovery, out, tokenizer):
    cfg = yaml.safe_load(config.read_text("utf-8"))
    if cfg.get("suite") != "challenge":
        raise ValueError("Expected a challenge configuration")
    runs = {"grpo": grpo, "recovery": recovery}
    training = {p: read(train, "run")[0]["config"] for p, (train, _) in runs.items()}
    matched_config(training["grpo"], training)
    if training["grpo"]["model"] != cfg["model"] or training["grpo"]["training"]["steps"] != 20:
        raise ValueError("Expected two final 20-step policies for the same model")
    samplers = {"base": None}
    for policy, (train, _) in runs.items():
        audit(train, tokenizer)
        samplers[policy] = saved_sampler(train)
    if samplers["grpo"] == samplers["recovery"]:
        raise ValueError("Expected distinct samplers")

    def episodes(directory, policy, split):
        run, = read(directory, "run")
        stats, = read(directory, "metrics")
        if run["config"] != cfg | {"evaluation_split": split}:
            raise ValueError(f"Protocol mismatch on {split} for {policy}")
        if stats["sampler"] != samplers[policy]:
            raise ValueError(f"Wrong sampler for {policy}")
        audit(directory, tokenizer)
        return [public_episode(policy, row) for row in read(directory, "rollouts")]

    development = episodes(dev, "base", "dev")
    evaluation = episodes(base, "base", "test")
    for policy, (_, directory) in runs.items():
        evaluation.extend(episodes(directory, policy, "test"))
    summary = summarize(cfg, development, evaluation)
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", "utf-8")
    for name, rows in (("development", development), ("evaluation", evaluation)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    check_report(out)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/challenge.yaml"))
    parser.add_argument("--dev", type=Path, required=True, help="Base development run")
    parser.add_argument("--base", type=Path, required=True, help="Base test run")
    for policy in ("grpo", "recovery"):
        parser.add_argument("--" + policy, type=Path, nargs=2, required=True, metavar=("TRAIN", "EVAL"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path(".local/tokenizer"))
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
    export(args.config, args.dev, args.base, args.grpo, args.recovery, args.out, tok)

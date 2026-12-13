"""Continue an audited run that exhausted its zero-advantage batch allowance."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import pytrio as trio
import swanlab

from recoveragent.experiment import open_log
from recoveragent.trainer import train
from scripts.audit import audit


def prepare(source: Path, out: Path, extra_batches: int, budget_cny: float, tokenizer):
    def read(name):
        return [json.loads(s) for s in (source / f"{name}.jsonl").read_text("utf-8").splitlines()]

    run, = read("run")
    cfg = run["config"]
    if extra_batches < 1 or budget_cny != run["budget_cny"]:
        raise ValueError("Use positive extra batches and the original total budget")
    metrics = read("metrics")
    updates = metrics[-1].get("updates", 0)
    if not 0 < updates < cfg["training"]["steps"]:
        raise ValueError("Only unfinished training runs with a saved update can be continued")
    audit(source, tokenizer, allow_short=True)
    probes = read("probes")
    state, _ = read("checkpoints")
    boundary = dict(batches=len(metrics), updates=updates, extra_batches=extra_batches)
    history = [*run.get("continuations", []), boundary]
    resume = dict(batches=len(metrics), updates=updates, state=state["state"],
                  extra_batches=sum(c["extra_batches"] for c in history),
                  recovery_updates=sum(m.get("recovery/loss_tokens", 0) > 0 for m in metrics),
                  ids=probes[0]["ids"], initial=probes[0]["logprobs"], previous=probes[-1]["logprobs"])
    # Preserve the original run. Only the new directory receives additional rows.
    out.mkdir(parents=True, exist_ok=False)
    for name in ("usage", "rollouts", "groups", "metrics", "probes"):
        copyfile(source / f"{name}.jsonl", out / f"{name}.jsonl")
    meter = open_log(out, run | dict(experiment=out.name, continuations=history))
    return cfg, meter, resume


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget-cny", type=float, required=True, help="Original total, including prior spend")
    parser.add_argument("--extra-batches", type=int, required=True, help="Additional sampling attempts only")
    parser.add_argument("--tokenizer-dir", type=Path, default=Path(".local/tokenizer"))
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
    cfg, meter, resume = prepare(args.from_run, args.out, args.extra_batches, args.budget_cny, tok)
    try:
        train(trio.ServiceClient(), cfg, args.out, meter, resume=resume)
    finally:
        swanlab.finish()

"""Run one fixed-seed trajectory per held-out task using the base model or a sampler."""

import argparse
import json
from pathlib import Path

import numpy as np
import pytrio as trio
import swanlab

from recoveragent.experiment import collect, log_metrics, start_run, summarize
from recoveragent.tasks import evaluation_tasks


def saved_sampler(directory: Path) -> str:
    """Resolve only the final sampler of a completed, verified training run."""
    def read(name):
        return [json.loads(s) for s in (directory / f"{name}.jsonl").read_text("utf-8").splitlines()]

    run, = read("run")
    check, = read("verification")
    state, sampler = read("checkpoints")
    previous, reloaded = read("probes")[-2:]
    steps = run["config"]["training"]["steps"]
    if (steps != check["updates"]
            or any(item["step"] != steps for item in (state, sampler, previous, reloaded))
            or not check["initial_final_max_delta"] > 0
            or not reloaded.get("reloaded") or not previous["logprobs"]
            or len(previous["logprobs"]) != len(reloaded["logprobs"])
            or not np.allclose(previous["logprobs"], reloaded["logprobs"], atol=1e-5, rtol=1e-5)
            or not sampler["sampler"].strip()):
        raise ValueError("Expected a verified final sampler")
    return sampler["sampler"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvp.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget-cny", type=float, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="test",
                        help="Use dev for Phase 5 or 7 and test for Phase 6. Challenge supports both.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--sampler-path")
    source.add_argument("--from-run", type=Path, help="Training directory with a verified sampler")
    args = parser.parse_args()
    path = saved_sampler(args.from_run) if args.from_run else args.sampler_path
    if path is not None and not path.strip():
        parser.error("Empty sampler path")
    cfg, meter = start_run(args.config, args.out, args.budget_cny, args.out.name,
                           evaluation_split=args.split)
    try:
        tasks = evaluation_tasks(cfg)
        client = trio.ServiceClient().create_sampling_client(
            base_model=cfg["model"], model_path=path)
        traces = []
        for offset in range(0, len(tasks), 10):
            traces.extend(collect(client, tasks[offset:offset + 10], cfg, meter,
                                  args.out / "rollouts.jsonl"))
            print(f"Completed {len(traces)}/{len(tasks)}", flush=True)
        metrics = summarize(traces) | dict(estimated_cny=meter.cny)
        log_metrics(args.out, metrics | {"sampler": path}, 0)
        print(metrics)
    finally:
        swanlab.finish()


if __name__ == "__main__":
    main()

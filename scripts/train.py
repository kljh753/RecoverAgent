"""Run a bounded PyTRIO GRPO experiment. Default to two effective updates."""

import argparse
from pathlib import Path

import pytrio as trio
import swanlab

from recoveragent.experiment import start_run
from recoveragent.trainer import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvp.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget-cny", type=float, required=True)
    parser.add_argument("--steps", type=int,
                        help="Override the number of effective optimizer updates in the config")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--recovery", action="store_true", default=None,
                         help="Reserve part of each batch for current-policy recovery groups")
    variant.add_argument("--standard", action="store_false", dest="recovery", default=None,
                         help="Disable recovery, keeping the same tasks and scoring")
    parser.add_argument("--recovery-selection", choices=("failed_only", "failed_first", "semantic_first"),
                        help="Override how reserved slots are filled")
    parser.add_argument("--min-spare-calls", type=int,
                        help="Require calls beyond the optimistic lower bound at a recovery point")
    parser.add_argument("--batch-offset", type=int, default=0,
                        help="Skip initial shuffled task blocks in a fresh run (no weights resumed)")
    args = parser.parse_args()
    cfg, meter = start_run(args.config, args.out, args.budget_cny, args.out.name,
                          recovery=args.recovery, batch_offset=args.batch_offset, steps=args.steps,
                          recovery_selection=args.recovery_selection, min_spare_calls=args.min_spare_calls)
    try:
        train(trio.ServiceClient(), cfg, args.out, meter)
    finally:
        swanlab.finish()


if __name__ == "__main__":
    main()

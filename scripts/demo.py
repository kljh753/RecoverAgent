"""One synthetic demo episode. Choose the inference source explicitly."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

import yaml

from recoveragent.rollout import Generation, rollout
from recoveragent.tasks import make_tasks


def local_demo_sampler(port: int, tokenizer_dir: Path, temperature: float, seed: int):
    """Loopback llama.cpp for offline demo only. Never use these scores for PyTRIO training."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)

    def sample(prompt: list[int], budget: int) -> Generation:
        payload = dict(prompt=prompt, n_predict=budget, temperature=temperature,
                       seed=seed + len(prompt), n_probs=1, return_tokens=True, cache_prompt=True)
        request = Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=180) as response:
            data = json.load(response)
        scores = data["completion_probabilities"]
        ids = [p["id"] for p in scores]
        if ids != data["tokens"]:
            raise ValueError("llama.cpp token IDs and probability entries differ")
        return Generation(ids, [p["logprob"] for p in scores], data["stop_type"])

    return tokenizer, sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pytrio", action="store_true", help="Remote sampling, may incur charges")
    mode.add_argument("--local-port", type=int, help="Existing local llama.cpp server port")
    parser.add_argument("--tokenizer-dir", type=Path, default=Path(".local/tokenizer"))
    parser.add_argument("--config", type=Path, default=Path("configs/mvp.yaml"))
    parser.add_argument("--index", type=int, choices=range(4), default=0)
    parser.add_argument("--output", type=Path, default=Path("results/demo.jsonl"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    task = make_tasks("demo", 4, config["seed"])[args.index]
    options = config["rollout"].copy()
    temperature = options.pop("temperature")
    if args.pytrio:
        import pytrio as trio
        from recoveragent.sampling import pytrio_sampler

        client = trio.ServiceClient().create_sampling_client(base_model=config["model"])
        tokenizer, sample = pytrio_sampler(client, temperature)
        source = {"backend": "pytrio", "model": config["model"]}
    else:
        tokenizer, sample = local_demo_sampler(args.local_port, args.tokenizer_dir,
                                               temperature, config["seed"])
        source = {"backend": "llama.cpp-demo", "tokenizer": str(args.tokenizer_dir)}

    trace = rollout(task, tokenizer, sample, **options)
    print(task.instruction)
    for i, step in enumerate(trace.steps, 1):
        print(i, step.text, "->", step.observation)
    record = trace.record() | source | {"config": config, "purpose": "demo"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as out:
        out.write(json.dumps(record, allow_nan=False) + "\n")
    print(f"{trace.termination} success={trace.success} reward={trace.reward:.2f} "
          f"calls={len(trace.steps)} generated={sum(trace.mask)} -> {args.output}")


if __name__ == "__main__":
    main()

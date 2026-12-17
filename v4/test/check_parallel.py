"""Compare fresh single-device, TP and PP runs with the same 8B checkpoint."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path.home() / "models/Qwen3-8B")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() < 2:
        parser.error("select two GPUs with CUDA_VISIBLE_DEVICES")
    runner = Path(__file__).with_name("test_parallel.py")
    reference = None
    with args.output.open("x") as log:
        for tp, pp in [(1, 1), (2, 1), (1, 2)]:
            cmd = [sys.executable, str(runner), "--model", str(args.model),
                   "--tp", str(tp), "--pp", str(pp)]
            result = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE, timeout=600)
            line = next(s for s in result.stdout.splitlines() if s.startswith("tp="))
            ids = json.loads(line.split("completion=")[1])
            if reference is None:
                reference = ids
            row = dict(model=args.model.name, dtype="bfloat16", tp=tp, pp=pp,
                       gpus=[torch.cuda.get_device_name(i) for i in range(tp * pp)],
                       prompt_tokens=32, salt=7, output_ids=ids, matches_single=ids == reference)
            print(json.dumps(row), file=log, flush=True)
            print(line, flush=True)
            if ids != reference:
                raise RuntimeError("greedy output differs from single GPU")


if __name__ == "__main__":
    main()

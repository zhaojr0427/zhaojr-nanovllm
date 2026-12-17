"""One engine per process. All measurements exclude weight loading and warm-up."""

import argparse
import json
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
from utils.sampling_params import SamplingParams

ROOT = Path(__file__).resolve().parent


def build(stage, model, graph):
    sys.path.insert(0, str(ROOT / stage))
    if stage == "v1":
        sys.path.insert(0, str(ROOT / stage / "src"))
        from config import EngineConfig
        from engine import Engine
    elif stage in ("v0", "v2"):
        from src.config import EngineConfig
        from src.engine import Engine
    else:
        from src import Engine, EngineConfig

    options = dict(model=str(model), dtype="bfloat16", context_len=1024)
    if stage != "v0":
        options.update(prefix_backend="none")
    if stage in ("v2", "v3", "v4"):
        options.update(max_num_seqs=8, max_num_batched_tokens=4096)
    if stage in ("v3", "v4"):
        options.update(enforce_eager=not graph, num_kvcache_blocks=32)
    return Engine(EngineConfig(**options))


def inputs(tokenizer, length, batch):
    data = []
    for i in range(batch):
        text = f"Example {i}. Explain how a key-value cache works in a transformer. "
        ids = tokenizer.encode(text, add_special_tokens=False)
        data.append((ids * (length // len(ids) + 1))[:length])
    return data


def measure(engine, prompts, count):
    """Time from submission to first token of the whole batch and to completion."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if hasattr(engine, "generate_ids"):
        stream = engine.generate_ids(prompts[0], max_new_tokens=count)
        first_id = next(stream)
        torch.cuda.synchronize()
        first = time.perf_counter()
        outputs = [[first_id, *stream]]
    else:
        params = SamplingParams(temperature=0, max_tokens=count)
        seqs = [engine.add_request(ids, params) for ids in prompts]
        first = None
        while not all(seq.is_finished for seq in seqs):
            engine.step()
            if first is None and all(seq.num_completion_tokens for seq in seqs):
                torch.cuda.synchronize()
                first = time.perf_counter()
        outputs = [s.token_ids[s.num_prompt_tokens:] for s in seqs]
    torch.cuda.synchronize()
    end = time.perf_counter()
    n = sum(map(len, outputs))
    return dict(
        first_ms=round((first - start) * 1000, 3),
        elapsed_ms=round((end - start) * 1000, 3),
        output_tokens=n,
        tokens_per_s=round(n / (end - start), 3),
        peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        output_ids=outputs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["v0", "v1", "v2", "v3", "v4"])
    parser.add_argument("--model", type=Path, default=Path.home() / "models/Qwen3-8B")
    parser.add_argument("--cg", action="store_true", help="capture decode CUDA graphs")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or (args.cg and args.stage not in ("v3", "v4")):
        parser.error("repeat must be positive and --cg requires v3/v4")
    if args.output.exists():
        parser.error("choose a new output file to preserve past measurements")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(42)
    engine = build(args.stage, args.model.expanduser(), args.cg)
    try:
        env = dict(
            stage=args.stage, graph=args.cg, model=args.model.name, dtype=str(engine.dtype),
            gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
            python=platform.python_version(), transformers=version("transformers"),
            prefix="none", temperature=0, max_new_tokens=32, warmups=2,
        )
        if args.stage in ("v3", "v4"):
            env.update(flashinfer=version("flashinfer-python"), arch=os.getenv("FLASHINFER_CUDA_ARCH_LIST"))
            if torch.cuda.get_device_capability() == (12, 0):
                env.update(attention="torch-varlen+triton", triton=version("triton"))
            else:
                env.update(attention="flash-attn", flash_attn=version("flash-attn"))
        cases = [(32, 1), (512, 1)]
        if args.stage not in ("v0", "v1"):
            cases.append((512, 4))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            for length, batch in cases:
                prompts = inputs(engine.tokenizer, length, batch)
                for _ in range(env["warmups"]):
                    measure(engine, prompts, env["max_new_tokens"])
                for r in range(1, args.repeat + 1):
                    row = measure(engine, prompts, env["max_new_tokens"])
                    row.update(env, prompt_tokens=length, batch=batch, repeat=r)
                    print(json.dumps(row), file=f, flush=True)
                    print(args.stage, length, batch, r, row["tokens_per_s"], "tok/s", flush=True)
    finally:
        if hasattr(engine, "destroy"):
            engine.destroy()


if __name__ == "__main__":
    main()

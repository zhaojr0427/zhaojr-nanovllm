"""Read benchmark JSONL and print a Markdown table. No GPU needed."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def report(folder):
    cases = defaultdict(list)
    environments = set()
    for path in sorted(folder.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            environments.add(tuple(row[k] for k in (
                "model", "gpu", "torch", "dtype", "temperature", "prefix", "max_new_tokens"
            )))
            name = row["stage"] + (" + CG" if row["graph"] else "")
            key = (name, row["prompt_tokens"], row["batch"])
            if len(row["output_ids"]) != row["batch"]:
                raise ValueError(f"{path}: invalid batch")
            tokens = sum(len(ids) for ids in row["output_ids"])
            if tokens != row["output_tokens"] or abs(tokens * 1000 / row["elapsed_ms"] - row["tokens_per_s"]) > 0.01:
                raise ValueError(f"{path}: inconsistent timing or token count")
            cases[key].append(row)
    if len(environments) != 1:
        raise ValueError("expected results for a single model and environment")

    print("| 版本 | 输入长度 | 批量 | 次数 | 首 token (ms) | 总吞吐 (token/s) | 峰值 (GiB) |")
    print("|:---|---:|---:|---:|---:|---:|---:|")
    for (name, n, batch), rows in sorted(cases.items()):
        if sorted(r["repeat"] for r in rows) != list(range(1, len(rows) + 1)):
            raise ValueError(f"missing or duplicate repeat in {name}, {n}, {batch}")
        ttft = median(r["first_ms"] for r in rows)
        rate = median(r["tokens_per_s"] for r in rows)
        peak = max(r["peak_allocated_mib"] for r in rows) / 1024
        print(f"| {name} | {n} | {batch} | {len(rows)} | {ttft:.2f} | {rate:.2f} | {peak:.2f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)

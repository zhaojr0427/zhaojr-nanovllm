"""Keep the published measurements and the table consistent."""

import json
from collections import defaultdict
from pathlib import Path

from summarize import report

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_recorded_workloads(capsys):
    folder = RESULTS / "5090-8b"
    reference = {}
    runs = defaultdict(list)
    for path in folder.glob("*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            assert row["model"] == "Qwen3-8B" and "5090" in row["gpu"]
            assert row["dtype"] == "torch.bfloat16"
            assert all(len(ids) == 32 for ids in row["output_ids"])
            workload = row["prompt_tokens"], row["batch"]
            runs[path.stem, workload].append(row["repeat"])
            assert reference.setdefault(workload, row["output_ids"]) == row["output_ids"]
    assert len(runs) == 19
    assert all(repeats == [1, 2, 3, 4, 5] for repeats in runs.values())
    report(folder)
    assert capsys.readouterr().out in (RESULTS / "README.md").read_text()


def test_recorded_parallel_outputs():
    rows = [json.loads(line) for line in (RESULTS / "parallel-8b.jsonl").read_text().splitlines()]
    assert [(r["tp"], r["pp"]) for r in rows] == [(1, 1), (2, 1), (1, 2)]
    assert len(rows[0]["output_ids"]) == 16
    assert all(r["output_ids"] == rows[0]["output_ids"] for r in rows)

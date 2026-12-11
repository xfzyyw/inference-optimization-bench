"""Local CPU/CUDA benchmark for trusted Python candidates."""
import argparse
import importlib.util
import json
import random
import statistics
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
TASKS = (
    "02_swiglu", "03_paged_kv_write", "04_rope", "05_moe_topk",
    "06_causal_prefill", "07_gqa_decode", "08_moe_combine",
    "09_vision_patch_merger", "10_action_time_mlp",
)


def load_function(path, name):
    spec = importlib.util.spec_from_file_location("submission", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


def load_run(path):
    return load_function(path, "run")


def fixture(task, row, rng, device):
    count = row["tokens"]

    def random_tensor(*shape):
        return torch.randn(shape, generator=rng)

    if task == TASKS[0]:
        x = random_tensor(count, 2 * row["width"])
        profile = row["fixture"]
        if profile == "saturation":
            x[:, :row["width"]] *= 12
        elif profile == "near_zero":
            x[:, :row["width"]] *= 1e-3
        elif profile == "row_scales":
            x *= torch.logspace(-1, 1, count).view(count, 1)
        return (x.to(device, torch.bfloat16),)
    heads, pages = row["heads"], row["pages"]
    k, v = [random_tensor(count, heads, 128).to(device, torch.bfloat16) for _ in range(2)]
    # Exclude the first count slots so row-index writes always hit the wrong locations.
    slots = torch.randperm(pages * 16 - count, generator=rng)[:count] + count
    if row["fixture"] == "with_skip":
        slots[::7] = -1
    caches = [random_tensor(pages, 16, heads, 128).to(device, torch.bfloat16) for _ in range(2)]
    return k, v, slots.to(device), *caches


def check(task, candidate, reference, args, tolerance):
    expected_args, actual_args = (tuple(x.clone() for x in args) for _ in range(2))
    expected, actual = reference(*expected_args), candidate(*actual_args)
    if not isinstance(actual, tuple) or len(actual) != len(expected):
        return "return contract mismatch"
    input_count = 3 if task == "03_paged_kv_write" else len(args)
    if any(not torch.equal(x, y) for x, y in zip(args[:input_count], actual_args[:input_count])):
        return "unexpected input mutation"
    for got, want in zip(actual + actual_args[input_count:], expected + expected_args[input_count:]):
        if not torch.is_tensor(got) or (got.shape, got.dtype, got.device) != (want.shape, want.dtype, want.device):
            return "shape, dtype or device mismatch"
        equal = torch.allclose(got, want, **tolerance) if want.is_floating_point() else torch.equal(got, want)
        if not equal:
            return "output or cache contents mismatch"
    return None


def measure_pair(baseline, candidate, args, device):
    synchronize = torch.cuda.synchronize if device == "cuda" else lambda: None
    for _ in range(3):
        baseline(*args)
        candidate(*args)
    synchronize()
    samples = [[], []]
    functions = (baseline, candidate)
    for i in range(10):
        for index in ((0, 1) if i % 2 == 0 else (1, 0)):
            start = time.perf_counter_ns()
            functions[index](*args)
            synchronize()
            samples[index].append((time.perf_counter_ns() - start) / 1000)
    return samples


@torch.no_grad()
def evaluate(task, candidate_path, device, seed, split="all"):
    directory = ROOT / "tasks" / task / "environment/problem"
    spec = json.loads((directory / "definition.json").read_text(encoding="utf-8"))
    workloads = [json.loads(line) for line in (directory / "workload.jsonl").read_text().splitlines()]
    selected = [(i, row) for i, row in enumerate(workloads) if split == "all" or row.get("split") == split]
    if not selected:
        raise ValueError(f"No {split!r} workloads for {task}; choose --split all")
    reference = load_run(directory / "reference.py")
    baseline = load_run(directory / "baseline.py")
    candidate = load_run(candidate_path)
    fixture_path = directory / "fixture.py"
    if fixture_path.is_file():
        make_inputs = load_function(fixture_path, "make_inputs")
    else:
        def make_inputs(row, rng, device):
            return fixture(task, row, rng, device)
    rows = []
    for i, row in selected:
        failures = []
        for round_index in range(10):
            rng = torch.Generator().manual_seed(seed + i * 100 + round_index)
            args = make_inputs(row, rng, device)
            baseline_error = check(task, baseline, reference, args, spec["tolerance"])
            if baseline_error:
                raise RuntimeError(f"Baseline failed {row['id']}: {baseline_error}")
            error = check(task, candidate, reference, args, spec["tolerance"])
            if error:
                failures.append({"round": round_index + 1, "error": error})
        rows.append({**row, "failures": failures, "passed_rounds": 10 - len(failures)})
    passed = sum(row["passed_rounds"] for row in rows)
    report = {"task": task, "candidate": candidate_path.name, "device": device,
              "torch": str(torch.__version__), "seed": seed, "rows": rows,
              "passed": passed, "total": len(rows) * 10, "reward": 0.0}
    if device == "cuda":
        report["gpu"] = torch.cuda.get_device_name()
    if split != "all":
        report["split"] = split
    if passed != report["total"]:
        return report
    for (i, _), row in zip(selected, rows):
        args = make_inputs(row, torch.Generator().manual_seed(seed + i * 100 + 99), device)
        base, cand = measure_pair(baseline, candidate, args, device)
        row.update(baseline_us=statistics.median(base), candidate_us=statistics.median(cand),
                   baseline_samples_us=base, candidate_samples_us=cand)
    report["groups"] = {}
    for group in ("all", *sorted({row["group"] for row in rows})):
        members = [row for row in rows if group in ("all", row["group"])]
        tb = sum(row["baseline_us"] for row in members)
        tc = sum(row["candidate_us"] for row in members)
        report["groups"][group] = {"baseline_us": tb, "candidate_us": tc, "speedup": tb / tc}
    totals = report["groups"]["all"]
    report["reward"] = max(0.0, 1 - totals["candidate_us"] / totals["baseline_us"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--split", choices=("all", "dev", "holdout-preview"), default="all")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**53)
    result = evaluate(args.task, args.candidate, args.device, seed, args.split)
    if args.report:
        args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    main()

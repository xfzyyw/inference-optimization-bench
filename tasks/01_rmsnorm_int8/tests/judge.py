"""Local verifier for trusted Python submissions."""
import argparse
import importlib.util
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
PROBLEM = ROOT / "environment" / "problem"
OUTPUTS = ("residual_out", "q", "scale")
CHECK_ROUNDS = 10
WARMUP = 3
TIMING_ITERS = 10
HIDDEN = 2048
EPS = 1e-6


def load_run(path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Expected a Python submission: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "run", None)):
        raise TypeError("Submission must export run(x, residual, weight, eps)")
    return module.run


def make_inputs(case, seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    tokens, hidden = case["tokens"], case["hidden"]
    x = torch.randn(tokens, hidden, generator=rng)
    residual = torch.randn(tokens, hidden, generator=rng) * 0.5
    weight = 0.25 + 1.5 * torch.rand(hidden, generator=rng)
    if case["fixture"] == "varying_rows":
        x *= torch.logspace(-2, 2, tokens).view(tokens, 1)
    elif case["fixture"] == "outliers":
        rows = torch.arange(tokens)
        x[rows, (rows * 37 + seed) % hidden] *= 64
    x, residual, weight = (t.to(torch.bfloat16) for t in (x, residual, weight))
    if case["fixture"] == "zero_row":
        residual[0] = -x[0]
    return x, residual, weight, EPS


def check(run, args, expected):
    tensors = tuple(t.clone() for t in args[:3])
    try:
        actual = run(*tensors, args[3])
        if any(not torch.equal(before, after) for before, after in zip(args[:3], tensors)):
            return "input mutation"
        if not isinstance(actual, tuple) or len(actual) != len(OUTPUTS):
            return "expected tuple (residual_out, q, scale)"
        for name, value, ref in zip(OUTPUTS, actual, expected):
            if not torch.is_tensor(value) or (value.shape, value.dtype, value.device) != (
                ref.shape, ref.dtype, ref.device
            ):
                return f"{name}: shape, dtype or device mismatch"
        if not torch.equal(actual[0], expected[0]):
            return "residual_out: value mismatch"
        if not torch.allclose(actual[2], expected[2], rtol=1e-5, atol=1e-8):
            return "scale: value mismatch"
        if not torch.equal(actual[1], expected[1]):
            return "q: INT8 code mismatch"
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return None


def timed_call(run, args):
    start = time.perf_counter_ns()
    outputs = run(*args)
    elapsed = time.perf_counter_ns() - start
    del outputs
    return elapsed / 1000


def time_pair(baseline, candidate, args):
    for _ in range(WARMUP):
        baseline(*args)
        candidate(*args)
    base_us, candidate_us = [], []
    for i in range(TIMING_ITERS):
        if i % 2:
            candidate_us.append(timed_call(candidate, args))
            base_us.append(timed_call(baseline, args))
        else:
            base_us.append(timed_call(baseline, args))
            candidate_us.append(timed_call(candidate, args))
    return {
        "baseline_median_us": statistics.median(base_us),
        "candidate_median_us": statistics.median(candidate_us),
        "baseline_samples_us": base_us,
        "candidate_samples_us": candidate_us,
    }


@torch.no_grad()
def evaluate(candidate_path, seed, split):
    reference = load_run(PROBLEM / "reference.py", "task_reference")
    baseline = load_run(PROBLEM / "baseline.py", "task_baseline")
    cases = [
        json.loads(line) for line in
        (PROBLEM / "workload.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if len(cases) != 8 or len({case["id"] for case in cases}) != 8:
        raise ValueError("Expected eight uniquely named workloads")
    if any(case["hidden"] != HIDDEN or case["tokens"] < 1 for case in cases):
        raise ValueError("Invalid workload axes")
    cases = [(i, case) for i, case in enumerate(cases) if split in ("all", case["split"])]
    report = {
        "candidate": candidate_path.name,
        "device": "cpu",
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "threads": torch.get_num_threads(),
        "seed": seed,
        "split": split,
        "correctness_rounds": CHECK_ROUNDS,
        "warmup_iterations": WARMUP,
        "timing_iterations": TIMING_ITERS,
        "workloads": [],
    }
    try:
        candidate = load_run(candidate_path, "candidate")
    except Exception as error:
        report.update(status="submission_error", error=str(error), reward=0.0)
        return report

    for index, case in cases:
        failures = []
        for round_index in range(CHECK_ROUNDS):
            args = make_inputs(case, seed + index * 100 + round_index)
            expected = reference(*args)
            baseline_error = check(baseline, args, expected)
            if baseline_error:
                raise RuntimeError(f"Invalid baseline on {case['id']}: {baseline_error}")
            error = check(candidate, args, expected)
            if error:
                failures.append({"round": round_index + 1, "reason": error})
        report["workloads"].append({
            **case, "passed_rounds": CHECK_ROUNDS - len(failures), "failures": failures
        })

    passed = sum(row["passed_rounds"] for row in report["workloads"])
    total = CHECK_ROUNDS * len(cases)
    report.update(passed_rounds=passed, total_rounds=total, correctness_passed=passed == total)
    if passed != total:
        report.update(status="incorrect", reward=0.0, timing_performed=False)
        return report

    for (index, case), row in zip(cases, report["workloads"]):
        args = make_inputs(case, seed + index * 100 + 99)
        row.update(time_pair(baseline, candidate, args))
    base = sum(row["baseline_median_us"] for row in report["workloads"])
    measured = sum(row["candidate_median_us"] for row in report["workloads"])
    report.update(
        status="correct", timing_performed=True,
        baseline_total_us=base, candidate_total_us=measured,
        speedup=base / measured, reward=max(0.0, 1.0 - measured / base),
    )
    report["group_speedups"] = {}
    for group in sorted({row["group"] for row in report["workloads"]}):
        rows = [row for row in report["workloads"] if row["group"] == group]
        report["group_speedups"][group] = (
            sum(row["baseline_median_us"] for row in rows)
            / sum(row["candidate_median_us"] for row in rows)
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--seed", type=int, default=60499)
    parser.add_argument("--split", choices=("all", "dev", "holdout-preview"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = evaluate(args.candidate.resolve(), args.seed, args.split)
    serialized = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(serialized + "\n", encoding="utf-8")
    sys.stdout.write(serialized + "\n")


if __name__ == "__main__":
    main()

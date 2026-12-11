"""Calibrate the eight original workloads on CUDA with native or Torch paths."""
import argparse
import importlib.util
import json
import statistics
from pathlib import Path

import torch


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(actual, expected):
    r, q, s = actual
    rr, qr, sr = expected
    assert (r.shape, r.dtype) == (rr.shape, rr.dtype)
    assert (q.shape, q.dtype) == (qr.shape, qr.dtype)
    assert (s.shape, s.dtype) == (sr.shape, sr.dtype)
    diff = (q.to(torch.int16) - qr.to(torch.int16)).abs()
    dequant = q.float() * s
    reference = qr.float() * sr
    zero = (rr == 0).all(dim=1)
    positive = sr > 0
    scale_relative = torch.where(positive, (s - sr).abs() / sr.clamp_min(1e-30), 0)
    return {
        "residual_equal": torch.equal(r, rr),
        "int8_mismatch_count": (diff != 0).sum().item(),
        "int8_elements": q.numel(),
        "int8_max_code_delta": diff.max().item(),
        "scale_max_abs": (s - sr).abs().max().item(),
        "scale_max_relative_nonzero": scale_relative.max().item(),
        "scale_min": s.min().item(),
        "scale_nonfinite": (~torch.isfinite(s)).sum().item(),
        "zero_rows": zero.sum().item(),
        "zero_row_scales": s[zero].flatten().unique().cpu().tolist(),
        "zero_row_nonzero_codes": (q[zero] != 0).sum().item(),
        "dequant_rmse": (dequant - reference).square().mean().sqrt().item(),
        "dequant_rel_l2": (
            (dequant - reference).norm() / reference.norm().clamp_min(1e-12)
        ).item(),
    }


def native_reference(x, residual, weight, eps):
    residual_out = (x.float() + residual.float()).to(x.dtype)
    summed = residual_out.float()
    inverse_rms = torch.rsqrt(summed.square().mean(dim=1, keepdim=True) + eps)
    normalized = (summed * inverse_rms * weight.float()).to(weight.dtype).float()
    peak = normalized.abs().amax(dim=1, keepdim=True)
    inverse_scale = torch.where(peak == 0, 0, 127 / peak)
    q = (normalized * inverse_scale).round().clamp(-128, 127).to(torch.int8)
    return residual_out, q, peak / 127


def capture(run, repeats):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for i in range(repeats):
            run(i)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(repeats):
            run(i)
    return graph


def first(residual, q, scale):
    return residual[0], q[0], scale[0]


def native_paths(x, residual, weight, eps, repeats, include_triton):
    ops = torch.ops._C
    work_x = torch.empty((repeats, *x.shape), dtype=x.dtype, device=x.device)
    work_r = torch.empty_like(work_x)
    q = torch.empty_like(work_x, dtype=torch.int8)
    scale = torch.empty((*work_x.shape[:2], 1), device=x.device, dtype=torch.float32)

    def reset():
        work_x.copy_(x)
        work_r.copy_(residual)

    def unfused(i):
        ops.fused_add_rms_norm(work_x[i], work_r[i], weight, eps)
        ops.dynamic_scaled_int8_quant(q[i], work_x[i], scale[i], None)

    def vllm_fused(i):
        ops.rms_norm_dynamic_per_token_quant(
            q[i], work_x[i], weight, scale[i], eps, None, work_r[i]
        )

    paths = {"vllm_unfused": unfused, "vllm_fused_cuda": vllm_fused}
    if include_triton:
        from native_fusion import fused, quant_only

        def triton_fused(i):
            fused(work_x[i], work_r[i], weight, eps, q[i], scale[i])

        def triton_quant_only(i):
            ops.fused_add_rms_norm(work_x[i], work_r[i], weight, eps)
            quant_only(work_x[i], q[i], scale[i])

        paths["triton_fused"] = triton_fused
        paths["triton_quant_only"] = triton_quant_only
    return reset, paths, lambda: first(work_r, q, scale)


def torch_paths(x, residual, weight, eps, cpu_pack):
    local = {}
    baseline = load(cpu_pack / "environment/problem/baseline.py").run
    candidate = load(cpu_pack / "solution/correct.py").run

    def wrap(name, run):
        def call(_):
            local[name] = run(x, residual, weight, eps)
        return call

    return lambda: None, {
        "torch_cuda_baseline": wrap("base", baseline),
        "torch_cuda_candidate": wrap("candidate", candidate),
    }, local


def summarize(rows, names, baseline):
    groups = {}
    for group in sorted({c["group"] for c in rows} | {"all"}):
        selected = [c for c in rows if group in ("all", c["group"])]
        totals = {name: sum(c["latency_us"][name] for c in selected) for name in names}
        groups[group] = {
            "tokens": [c["tokens"] for c in selected],
            "sum_of_medians_us": totals,
            "speedup_vs_baseline": {name: totals[baseline] / value for name, value in totals.items()},
        }
    return groups


@torch.inference_mode()
def run(args):
    if args.mode == "native":
        import vllm
        import vllm._custom_ops  # Registers the CUDA operations.
        import triton
        versions = {"vllm": vllm.__version__, "triton": triton.__version__}
        baseline_name = "vllm_unfused"
    else:
        versions = {}
        baseline_name = "torch_cuda_baseline"
    cpu_judge = load(args.cpu_pack / "tests/judge.py")
    cpu_ref = load(args.cpu_pack / "environment/problem/reference.py").run
    workload_path = args.cpu_pack / "environment/problem/workload.jsonl"
    cases = [json.loads(line) for line in workload_path.read_text(encoding="utf-8").splitlines()]
    rows = []
    for index, case in enumerate(cases):
        repeats = min(64, max(4, 16384 // case["tokens"]))
        for check_round in range(10):
            inputs = cpu_judge.make_inputs(case, 60499 + index * 100 + check_round)
            x, residual, weight = (t.cuda() for t in inputs[:3])
            eps = inputs[3]
            if args.mode == "native":
                reset, paths, output = native_paths(x, residual, weight, eps, 1, not args.no_triton)
                actuals = {}
                for name, path in paths.items():
                    reset()
                    path(0)
                    actuals[name] = tuple(t.clone() for t in output())
            else:
                reset, paths, output = torch_paths(x, residual, weight, eps, args.cpu_pack)
                for path in paths.values():
                    path(0)
                actuals = dict(zip(paths, output.values()))
            if check_round == 0:
                checks = {name: [] for name in actuals}
                pilot = []
                reference_checks = []
            for name, result in actuals.items():
                checks[name].append(compare(result, actuals[baseline_name]))
            pilot.append(compare(actuals[baseline_name], cpu_ref(x, residual, weight, eps)))
            if args.mode == "native":
                reference_checks.append(compare(
                    actuals[baseline_name], native_reference(x, residual, weight, eps)
                ))
        del actuals, result, paths, output, reset

        inputs = cpu_judge.make_inputs(case, 60499 + index * 100 + 99)
        x, residual, weight = (t.cuda() for t in inputs[:3])
        if args.mode == "native":
            reset, paths, _ = native_paths(x, residual, weight, eps, repeats, not args.no_triton)
        else:
            reset, paths, _ = torch_paths(x, residual, weight, eps, args.cpu_pack)
        graphs = {}
        for name, path in paths.items():
            reset()
            graphs[name] = capture(path, repeats)
        samples = {name: [] for name in paths}
        order = list(graphs)
        for window in range(15):
            offset = window % len(order)
            for name in order[offset:] + order[:offset]:
                reset()
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                start.record()
                graphs[name].replay()
                stop.record()
                stop.synchronize()
                samples[name].append(start.elapsed_time(stop) * 1000 / repeats)
        row = {
            **case, "calls_per_graph": repeats, "windows": 15,
            "latency_us": {name: statistics.median(v) for name, v in samples.items()},
            "raw_latency_us": samples, "numerics_vs_baseline": checks,
            "baseline_vs_cpu_contract": pilot,
            "baseline_vs_native_math_reference": reference_checks,
        }
        rows.append(row)
        print(case["id"], row["latency_us"], flush=True)
        del graphs, paths, reset, path, _
        torch.cuda.synchronize()
    return {
        "mode": args.mode, "gpu": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "torch": str(torch.__version__), **versions,
        "baseline": baseline_name, "rows": rows,
        "groups": summarize(rows, rows[0]["latency_us"], baseline_name),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("native", "torch"), required=True)
    parser.add_argument("--no-triton", action="store_true", help="Time only the native vLLM paths")
    parser.add_argument("--cpu-pack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    torch.set_num_threads(1)
    result = run(options)
    options.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

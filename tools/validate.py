"""Re-run the CPU controls and optional CUDA candidate checks for the new tasks."""
import argparse
import json
from pathlib import Path

import torch

from judge import ROOT, TASKS, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--task", action="append", choices=TASKS, help="validate only the selected task (repeatable)")
    options = parser.parse_args()
    torch.set_num_threads(1)
    for task in options.task or TASKS:
        root = ROOT / "tasks" / task
        for device in (("cpu", "cuda") if options.cuda else ("cpu",)):
            names = ("correct", "wrong", "slow") if device == "cpu" else ("correct", "wrong")
            for name in names:
                report = evaluate(task, root / "solution" / f"{name}.py", device, 60499)
                output = root / "results" / f"{device}_{name}.json"
                output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                if name == "wrong":
                    assert report["passed"] < report["total"] and report["reward"] == 0 and "groups" not in report, output
                else:
                    assert report["passed"] == report["total"] == 80, output
                    if name == "slow":
                        assert report["reward"] == 0 and report["groups"]["all"]["speedup"] < 1, output
                print(task, device, name, report["passed"], report["reward"],
                      report.get("groups", {}).get("all", {}), flush=True)


if __name__ == "__main__":
    main()

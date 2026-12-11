"""Run the three known controls through the same grader and check reward behavior."""
import json
import math
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main():
    RESULTS.mkdir(exist_ok=True)
    reports = {}
    for candidate in ("correct", "wrong", "slow"):
        output = RESULTS / f"{candidate}.json"
        subprocess.run([
            sys.executable, "-B", str(ROOT / "tests" / "judge.py"),
            "--candidate", str(ROOT / "solution" / f"{candidate}.py"),
            "--report", str(output),
        ], check=True, stdout=subprocess.DEVNULL)
        reports[candidate] = json.loads(output.read_text(encoding="utf-8"))

    good, wrong, slow = (reports[key] for key in ("correct", "wrong", "slow"))
    assert good["passed_rounds"] == good["total_rounds"] == 80, good["status"]
    assert good["timing_performed"] and good["reward"] > 0, good
    assert wrong["passed_rounds"] < wrong["total_rounds"] == 80, wrong
    assert wrong["status"] == "incorrect" and wrong["reward"] == 0, wrong
    assert not wrong["timing_performed"], wrong
    assert any(
        row["id"] == "w02_t64" and len(row["failures"]) == 10
        and all(failure["reason"] == "scale: value mismatch" for failure in row["failures"])
        for row in wrong["workloads"]
    ), wrong
    assert slow["passed_rounds"] == slow["total_rounds"] == 80, slow["status"]
    assert slow["candidate_total_us"] > slow["baseline_total_us"] and slow["reward"] == 0, slow
    for report in (good, slow):
        expected = max(0.0, 1.0 - report["candidate_total_us"] / report["baseline_total_us"])
        assert math.isclose(expected, report["reward"], abs_tol=1e-12), report
    summary = [
        {key: report.get(key) for key in (
            "candidate", "status", "passed_rounds", "total_rounds",
            "baseline_total_us", "candidate_total_us", "speedup", "reward"
        )}
        for report in reports.values()
    ]
    text = json.dumps({"validation": "passed", "submissions": summary}, indent=2) + "\n"
    (RESULTS / "summary.json").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()

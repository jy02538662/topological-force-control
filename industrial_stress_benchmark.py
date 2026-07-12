"""Industrial stress benchmark for the Topological Embodied Loop.

This is separate from the polished demo benchmark. It keeps the same controller
but samples a harder industrial distribution: tighter clearances, higher contact
gain, more sensor noise/slip, and broader hole variation.

Usage:
    py industrial_stress_benchmark.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from statistics import mean, median

from src.domain_randomization import sample_industrial_domain
from src.physics_env import PhysicsKeyInsert

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT_PATH = RESULTS / "industrial_stress_results.json"


def run_strategy(strategy: str, n_seeds: int = 100, max_steps: int = 600) -> dict:
    successes = 0
    failures = 0
    timeouts = 0
    forces: list[float] = []
    steps_list: list[int] = []
    failed_seeds: list[int] = []
    timeout_seeds: list[int] = []

    for seed in range(n_seeds):
        env = PhysicsKeyInsert(sample_industrial_domain(seed), strategy)
        max_force = 0.0
        last = None
        for step in range(max_steps):
            last = env.step()
            max_force = max(max_force, last.fz)
            if last.success or last.failed:
                break
        assert last is not None
        if last.success:
            successes += 1
        elif last.failed:
            failures += 1
            failed_seeds.append(seed)
        else:
            timeouts += 1
            timeout_seeds.append(seed)
        forces.append(max_force)
        steps_list.append(step)

    return {
        "strategy": strategy,
        "successes": successes,
        "failures": failures,
        "timeouts": timeouts,
        "success_rate": round(successes / n_seeds * 100, 1),
        "failure_rate": round(failures / n_seeds * 100, 1),
        "timeout_rate": round(timeouts / n_seeds * 100, 1),
        "mean_max_force": round(mean(forces), 1),
        "median_max_force": round(median(forces), 1),
        "max_force": round(max(forces), 1),
        "median_steps": int(median(steps_list)),
        "failed_seeds": failed_seeds,
        "timeout_seeds": timeout_seeds,
    }


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    print("=" * 72)
    print("Industrial Stress Benchmark")
    print("  tighter clearance, higher contact gain, more noise/slip")
    print("=" * 72)
    t0 = time.time()
    results = {
        "hard_push": run_strategy("hard_push"),
        "topology": run_strategy("spiral_topo"),
    }
    elapsed = time.time() - t0

    for name, result in results.items():
        print(f"\n{name}")
        print(f"  success: {result['success_rate']}% ({result['successes']}/100)")
        print(f"  failure: {result['failure_rate']}% ({result['failures']}/100)")
        print(f"  timeout: {result['timeout_rate']}% ({result['timeouts']}/100)")
        print(f"  mean max force: {result['mean_max_force']}N")
        print(f"  median max force: {result['median_max_force']}N")
        print(f"  max force: {result['max_force']}N")
        print(f"  median steps: {result['median_steps']}")
        if result["timeout_seeds"]:
            print(f"  timeout seeds: {result['timeout_seeds'][:20]}")

    output = {
        "benchmark": "industrial_stress",
        "n_seeds": 100,
        "max_steps": 600,
        "elapsed_sec": round(elapsed, 1),
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(output, indent=2))
    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()

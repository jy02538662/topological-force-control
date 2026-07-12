# Contributing

Thanks for your interest in this project.

This repository is source-available for non-commercial research, education, and evaluation. Contributions are welcome if they align with the license and the project goal: zero-training, force-safe industrial insertion control.

## Scope

Good contributions include:

- bug fixes;
- clearer benchmarks;
- additional MuJoCo stress-test scenarios;
- safer contact handling;
- documentation improvements;
- hardware validation notes or scripts.

Please avoid:

- adding heavyweight training as the main path;
- optimizing for a single demo seed;
- weakening safety thresholds only to improve success rate;
- adding commercial integrations without a separate license agreement.

## Development checks

Before submitting changes, run:

```bash
py run_demo.py
py industrial_stress_benchmark.py
```

Expected headline results should remain close to:

```text
Industrial stress topology: >= 90% success, 0 hard failures
Hard push baseline: high jam/failure rate
```

## License reminder

By contributing, you agree that your contribution is provided under the repository's non-commercial source-available license unless a separate written agreement exists.

"""Verify stored metrics and regenerate the study's tables and figures."""

import csv
from pathlib import Path

import numpy as np

from .data import trajectory_metrics
from .models import HEAD_LABELS, HEADS
from .navigation import PRIMARY_CONDITIONS, SENSITIVITY_CONDITIONS
from .training import SEEDS, load_json


def study_records(root):
    tuning = sorted((root / "runs").glob("tune_*/metrics.json"))
    trajectory = sorted((root / "runs").glob("final_*/metrics.json"))
    navigation = sorted((root / "navigation").glob("*/result.json"))
    counts = tuple(map(len, (tuning, trajectory, navigation)))
    if counts != (18, 36, 18):
        raise ValueError(f"Expected 18 tuning, 36 trajectory and 18 navigation records; got {counts}")
    return tuning, trajectory, navigation


def require(condition, context):
    if not condition:
        raise ValueError(f"Result verification failed: {context}")


def verify_rollout(path, expected):
    with np.load(path) as trace:
        success, collision = trace["success"], trace["collision"]
        require(len(success) == 128, path)
        require(not (success & collision).any(), path)
        lengths = np.linalg.norm(np.diff(trace["trajectory"], axis=0), axis=-1).sum(axis=0)
        actual = dict(success=success.mean(), collision=collision.mean(),
                      timeout=(~(success | collision)).mean(), path_length=lengths.mean())
        for key, value in actual.items():
            require(np.isclose(value, expected[key]), f"{path}: {key}")


def verify(root: Path):
    """Recompute geometry/rates from the archived predictions and replay traces."""
    tuning, trajectory, navigation = study_records(root)
    selected = load_json(root / "selection.json")
    require(set(selected) == set(HEADS), "selected heads")
    for head in HEADS:
        candidates = [
            load_json(path) for path in tuning if path.parent.name.startswith(f"tune_{head}_")
        ]
        require(len(candidates) == 3, f"{head}: candidate count")
        best = min(candidates, key=lambda row: row["validation"]["energy_score"])
        require(best == selected[head], f"{head}: selected configuration")
    for path in trajectory:
        record = load_json(path)
        for key in ("steps", "beta", "temperature"):
            require(record[key] == selected[record["head"]][key], f"{path}: {key}")
        best = min(load_json(path.parent / "history.json"), key=lambda row: row["energy_score"])
        require(best["step"] == record["selected_step"], f"{path}: checkpoint")
        with np.load(path.parent / "test_samples.npz") as trace:
            metrics = trajectory_metrics(trace["pred"], trace["geom"])
        valid = metrics["valid"].reshape(-1, 16)
        side = metrics["side"].reshape(-1, 16)
        both = (valid & (side > 0)).any(axis=1) & (valid & (side < 0)).any(axis=1)
        require(len(valid) == 128 and np.isclose(valid.mean(), record["test"]["valid"]), path)
        require(np.isclose(both.mean(), record["test"]["both_modes"]), f"{path}: coverage")
        require(np.isclose(metrics["endpoint"].mean(), record["test"]["endpoint"]), f"{path}: endpoint")
    for path in navigation:
        record = load_json(path)
        best = max(load_json(path.parent / "history.json"), key=lambda row: row["success"])
        require(best["step"] == record["selected_step"], f"{path}: checkpoint")
        require(best["success"] == record["validation"], f"{path}: validation")
        # Only head settings transfer; navigation has its own fixed budget.
        for key in ("beta", "temperature"):
            require(record["config"][key] == selected[record["head"]][key], f"{path}: {key}")
        for _, noise in PRIMARY_CONDITIONS:
            verify_rollout(path.parent / f"rollout_noise_{noise}.npz", record[f"test_noise_{noise}"])
        sensitivity = load_json(path.parent / "sensitivity.json")
        require(len(sensitivity) == len(SENSITIVITY_CONDITIONS), f"{path}: sensitivity conditions")
        for row, (prefix, noise) in zip(sensitivity, SENSITIVITY_CONDITIONS):
            require((row["prefix"], row["noise"]) == (prefix, noise), f"{path}: sensitivity")
            verify_rollout(path.parent / f"stress_p{prefix}_noise{noise}.npz", row)
    print("Verified 18 tuning records, 36 trajectory runs, and 11,520 execution episodes.")


def read_results(root):
    _, trajectory, navigation = study_records(root)
    trajectories = [load_json(path) for path in trajectory]
    rollouts = [load_json(path) for path in navigation]
    sensitivity = [row for path in navigation for row in load_json(path.parent / "sensitivity.json")]
    return trajectories, rollouts, sensitivity


def aggregate(root):
    """Build one summary row per head, with sample standard deviation."""
    trajectories, rollouts, sensitivity = read_results(root)
    rows = []
    for head in HEADS:
        single = sorted((row for row in trajectories if row["head"] == head and row["single"]),
                        key=lambda row: row["seed"])
        paired = sorted((row for row in trajectories if row["head"] == head and not row["single"]),
                        key=lambda row: row["seed"])
        closed = sorted((row for row in rollouts if row["head"] == head), key=lambda row: row["seed"])
        for records in (single, paired, closed):
            require(tuple(row["seed"] for row in records) == SEEDS, f"{head}: training seeds")
        entries = {
            "single_valid": [row["test"]["valid"] for row in single],
            "multi_valid": [row["test"]["valid"] for row in paired],
            "both_modes": [row["test"]["both_modes"] for row in paired],
            "energy_score": [row["test"]["energy_score"] for row in paired],
            "closed_loop": [row["test_noise_0.0"]["success"] for row in closed],
            "perturbed": [row["test_noise_0.01"]["success"] for row in closed],
        }
        for prefix, noise in SENSITIVITY_CONDITIONS:
            entries[f"prefix_{prefix}_noise_{noise}"] = [
                row["success"] for row in sensitivity
                if (row["head"], row["prefix"], row["noise"]) == (head, prefix, noise)
            ]
        row = dict(head=head)
        for key, values in entries.items():
            require(len(values) == len(SEEDS), f"{head}: {key} has missing results")
            row[key] = float(np.mean(values))
            row[key + "_sd"] = float(np.std(values, ddof=1))
        rows.append(row)
    return rows


def draw_routes(root, output, *, closed_loop):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    for head, name, axis in zip(HEADS, HEAD_LABELS, axes.flat):
        if closed_loop:
            path = root / "navigation" / f"{head}_s0" / "rollout_noise_0.01.npz"
        else:
            path, = (root / "runs").glob(f"final_{head}_s0_*_single0/test_samples.npz")
        with np.load(path) as data:
            geometry = data["geom"][0]
            axis.add_patch(plt.Circle(geometry[4:6], geometry[6], color="gray"))
            if closed_loop:
                axis.plot(*data["trajectory"][:, 0].T, "o-", markersize=3, linewidth=1)
                name += f" | success={bool(data['success'][0])}"
            else:
                for sample in data["pred"][:16]:
                    route = np.vstack([geometry[:2], (sample + 1) / 2])
                    axis.plot(*route.T, alpha=0.3, linewidth=1)
                axis.scatter(*geometry[:2], color="tab:blue", s=15)
            axis.scatter(*geometry[2:4], color="tab:green", s=25)
            axis.set(xlim=(0, 1), ylim=(0.1, 0.9), title=name, aspect="equal")
            axis.axis("off")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def report(root: Path, output: Path):
    """Write a CSV summary and the two paper figures from the recorded traces."""
    import matplotlib

    matplotlib.use("Agg")
    rows = aggregate(root)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    draw_routes(root, figures / "samples.png", closed_loop=False)
    draw_routes(root, figures / "closed_loop.png", closed_loop=True)
    print(f"Wrote summary and figures to {output}")

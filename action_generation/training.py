"""Train, validate, and evaluate each policy using the fixed study protocol."""

import json
from pathlib import Path
import time

import numpy as np
import torch

from . import navigation, trajectory
from .data import trajectory_dataset
from .models import HEADS, Policy

SEEDS = (0, 1, 2)
BATCH_SIZE = 64


def load_json(path):
    return json.loads(path.read_text())


def save_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")


def training_step(policy, optimizer, dataset):
    policy.train()
    indices = torch.randint(len(dataset), (BATCH_SIZE,))
    loss = policy.loss(*dataset.batch(indices))
    if not torch.isfinite(loss):
        raise RuntimeError("Training loss became non-finite")
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1)
    optimizer.step()
    return loss.item()


def fit(policy, dataset, validate, path, steps, check_every, criterion, *, maximize=False):
    """Keep the best validation checkpoint; ties retain the earlier one."""
    optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-4, weight_decay=1e-4)
    best = float("-inf") if maximize else float("inf")
    history = []
    for step in range(1, steps + 1):
        loss = training_step(policy, optimizer, dataset)
        if step % check_every != 0 and step != steps:
            continue
        policy.eval()
        metrics = validate(policy)
        history.append(dict(step=step, loss=loss, **metrics))
        score = metrics[criterion]
        improved = score > best if maximize else score < best
        if improved:
            best = score
            torch.save(dict(state_dict=policy.state_dict(), step=step), path / "best.pt")
        if maximize:
            print(path.name, history[-1], flush=True)
    checkpoint = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    policy.load_state_dict(checkpoint["state_dict"])
    return checkpoint["step"], history


def trajectory_run(root, head, seed, steps, beta, temperature, *, single=False, phase="tune"):
    name = f"{phase}_{head}_s{seed}_n{steps}_b{beta}_t{temperature}_single{int(single)}"
    path = root / "runs" / name
    if (path / "metrics.json").is_file():
        return load_json(path / "metrics.json")
    path.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    train = trajectory_dataset("train", single=single)
    val = trajectory_dataset("val", single=single)
    policy = Policy(head, beta=beta, temperature=temperature)

    def validate(model):
        return trajectory.evaluate(model, val, paired=not single)[0]

    start = time.perf_counter()
    selected, history = fit(policy, train, validate, path, steps, 500, "energy_score")
    record = dict(
        head=head, seed=seed, beta=beta, temperature=temperature, single=single,
        steps=steps, selected_step=selected, validation=validate(policy),
        seconds=time.perf_counter() - start,
    )
    if phase == "final":
        test = trajectory_dataset("test", single=single)
        record["test"], raw = trajectory.evaluate(policy, test, paired=not single)
        np.savez_compressed(path / "test_samples.npz", **raw)
    save_json(path / "history.json", history)
    save_json(path / "metrics.json", record)
    print(name, record, flush=True)
    return record


def candidate_configs(head):
    """Return (updates, KL weight, sampling temperature) for three candidates."""
    if head == "cvae":
        return [(4000, beta, 1.0) for beta in (0.01, 0.1, 0.5)]
    if head == "ar":
        return [(4000, 0.01, temp) for temp in (0.4, 0.7, 1.0)]
    return [(steps, 0.01, 1.0) for steps in (1000, 2000, 4000)]


def train_trajectories(root):
    """Select on validation scenes, then evaluate three independent training seeds."""
    selected = {}
    for head in HEADS:
        records = [trajectory_run(root, head, 0, *config) for config in candidate_configs(head)]
        selected[head] = min(records, key=lambda row: row["validation"]["energy_score"])
    save_json(root / "selection.json", selected)

    for head, config in selected.items():
        for single in (False, True):
            for seed in SEEDS:
                trajectory_run(
                    root, head, seed, config["steps"], config["beta"],
                    config["temperature"], single=single, phase="final",
                )


def navigation_run(root, head, seed, config, train, steps=4000):
    path = root / "navigation" / f"{head}_s{seed}"
    if (path / "result.json").is_file():
        return
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    policy = Policy(head, beta=config["beta"], temperature=config["temperature"])

    def validate(model):
        return navigation.evaluate(model)[0]

    start = time.perf_counter()
    selected, history = fit(policy, train, validate, path, steps, 1000, "success", maximize=True)
    record = dict(
        head=head, seed=seed, config=config, steps=steps, selected_step=selected,
        seconds=time.perf_counter() - start, validation=max(row["success"] for row in history),
    )
    for prefix, noise in navigation.PRIMARY_CONDITIONS:
        metrics, raw = navigation.evaluate(policy, "test", noise, 128, prefix)
        record[f"test_noise_{noise}"] = metrics
        np.savez_compressed(path / f"rollout_noise_{noise}.npz", **raw)
    save_json(path / "history.json", history)
    save_json(path / "result.json", record)
    print(path.name, record, flush=True)


def train_navigation(root):
    """Train and evaluate navigation heads using transferred hyperparameters."""
    selected = load_json(root / "selection.json")
    train = navigation.training_dataset()
    for head in HEADS:
        for seed in SEEDS:
            navigation_run(root, head, seed, selected[head], train)


def run_sensitivity(root):
    """Evaluate frozen policies under three exploratory execution conditions."""
    for head in HEADS:
        for seed in SEEDS:
            path = root / "navigation" / f"{head}_s{seed}"
            if (path / "sensitivity.json").is_file():
                continue
            config = load_json(path / "result.json")["config"]
            model = Policy(head, beta=config["beta"], temperature=config["temperature"])
            model.load_state_dict(
                torch.load(path / "best.pt", map_location="cpu", weights_only=True)["state_dict"]
            )
            model.eval()
            records = []
            for prefix, noise in navigation.SENSITIVITY_CONDITIONS:
                metrics, raw = navigation.evaluate(model, "test", noise, 128, prefix)
                records.append(dict(head=head, seed=seed, prefix=prefix, noise=noise, **metrics))
                np.savez_compressed(path / f"stress_p{prefix}_noise{noise}.npz", **raw)
            save_json(path / "sensitivity.json", records)


def reproduce(root: Path):
    train_trajectories(root)
    train_navigation(root)
    run_sensitivity(root)

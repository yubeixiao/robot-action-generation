"""Closed-loop navigation with noisy execution and explicit feedback intervals."""

import numpy as np
import torch

from .data import GOAL_TOLERANCE, ActionDataset, expert_route, render, trajectory_metrics
from .models import HORIZON

SCENE_SEEDS = {"train": 6401, "val": 6402, "test": 6403}
PRIMARY_CONDITIONS = ((1, 0.0), (1, 0.01))
SENSITIVITY_CONDITIONS = ((1, 0.03), (4, 0.0), (4, 0.03))
MAX_STEP = 0.08
STEP_LIMIT = 40


def scenes(split: str, count: int):
    """Sample geometry independently for each split."""
    generator = np.random.default_rng(SCENE_SEEDS[split])
    geometry = []
    for _ in range(count):
        y = generator.uniform(0.4, 0.6)
        geometry.append([
            generator.uniform(0.06, 0.12), y, generator.uniform(0.88, 0.94), y,
            generator.uniform(0.46, 0.54), y, generator.uniform(0.085, 0.115),
        ])
    return np.array(geometry)


def training_dataset():
    """Sample paired demonstrations and include small off-route offsets."""
    generator = np.random.default_rng(402)
    images, states, actions, geometries = [], [], [], []
    # The extra zero samples give both routes equal weight at the initial state.
    progress_values = [0, 0, 0.08, 0.16, 0.24, 0.32, 0.4, 0.48, 0.56, 0.64, 0.72, 0.8, 0.88]
    for geometry in scenes("train", 256):
        for progress in progress_values:
            for side in (-1, 1):
                position = expert_route(geometry, progress, side)
                if progress > 0:
                    position += generator.uniform(-0.015, 0.015, 2)
                targets = np.clip(progress + np.arange(1, HORIZON + 1) * 0.08, 0, 1)
                images.append(render(geometry, position, canvas_size=64))
                states.append(position * 2 - 1)
                actions.append(expert_route(geometry, targets, side) * 2 - 1)
                geometries.append(geometry)
    return ActionDataset.from_arrays(images, states, actions, geometries)


@torch.no_grad()
def evaluate(policy, split="val", noise=0.0, count=64, prefix=1, *, sampling_steps=32):
    """Execute the first prefix targets before asking for another chunk.

    Return aggregate metrics and raw traces. Evaluation resets the Torch
    sampling seed, as in the protocol used to produce the archived runs.
    """
    if not 1 <= prefix <= HORIZON:
        raise ValueError(f"prefix must be between 1 and {HORIZON}")
    geometry = scenes(split, count)
    position = geometry[:, :2].copy()
    active = np.ones(count, dtype=bool)
    success = np.zeros(count, dtype=bool)
    collision = np.zeros(count, dtype=bool)
    length = np.zeros(count)
    traces = [position.copy()]
    generator = np.random.default_rng(715)
    torch.manual_seed(18091)

    for step in range(0, STEP_LIMIT, prefix):
        batch = np.flatnonzero(active)
        if not len(batch):
            break
        images = np.array([render(geometry[i], position[i], canvas_size=64) for i in batch])
        image = torch.tensor(images).permute(0, 3, 1, 2).float() / 255
        state = torch.tensor(position[batch] * 2 - 1, dtype=torch.float32)
        chunk = (policy.sample(image, state, steps=sampling_steps).numpy() + 1) / 2
        for offset in range(min(prefix, STEP_LIMIT - step)):
            remaining = active[batch]
            indices = batch[remaining]
            if not len(indices):
                break
            current = position[indices]
            displacement = chunk[remaining, offset] - current
            distance = np.linalg.norm(displacement, axis=1)
            displacement *= np.minimum(1, MAX_STEP / np.maximum(distance, 1e-8))[:, None]
            new = current + displacement + generator.normal(0, noise, (len(indices), 2))
            segment_geometry = geometry[indices].copy()
            segment_geometry[:, :2] = current
            segment = trajectory_metrics(new[:, None] * 2 - 1, segment_geometry)
            hit = segment["collision"] | ((new < 0) | (new > 1)).any(axis=1)
            reached = np.linalg.norm(new - segment_geometry[:, 2:4], axis=1) < GOAL_TOLERANCE
            collision[indices] |= hit
            success[indices] |= reached & ~hit
            length[indices] += np.linalg.norm(new - current, axis=1)
            position[indices] = new
            active[indices[hit | reached]] = False
            traces.append(position.copy())

    metrics = dict(success=float(success.mean()), collision=float(collision.mean()),
                   timeout=float(active.mean()), path_length=float(length.mean()))
    return metrics, dict(geom=geometry, trajectory=np.array(traces), success=success, collision=collision)

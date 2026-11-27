"""Deterministic synthetic datasets and shared geometric checks."""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw

from .models import HORIZON

GOAL_TOLERANCE = 0.06


@dataclass
class ActionDataset:
    """Normalized observations, target chunks, and workspace geometry."""

    images: torch.Tensor
    states: torch.Tensor
    actions: torch.Tensor
    geometry: np.ndarray

    @classmethod
    def from_arrays(cls, images, states, actions, geometry, *, geometry_dtype=None):
        return cls(
            torch.tensor(np.asarray(images)).permute(0, 3, 1, 2).float() / 255,
            torch.tensor(np.asarray(states), dtype=torch.float32),
            torch.tensor(np.asarray(actions), dtype=torch.float32),
            np.asarray(geometry, dtype=geometry_dtype),
        )

    def __len__(self):
        return len(self.actions)

    def batch(self, indices):
        return self.images[indices], self.states[indices], self.actions[indices]


def render(geometry, position, canvas_size: int):
    """Render start/current position, goal, and the circular obstacle."""
    goal, center, radius = geometry[2:4], geometry[4:6], geometry[6]
    image = Image.new("RGB", (canvas_size, canvas_size), (245, 245, 245))
    draw = ImageDraw.Draw(image)
    x, y = center
    box = [(x - radius) * canvas_size, (y - radius) * canvas_size,
           (x + radius) * canvas_size, (y + radius) * canvas_size]
    draw.ellipse(box, fill=(70, 70, 70))
    marker = canvas_size // 32
    for point, color in ((position, (30, 80, 240)), (goal, (30, 200, 60))):
        x, y = point * canvas_size
        draw.ellipse([x - marker, y - marker, x + marker, y + marker], fill=color)
    return np.asarray(image.resize((32, 32), Image.Resampling.BILINEAR))


def expert_route(geometry, progress, side):
    """Map normalized route progress to workspace targets on a given side."""
    start_x, start_y, goal_x = geometry[:3]
    x = start_x + progress * (goal_x - start_x)
    y = start_y + side * 0.27 * np.sin(np.pi * progress)
    return np.stack([x, y], axis=-1)


def trajectory_dataset(split: str, *, single: bool = False):
    """Generate fixed scene splits for full-chunk learning and evaluation.

    Paired routes appear consecutively with identical observations. The test
    scenes use a separate generator seed rather than the training stream.
    """
    if split == "test":
        generator = np.random.default_rng(928244)
        first, last = 0, 128
    else:
        first, last = {"train": (0, 512), "val": (512, 640)}[split]
        generator = np.random.default_rng(271828)
    images, states, actions, geometries = [], [], [], []
    progress = np.arange(1, HORIZON + 1) / HORIZON
    for scene in range(last):
        center_y = generator.uniform(0.4, 0.6)
        center_x = generator.uniform(0.46, 0.54)
        radius = generator.uniform(0.085, 0.115)
        start = np.array([generator.uniform(0.06, 0.12), center_y])
        goal = np.array([generator.uniform(0.88, 0.94), center_y])
        if scene < first:
            continue
        geometry = np.array([*start, *goal, center_x, center_y, radius])
        image = render(geometry, start, canvas_size=128)
        for side in ((1,) if single else (-1, 1)):
            images.append(image)
            states.append(start * 2 - 1)
            actions.append(expert_route(geometry, progress, side) * 2 - 1)
            geometries.append(geometry)
    return ActionDataset.from_arrays(
        images, states, actions, geometries,
        geometry_dtype=np.float64 if split == "test" else np.float32,
    )


def trajectory_metrics(predictions, geometry):
    """Check entire line segments, workspace bounds, and goal distance.

    predictions: normalized targets [batch, horizon, 2].
    geometry: [start_x, start_y, goal_x, goal_y, center_x, center_y, radius].
    """
    targets = (predictions + 1) / 2
    start = geometry[:, :2]
    goal = geometry[:, 2:4]
    center = geometry[:, 4:6]
    radius = geometry[:, 6]
    segment_starts = np.concatenate([start[:, None], targets[:, :-1]], axis=1)
    segments = targets - segment_starts
    numerator = np.sum((center[:, None] - segment_starts) * segments, axis=-1)
    denominator = np.maximum(np.sum(segments * segments, axis=-1), 1e-12)
    projection = np.clip(numerator / denominator, 0, 1)
    nearest = segment_starts + projection[..., None] * segments
    clearance = np.linalg.norm(nearest - center[:, None], axis=-1).min(-1) - radius
    endpoint = np.linalg.norm(targets[:, -1] - goal, axis=-1)
    in_bounds = np.logical_and(targets >= 0, targets <= 1).all(axis=(1, 2))
    valid = (clearance > 0) & (endpoint < GOAL_TOLERANCE) & in_bounds
    side = np.sign((targets[:, :, 1] - center[:, None, 1]).sum(-1))
    return dict(valid=valid, collision=clearance <= 0, endpoint=endpoint, side=side)

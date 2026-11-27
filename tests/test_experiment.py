"""Check geometry, conditional objectives, execution, and recorded results."""

from pathlib import Path

import numpy as np
import pytest
import torch

from action_generation.data import expert_route, trajectory_dataset, trajectory_metrics
from action_generation.models import HEADS, Policy
from action_generation.navigation import evaluate, scenes
from action_generation.results import aggregate, verify


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    torch.set_num_threads(2)


def test_ambiguous_observation_has_two_valid_routes_but_invalid_mean():
    data = trajectory_dataset("test")
    assert torch.equal(data.images[::2], data.images[1::2])
    assert torch.equal(data.states[::2], data.states[1::2])
    routes = data.actions.numpy()
    assert trajectory_metrics(routes, data.geometry)["valid"].all()
    mean = (routes[::2] + routes[1::2]) / 2
    assert trajectory_metrics(mean, data.geometry[::2])["collision"].all()


def test_collision_between_targets_counts_even_when_endpoints_are_clear():
    geometry = np.array([[0.1, 0.5, 0.9, 0.5, 0.5, 0.5, 0.1]])
    target = np.array([[[0.9, 0.5]]])
    metrics = trajectory_metrics(target * 2 - 1, geometry)
    assert metrics["endpoint"][0] < 1e-8
    assert metrics["collision"][0]
    assert not metrics["valid"][0]


def test_navigation_scene_splits_are_disjoint():
    splits = [set(map(tuple, scenes(split, 128))) for split in ("train", "val", "test")]
    assert not splits[0] & splits[1]
    assert not splits[0] & splits[2]
    assert not splits[1] & splits[2]


def test_rollout_succeeds_with_valid_waypoints_and_stops_on_collision():
    class WaypointPolicy:
        def __init__(self, route):
            self.route = torch.tensor(route * 2 - 1, dtype=torch.float32)[None]

        def sample(self, image, state, steps):
            if len(self.route[0]) == 1:
                return self.route
            # At each call, pick the next waypoint to the right of the robot.
            index = torch.searchsorted(
                self.route[0, :, 0].contiguous(), state[0, 0] + 1e-5
            ).clamp(max=len(self.route[0]) - 1)
            return self.route[:, index : index + 1]

    geometry = scenes("test", 1)[0]
    route = expert_route(geometry, np.arange(1, 41) / 40, side=1)
    clean, _ = evaluate(WaypointPolicy(route), "test", count=1)
    straight, _ = evaluate(WaypointPolicy(geometry[None, 2:4]), "test", count=1)
    assert clean["success"] == 1.0
    assert straight["collision"] == 1.0
    assert straight["success"] == 0.0


@pytest.mark.parametrize("head", HEADS)
def test_action_head_updates_and_samples(head):
    torch.manual_seed(0)
    data = trajectory_dataset("val")
    image, state, actions = data.batch(slice(0, 4))
    model = Policy(head)
    loss = model.loss(image, state, actions)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())
    model.eval()
    samples = model.sample(image, state, steps=2)
    assert samples.shape == actions.shape
    assert torch.isfinite(samples).all()
    assert (samples.abs() <= 1).all()


def test_results_match_recorded_episode_outcomes():
    root = Path(__file__).resolve().parents[1] / "results" / "recorded"
    verify(root)
    regression = aggregate(root)[0]
    assert regression["multi_valid"] == 0
    assert regression["closed_loop"] == 1
    assert regression["prefix_4_noise_0.0"] == pytest.approx(0.5625)

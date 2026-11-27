"""Open-loop sampling and metrics for single- and paired-route scenes."""

import numpy as np
import torch

from .data import ActionDataset, trajectory_metrics


@torch.no_grad()
def evaluate(policy, dataset: ActionDataset, *, paired, samples=16, sampling_steps=32):
    """Score a batch of complete chunks without stepping the environment.

    For paired scenes use one observation per scene and both expert targets.
    Fork the random state so validation does not change training randomness.
    """
    stride = 2 if paired else 1
    indices = np.arange(0, len(dataset), stride)
    with torch.random.fork_rng():
        torch.manual_seed(48181)
        predictions = []
        for batch in np.array_split(indices, min(8, len(indices))):
            features = policy.encoder(dataset.images[batch], dataset.states[batch])
            features = features.repeat_interleave(samples, dim=0)
            chunks = policy.sample_features(features, steps=sampling_steps)
            predictions.append(chunks.reshape(len(batch), samples, -1))
        flat = torch.cat(predictions)
        distance = torch.linalg.vector_norm(flat - dataset.actions[indices, None].flatten(2), dim=-1)
        reference_term = distance.mean(dim=1)
        if paired:
            other = dataset.actions[indices + 1, None].flatten(2)
            second_term = torch.linalg.vector_norm(flat - other, dim=-1).mean(dim=1)
            reference_term = (reference_term + second_term) / 2
        sample_term = torch.cdist(flat, flat).sum((1, 2)) / (samples * (samples - 1))
        energy_score = (reference_term - 0.5 * sample_term).mean().item()

    predictions = flat.reshape(-1, dataset.actions.shape[1], 2).numpy()
    geometry = np.repeat(dataset.geometry[indices], samples, axis=0)
    metrics = trajectory_metrics(predictions, geometry)
    valid = metrics["valid"].reshape(-1, samples)
    side = metrics["side"].reshape(-1, samples)
    covers_both = (valid & (side > 0)).any(axis=1) & (valid & (side < 0)).any(axis=1)
    result = dict(
        energy_score=energy_score,
        valid=float(valid.mean()),
        both_modes=float(covers_both.mean()),
        endpoint=float(metrics["endpoint"].mean()),
    )
    return result, dict(pred=predictions, geom=geometry)

"""Command line entry point. Run python -m action_generation --help."""

import argparse
from pathlib import Path

import torch

from . import navigation, results, training, trajectory
from .data import trajectory_dataset
from .models import HEADS, Policy


def smoke():
    """Exercise data generation, an update, and both evaluators for every head."""
    dataset = trajectory_dataset("val")
    for head in HEADS:
        torch.manual_seed(0)
        policy = Policy(head)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-4)
        loss = training.training_step(policy, optimizer, dataset)
        policy.eval()
        metrics, _ = trajectory.evaluate(policy, dataset, paired=True, samples=2, sampling_steps=2)
        navigation.evaluate(policy, count=4, sampling_steps=2)
        print(f"{head:12s} loss={loss:.4f}  validation energy score={metrics['energy_score']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4, help="number of CPU threads")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("smoke", help="run a short end-to-end check for all six heads")
    verify = sub.add_parser("verify", help="verify archived results against stored traces")
    verify.add_argument("--runs", type=Path, default=Path("results/recorded"))
    report = sub.add_parser("report", help="generate a CSV summary and plots from run records")
    report.add_argument("--runs", type=Path, default=Path("results/recorded"))
    report.add_argument("--output", type=Path, default=Path("artifacts/report"))
    train = sub.add_parser("train", help="retrain and evaluate all six heads")
    train.add_argument("--output", type=Path, default=Path("artifacts/full"))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == "smoke":
        smoke()
    elif args.command == "verify":
        results.verify(args.runs)
    elif args.command == "report":
        results.report(args.runs, args.output)
    elif args.command == "train":
        training.reproduce(args.output)
        results.verify(args.output)
        results.report(args.output, args.output / "report")


if __name__ == "__main__":
    main()

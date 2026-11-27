# Robot Action Generation: Optimization Objectives and Methods

This project compares six robot action heads using the same compact,
ACT-inspired observation encoder. Each head takes a 32 × 32 RGB image and the
robot's current position, and predicts eight 2D waypoints. The experiments ask
whether a policy can represent two valid routes around an obstacle, and how
often it needs feedback to execute a route successfully.

The study uses synthetic point-robot navigation. Its results characterize this
controlled setting and do not establish a ranking for contact manipulation.

![Six action heads generate routes around a circular obstacle](results/figures/samples.png)

## Results

The table reports means across three training seeds. All columns are percentages.

| Action head | Single-route valid | Two-route valid | Both routes covered | Success, replan every step | Success, replan every four steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regression | 100.0 | 0.0 | 0.0 | 100.0 | 56.2 |
| Gaussian mixture | 99.9 | 71.6 | 81.8 | 99.2 | 98.7 |
| Conditional VAE | 100.0 | 96.1 | 100.0 | 99.2 | 91.4 |
| Autoregressive | 85.9 | 82.1 | 99.5 | 99.0 | 93.0 |
| Diffusion | 99.9 | 98.6 | 100.0 | 99.5 | 99.5 |
| Flow matching | 99.8 | 99.5 | 100.0 | 99.0 | 98.7 |

Validity is measured per complete sampled trajectory. Both-route coverage is
the share of test scenes with at least one valid sample on each side of the
obstacle among 16 draws. The last two columns measure executed success with
no disturbance. Squared-error regression averages the two demonstrated routes
in the complete-trajectory task. Feedback after every move compensates for
this behavior in the navigation task; reducing feedback exposes a larger gap.

See the [full results with standard deviations and noise conditions](results/summary.csv),
[closed-loop trajectories](results/figures/closed_loop.png), and
[experimental protocol](docs/protocol.md).

## Getting started

Use Python 3.12. The recorded experiments ran on a CPU with four PyTorch
threads. Data are generated locally; no external dataset, simulator, GPU, or
pretrained weights are needed.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run from the repository root:

```bash
python -m action_generation smoke    # One update per head, then sample and execute
python -m action_generation verify   # Check recorded metrics against stored trajectories
python -m action_generation report   # Rebuild the CSV and plots in artifacts/report/
```

The smoke run checks the code path and does not measure the reported performance.
The verification and report commands work from the committed records without
retraining. To run the test suite:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Reproduce from scratch

```bash
python -m action_generation --threads 4 train --output artifacts/full
```

This command runs 18 validation configurations, 36 final trajectory training
runs, and 18 navigation training runs. It then evaluates the frozen navigation
checkpoints under three additional feedback/noise conditions and writes the
summary to `artifacts/full/report/`. Full training takes substantially longer
than the smoke check. Completed runs are reused when rerunning into the same
directory; use a new directory for a fresh experiment. Results can vary
slightly across computing platforms and dependency versions.

## Repository layout

| Path | Contents |
| --- | --- |
| [action_generation/models.py](action_generation/models.py) | Shared encoder, six training objectives and samplers |
| [action_generation/data.py](action_generation/data.py) | Synthetic scenes, demonstrations, and geometry checks |
| [action_generation/trajectory.py](action_generation/trajectory.py) | Full-trajectory metrics and distribution scoring |
| [action_generation/navigation.py](action_generation/navigation.py) | Feedback, execution noise, and collision handling |
| [action_generation/training.py](action_generation/training.py) | Validation, checkpointing, and seeded experiments |
| [action_generation/results.py](action_generation/results.py) | Metric verification, aggregation, and plotting |
| [results/recorded/](results/recorded/) | Per-run metrics, validation histories, and compressed evaluation traces |
| [tests/](tests/) | Regression checks for the training and evaluation paths |

Make changes to model assumptions, validation rules, or test scene seeds
explicit in the protocol. Keep newly trained results in `artifacts/` so they
can be compared with the original records. Checkpoints and generated caches are
excluded from version control.

The observation encoder takes inspiration from [Action Chunking with Transformers](https://tonyzhaozh.github.io/aloha/).
The iterative heads use [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)
and [Flow Matching](https://arxiv.org/abs/2210.02747) as methodological references.

# Experimental protocol

## Shared setup

One observation contains a 32 × 32 RGB image and the current 2D position.
A three-layer CNN and a one-layer Transformer encode 16 image tokens and one
position token. Heads predict eight absolute 2D waypoints normalized to
`[-1, 1]`. Each policy is trained end to end; the encoder architecture and
its initialization match across heads within a training seed.

| Head | Training target | Generation |
| --- | --- | --- |
| Regression | Squared waypoint error | One deterministic chunk |
| Gaussian mixture | Negative log likelihood of five diagonal Gaussian components | Draw a component and then a chunk |
| Conditional VAE | L1 reconstruction plus weighted KL divergence | Draw a standard Gaussian latent and decode |
| Autoregressive | Token cross-entropy under teacher forcing | Sample 16 coordinate tokens from 64 bins |
| Diffusion | Squared noise prediction error | 32 DDIM updates |
| Flow matching | Squared velocity prediction error | 32 Euler updates |

All training uses AdamW with learning rate 0.0003, weight decay 0.0001, batch
size 64, and gradient norm clipping at 1. The number of validation candidates
is matched across heads; parameter counts and computation are not identical.

## Complete trajectory generation

The training and validation sets contain 512 and 128 separate scenes.
A further 128 test scenes use an independent scene seed. In paired scenes the
same observation has two expert routes bending around opposite sides of the
obstacle. In the single-route control, only one route is retained. The robot
does not receive feedback during scoring.

Each test scene receives 16 samples. A route is valid when every connecting
segment clears the obstacle, all waypoints are in bounds, and the endpoint is
within 0.06 of the goal. Coverage requires valid samples on both sides in
one scene. The energy score is the mean Euclidean distance between flattened
chunks and the expert references, minus half the mean distance between distinct
generated chunks. Both references contribute equally in paired scenes.

For CVAE, vary the KL weight over 0.01, 0.1, and 0.5. For autoregression,
vary sampling temperature over 0.4, 0.7, and 1.0. For the other heads, vary the
training budget over 1,000, 2,000, and 4,000 updates. Tune with seed 0 on paired
validation scenes and select by the lowest validation energy score.
Checkpoints are evaluated every 500 updates. The selected setting is used for
single-route and paired-route final runs with seeds 0, 1, and 2.

## Navigation with feedback

Train on 256 scenes, validate on 64, and test on 128 independently generated
scenes. Use observations along both routes and small position offsets for
recovery examples. The policy predicts targets at 0.08 increments of normalized
route progress. Execution moves toward the current target by at most 0.08
workspace units and then optionally adds Gaussian position noise. A rollout
succeeds if it comes within 0.06 of the goal within 40 executed steps without
collision or leaving the workspace.

Train each navigation policy for 4,000 updates using the selected head
settings. Evaluate checkpoints every 1,000 updates and select the highest
validation success; resolve ties in favor of the earliest checkpoint.

| Condition | Targets per observation | Noise standard deviation | Status |
| --- | ---: | ---: | --- |
| Clean | 1 | 0 | Primary |
| Mild noise | 1 | 0.01 | Primary |
| Strong noise | 1 | 0.03 | Exploratory |
| Reduced feedback | 4 | 0 | Exploratory |
| Reduced feedback with noise | 4 | 0.03 | Exploratory |

Use the same held-out scenes for every head and condition. No test result is
used to select a checkpoint or candidate action. The exploratory conditions
were evaluated on frozen checkpoints. The archive covers 4,608 primary and
6,912 exploratory execution episodes. Report means and sample standard
deviations across three training seeds.

## Reading the records

- `selection.json` lists the selected trajectory configuration for each head.
- `runs/tune_*/` contains candidate metrics and validation histories;
  `runs/final_*/` also holds sampled test chunks.
- `navigation/` contains checkpoint selection records, test metrics, and
  rollout traces per head and seed.
- A trajectory trace stores normalized predicted waypoints and obstacle/goal
  geometry. A rollout trace stores positions in workspace coordinates and
  terminal flags. Both can be loaded with `numpy.load`.
- The separate [GMM diagnostic](../results/gmm_diagnostic.json) records mean
  mixture probabilities, coordinate scales, and lateral offsets for seeds
  0–2. It illustrates seed-dependent component collapse.

These tests characterize a small synthetic environment and three training
seeds. The results do not establish a general ordering of action heads or
performance on robotic manipulation.

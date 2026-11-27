"""Shared observation encoder and six conditional action generators.

Observations consist of a 32 x 32 RGB image and a two-coordinate position.
Actions are batch-first chunks of eight absolute targets in [-1, 1].
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

HEADS = ("regression", "gmm", "cvae", "ar", "diffusion", "flow")
HEAD_LABELS = ("Regression", "GMM", "CVAE", "Autoregressive", "Diffusion", "Flow matching")
HORIZON = 8
SAMPLING_STEPS = 32


class Encoder(nn.Module):
    """Process 16 visual tokens and a robot position token together."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, width, 3, 2, 1), nn.ReLU(),
        )
        self.state = nn.Linear(2, width)
        self.pos = nn.Parameter(torch.randn(1, 17, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, 4, 128, dropout=0, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        visual_tokens = self.cnn(image).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.state(state).unsqueeze(1), visual_tokens], dim=1)
        return self.norm(self.transformer(tokens + self.pos))


class Decoder(nn.Module):
    """Decode learned position queries, optionally with a causal mask."""

    def __init__(self, length: int, width: int):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, length, width) * 0.02)
        layer = nn.TransformerDecoderLayer(
            width, 4, 128, dropout=0, batch_first=True, norm_first=True
        )
        self.net = nn.TransformerDecoder(layer, 1, norm=nn.LayerNorm(width))

    def forward(self, context, queries=None, *, causal=False):
        if queries is None:
            queries = self.pos.expand(context.shape[0], -1, -1)
        else:
            queries = queries + self.pos[:, : queries.shape[1]]
        mask = None
        if causal:
            length = queries.shape[1]
            mask = torch.ones(length, length, device=queries.device, dtype=torch.bool)
            mask = mask.triu(diagonal=1)
        return self.net(queries, context, tgt_mask=mask)


class Policy(nn.Module):
    """An ACT-style encoder paired with a selectable action head."""

    def __init__(self, head: str, *, beta: float = 0.01, temperature: float = 1.0):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"Unknown action head: {head}")
        self.head = head
        self.beta = beta
        self.temperature = temperature
        width = 64

        # Initialize the encoder first so a seed gives the same starting encoder
        # weights for each head.
        self.encoder = Encoder(width)
        if head == "gmm":
            self.params = nn.Sequential(
                nn.Linear(width, 128), nn.ReLU(), nn.Linear(128, 5 * (1 + 4 * HORIZON))
            )
        elif head == "ar":
            self.embed = nn.Embedding(65, width)
            self.decoder = Decoder(2 * HORIZON, width)
            self.output = nn.Linear(width, 64)
        else:
            self.decoder = Decoder(HORIZON, width)
            self.output = nn.Linear(width, 2)
            if head == "cvae":
                self.posterior = nn.Sequential(
                    nn.Linear(width + 2 * HORIZON, 128), nn.ReLU(), nn.Linear(128, 16)
                )
                self.zproj = nn.Linear(8, width)
            if head in ("diffusion", "flow"):
                self.aproj = nn.Linear(2, width)
                self.tproj = nn.Sequential(nn.Linear(32, width), nn.SiLU(), nn.Linear(width, width))

        if head == "diffusion":
            time = torch.linspace(0, 1, 101)
            alpha_bar = torch.cos((time + 0.008) / 1.008 * math.pi / 2) ** 2
            self.register_buffer("ab", (alpha_bar / alpha_bar[0]).clamp(min=1e-5))

    def mixture(self, context):
        """Return mixture logits, flattened means, and diagonal scales."""
        params = self.params(context.mean(1)).reshape(-1, 5, 1 + 4 * HORIZON)
        logits = params[:, :, 0]
        means = params[:, :, 1 : 1 + 2 * HORIZON]
        scales = F.softplus(params[:, :, 1 + 2 * HORIZON :]) + 0.03
        return logits, means, scales

    def field(self, context, actions, time):
        """Predict diffusion noise or a flow velocity at the given progress."""
        frequencies = torch.exp(torch.linspace(0, math.log(1000), 16, device=actions.device))
        angles = time[:, None] * frequencies[None, :]
        time_features = self.tproj(torch.cat([angles.sin(), angles.cos()], dim=-1))
        queries = self.aproj(actions) + time_features[:, None, :]
        return self.output(self.decoder(context, queries))

    def decode_latent(self, context, latent):
        queries = self.zproj(latent)[:, None, :].expand(-1, HORIZON, -1)
        return self.output(self.decoder(context, queries))

    def loss(self, image, state, actions):
        """Return the head-specific imitation learning objective."""
        context = self.encoder(image, state)
        batch_size = len(actions)
        if self.head == "regression":
            return F.mse_loss(self.output(self.decoder(context)), actions)
        if self.head == "gmm":
            logits, means, scales = self.mixture(context)
            residual = (actions.flatten(1)[:, None] - means) / scales
            log_density = (-0.5 * residual**2 - scales.log() - 0.5 * math.log(2 * math.pi)).sum(-1)
            return -torch.logsumexp(logits.log_softmax(-1) + log_density, -1).mean() / (2 * HORIZON)
        if self.head == "cvae":
            inputs = torch.cat([context.mean(1), actions.flatten(1)], dim=-1)
            mean, log_variance = self.posterior(inputs).chunk(2, dim=-1)
            log_variance = log_variance.clamp(-8, 4)
            latent = mean + (0.5 * log_variance).exp() * torch.randn_like(mean)
            reconstruction = self.decode_latent(context, latent)
            kl = 0.5 * (mean.square() + log_variance.exp() - 1 - log_variance).mean()
            return F.l1_loss(reconstruction, actions) + self.beta * kl
        if self.head == "ar":
            # Tokenize individual coordinates; index 64 is the start token.
            tokens = ((actions.clamp(-1, 1) + 1) * 32).long().clamp(0, 63).flatten(1)
            start = torch.full((batch_size, 1), 64, device=actions.device)
            prefix = torch.cat([start, tokens[:, :-1]], dim=1)
            logits = self.output(self.decoder(context, self.embed(prefix), causal=True))
            return F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
        if self.head == "diffusion":
            level = torch.randint(1, 101, (batch_size,), device=actions.device)
            alpha_bar = self.ab[level, None, None]
            noise = torch.randn_like(actions)
            noisy = alpha_bar.sqrt() * actions + (1 - alpha_bar).sqrt() * noise
            return F.mse_loss(self.field(context, noisy, level / 100), noise)

        noise = torch.randn_like(actions)
        time = torch.rand(batch_size, device=actions.device)
        fraction = time[:, None, None]
        interpolated = (1 - fraction) * noise + fraction * actions
        return F.mse_loss(self.field(context, interpolated, time), actions - noise)

    @torch.no_grad()
    def sample_features(self, context, steps: int = SAMPLING_STEPS):
        """Sample an action chunk from precomputed observation features."""
        batch_size = len(context)
        device = context.device
        if self.head == "regression":
            return self.output(self.decoder(context)).clamp(-1, 1)
        if self.head == "gmm":
            logits, means, scales = self.mixture(context)
            component = torch.distributions.Categorical(logits=logits).sample()
            rows = torch.arange(batch_size, device=device)
            noise = torch.randn(batch_size, 2 * HORIZON, device=device)
            actions = means[rows, component] + scales[rows, component] * noise
            return actions.reshape(batch_size, HORIZON, 2).clamp(-1, 1)
        if self.head == "cvae":
            latent = torch.randn(batch_size, 8, device=device)
            return self.decode_latent(context, latent).clamp(-1, 1)
        if self.head == "ar":
            tokens = torch.full((batch_size, 1), 64, device=device)
            for _ in range(2 * HORIZON):
                logits = self.output(self.decoder(context, self.embed(tokens), causal=True))[:, -1]
                next_token = torch.distributions.Categorical(logits=logits / self.temperature).sample()
                tokens = torch.cat([tokens, next_token[:, None]], dim=1)
            centers = (tokens[:, 1:].float() + 0.5) / 32 - 1
            return centers.reshape(batch_size, HORIZON, 2)

        actions = torch.randn(batch_size, HORIZON, 2, device=device)
        if self.head == "flow":
            for step in range(steps):
                time = torch.full((batch_size,), step / steps, device=device)
                actions = actions + self.field(context, actions, time) / steps
        else:
            levels = torch.linspace(100, 0, steps + 1).round().long().tolist()
            for current, following in zip(levels[:-1], levels[1:]):
                time = torch.full((batch_size,), current / 100, device=device)
                noise = self.field(context, actions, time)
                alpha = self.ab[current]
                next_alpha = self.ab[following]
                clean = ((actions - (1 - alpha).sqrt() * noise) / alpha.sqrt()).clamp(-1, 1)
                actions = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * noise
        return actions.clamp(-1, 1)

    @torch.no_grad()
    def sample(self, image, state, steps: int = SAMPLING_STEPS):
        return self.sample_features(self.encoder(image, state), steps)

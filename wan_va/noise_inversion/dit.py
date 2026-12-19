"""Conditional rectified flow from original (t=1) to corrected (t=0) noise."""

import math

import torch
from torch import nn

from .adapter import AdapterConfig, NoiseAdapter, SwiGLU


def modulate(value, shift, scale):
    return value * (1 + scale[:, None]) + shift[:, None]


class FlowBlock(nn.Module):
    """Time-conditioned self-attention, context attention and feedforward."""

    def __init__(self, config):
        super().__init__()
        width = config.width
        self.norms = nn.ModuleList(
            nn.LayerNorm(width, elementwise_affine=False) for _ in range(3)
        )
        self.self_attention = nn.MultiheadAttention(width, config.heads, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(width, config.heads, batch_first=True)
        self.feedforward = SwiGLU(width, config.ffn_width)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 9 * width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, tokens, context, conditioning):
        parts = self.modulation(conditioning).chunk(9, dim=-1)
        shift, scale, gate = parts[:3]
        value = modulate(self.norms[0](tokens), shift, scale)
        tokens = tokens + gate[:, None] * self.self_attention(
            value, value, value, need_weights=False
        )[0]
        shift, scale, gate = parts[3:6]
        value = modulate(self.norms[1](tokens), shift, scale)
        tokens = tokens + gate[:, None] * self.cross_attention(
            value, context, context, need_weights=False
        )[0]
        shift, scale, gate = parts[6:]
        value = modulate(self.norms[2](tokens), shift, scale)
        return tokens + gate[:, None] * self.feedforward(value)


class NoiseFlowAdapter(NoiseAdapter):
    """Reuse adapter tokenization; train velocity and integrate only at inference.

    The paired straight path is x_t = (1-t) * corrected + t * original.
    Its velocity is original - corrected; integration uses negative time steps.
    """

    def __init__(self, config: AdapterConfig):
        if config.architecture != "dit" or config.flow_steps < 1:
            raise ValueError("DiT requires architecture='dit' and positive flow_steps")
        # Initialize shared tokenizers without changing legacy ViT behavior.
        from dataclasses import replace

        super().__init__(replace(config, architecture="vit", layers=0))
        self.config = config
        self.blocks = nn.ModuleList(FlowBlock(config) for _ in range(config.layers))
        self.time = nn.Sequential(
            nn.Linear(config.width, config.width), nn.SiLU(),
            nn.Linear(config.width, config.width),
        )
        self.final_norm = nn.LayerNorm(config.width, elementwise_affine=False)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.width, 2 * config.width))
        nn.init.zeros_(self.final_modulation[-1].weight)
        nn.init.zeros_(self.final_modulation[-1].bias)
        # Zero velocity gives identity transport before training.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def encode_context(self, demo, robot, actions):
        dtype = self.input.weight.dtype
        action_tokens = actions.to(dtype).mean(dim=(-1, -2)).transpose(1, 2)
        # Preserve action order with temporal coordinates using the shared position map.
        coordinates = action_tokens.new_zeros(action_tokens.shape[1], 3)
        coordinates[:, 0] = torch.linspace(-1, 1, action_tokens.shape[1], device=actions.device)
        return torch.cat((
            self.context_tokens(demo.to(dtype), 1),
            self.context_tokens(robot.to(dtype), 2),
            self.action(action_tokens) + self.position(coordinates),
        ), dim=1)

    def time_embedding(self, t):
        half = self.config.width // 2
        frequencies = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device).float() / max(half, 1)
        )
        angles = t.float()[:, None] * frequencies[None] * 1000
        features = torch.cat((angles.cos(), angles.sin()), dim=-1)
        if features.shape[-1] != self.config.width:
            features = torch.nn.functional.pad(features, (0, 1))
        return self.time(features.to(self.input.weight.dtype))

    def velocity(self, state, t, context, chunk=0):
        dtype = self.input.weight.dtype
        tokens = self.tokenize(state.to(dtype), 0)
        progress = torch.as_tensor(chunk, device=state.device, dtype=dtype).reshape(-1, 1)
        conditioning = self.time_embedding(t) + self.progress(progress / 100) + context.mean(dim=1)
        for block in self.blocks:
            tokens = block(tokens, context, conditioning)
        shift, scale = self.final_modulation(conditioning).chunk(2, dim=-1)
        patches = self.output(modulate(self.final_norm(tokens), shift, scale))
        batch, channels, frames, height, width = state.shape
        p = self.config.patch
        return patches.reshape(batch, frames, height // p, width // p, channels, p, p).permute(
            0, 4, 1, 2, 5, 3, 6
        ).reshape_as(state).float()

    def flow_loss(self, original, target, mask, demo, robot, actions, chunk=0):
        # One independent continuous uniform t per pair, resampled every visit.
        t = torch.rand(original.shape[0], device=original.device)
        weight = t[:, None, None, None, None]
        original, target = original.float(), target.float()
        # Invalid/observed positions follow the unchanged original throughout transport.
        target = torch.where(mask.bool(), target, original)
        state = (1 - weight) * target + weight * original
        velocity = self.velocity(state, t, self.encode_context(demo, robot, actions), chunk)
        denominator = mask.sum().clamp_min(1)
        loss = ((velocity - (original - target)).square() * mask).sum() / denominator
        baseline = ((original - target).square() * mask).sum() / denominator
        return loss, baseline

    def forward(self, noise, demo, robot, actions, chunk=0):
        context = self.encode_context(demo, robot, actions)
        state = noise.float()
        dt = -1.0 / self.config.flow_steps
        first_chunk = torch.as_tensor(chunk, device=noise.device).reshape(-1) == 0
        for step in range(self.config.flow_steps):
            t = torch.full((noise.shape[0],), 1 + step * dt, device=noise.device)
            state = state + dt * self.velocity(state, t, context, chunk)
            state[:, :, :1] = torch.where(
                first_chunk[:, None, None, None, None],
                noise[:, :, :1].float(), state[:, :, :1],
            )
        return state.to(noise.dtype)

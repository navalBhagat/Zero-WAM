"""Frozen Zero-WAM backbone with small, separately saved noise-refinement weights."""

from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import nn

from .records import file_sha256


@dataclass
class LoRAConfig:
    backbone: str
    backbone_hashes: dict
    architecture: str = "zerowam_lora"
    rank: int = 16
    alpha: float = 16.0
    gradient_checkpointing: bool = True
    chunk_size: int = 2
    window_size: int = 64
    icl_rope_h: int = 24
    noise_timestep: float = 1000.0

    def __post_init__(self):
        if self.rank < 1 or not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("LoRA rank and alpha must be positive")
        if self.chunk_size != 2 or self.window_size < 1:
            raise ValueError("Expected two-frame chunks and a positive history window")
        if not math.isfinite(self.noise_timestep) or self.noise_timestep <= 0:
            raise ValueError("Noise timestep must be finite and positive")


def describe_backbone(path):
    """Pin the local config and weights; checkpoints never copy the frozen model."""
    root = Path(path).expanduser().resolve()
    if (root / "transformer").is_dir():
        root /= "transformer"
    files = [root / "config.json", *sorted(root.glob("*.safetensors"))]
    index = root / "diffusion_pytorch_model.safetensors.index.json"
    if index.exists():
        files.append(index)
    if len(files) < 2 or any(not item.is_file() for item in files):
        raise ValueError("LoRA requires a local transformer config and safetensors weights")
    return str(root), {item.name: file_sha256(item) for item in files}


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device)
        )
        self.up = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        self.scale = alpha / rank
        self.enabled = False

    def forward(self, value):
        output = self.base(value)
        if self.enabled:
            update = (value.to(self.down.dtype) @ self.down.T) @ self.up.T
            output = output + (update * self.scale).to(output.dtype)
        return output


@contextmanager
def adapted_block(block, self_mask, cross_mask):
    """Keep student attention masks, caches and base projections untouched."""
    projections = [
        module for module in block.modules() if isinstance(module, LoRALinear)
    ]
    enabled = [module.enabled for module in projections]
    attention_layers = (block.attn1, block.attn2)
    masks = [
        (attn.self_block_mask, attn.cross_block_mask) for attn in attention_layers
    ]
    try:
        for module in projections:
            module.enabled = True
        block.attn1.set_block_masks(self_mask=self_mask)
        block.attn2.set_block_masks(cross_mask=cross_mask)
        yield
    finally:
        for module, previous in zip(projections, enabled):
            module.enabled = previous
        for attention, (previous_self, previous_cross) in zip(attention_layers, masks):
            attention.set_block_masks(
                self_mask=previous_self, cross_mask=previous_cross
            )


class LoRANoiseRefiner(nn.Module):
    def __init__(self, config, backbone=None):
        super().__init__()
        self.config = config
        root, hashes = describe_backbone(config.backbone)
        if hashes != config.backbone_hashes:
            raise ValueError("Frozen Zero-WAM checkpoint changed since planning")
        if backbone is None:
            from ..modules.icl_model import WanICLTransformer3DModel

            backbone = WanICLTransformer3DModel.from_pretrained(
                root, torch_dtype=torch.bfloat16
            )
            backbone.to(dtype=torch.bfloat16)
        if tuple(backbone.patch_size) != (1, 2, 2):
            raise ValueError("LoRA refiner requires Zero-WAM (1,2,2) patches")
        self.backbone = backbone.requires_grad_(False).eval()
        for block in backbone.blocks:
            attention = block.attn1
            for name in ("to_q", "to_k", "to_v"):
                base = getattr(attention, name)
                base = base.base if isinstance(base, LoRALinear) else base
                setattr(attention, name, LoRALinear(base, config.rank, config.alpha))
            base = attention.to_out[0]
            base = base.base if isinstance(base, LoRALinear) else base
            attention.to_out[0] = LoRALinear(base, config.rank, config.alpha)
        self.output = nn.Linear(backbone.inner_dim, 48 * 4)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        empty = torch.load(
            Path(__file__).parents[1] / "assets/empty_text_emb.pt",
            map_location="cpu", weights_only=True,
        )
        self.register_buffer("empty_text", empty.reshape(1, -1, 4096))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def checkpoint_state(self):
        return {
            name: value for name, value in self.state_dict().items()
            if not name.startswith("backbone.") or name.endswith((".down", ".up"))
        }

    def load_checkpoint_state(self, state):
        expected = set(self.checkpoint_state())
        if set(state) != expected:
            raise ValueError(
                "LoRA checkpoint is missing weights or contains frozen backbone weights"
            )
        self.load_state_dict(state, strict=False)

    def forward(self, noise, demo, robot, actions, chunk=0):
        from .lora_forward import refine

        return refine(self, noise, demo, robot, actions, chunk)

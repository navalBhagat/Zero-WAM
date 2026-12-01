"""Export only Zero-WAM's video patch projection, without loading the backbone."""

import json
from pathlib import Path

import torch

from .records import file_sha256


def export_embedding(model_path, output):
    from safetensors import safe_open

    model_path, output = Path(model_path).resolve(), Path(output).resolve()
    root = (
        model_path / "transformer"
        if (model_path / "transformer").is_dir()
        else model_path
    )
    config = json.loads((root / "config.json").read_text())
    width = config["num_attention_heads"] * config["attention_head_dim"]
    if (
        tuple(config["patch_size"]) != (1, 2, 2)
        or config["in_channels"] != 48
        or width != 3072
    ):
        raise ValueError(
            "Expected Zero-WAM video projection: (1,2,2) patches, 48 channels, width 3072"
        )
    if output.exists():
        raise FileExistsError("Choose a fresh embedding export path")
    keys = ("patch_embedding_mlp.weight", "patch_embedding_mlp.bias")
    tensors, sources = {}, {}
    for path in sorted(root.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as state:
            for key in keys:
                if key in state.keys():
                    if key in tensors:
                        raise ValueError(f"Duplicate embedding tensor: {key}")
                    tensors[key] = state.get_tensor(key).float()
                    sources[path.name] = file_sha256(path)
    if set(tensors) != set(keys):
        raise ValueError("Checkpoint is missing patch_embedding_mlp weights/bias")
    weight, bias = (tensors[key] for key in keys)
    if weight.shape != (3072, 192) or bias.shape != (3072,):
        raise ValueError("Unexpected pretrained projection shape")
    if not all(torch.isfinite(value).all() for value in tensors.values()):
        raise ValueError("Nonfinite pretrained embedding")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            weight=weight,
            bias=bias,
            source=str(root),
            source_hashes=sources,
            config_sha256=file_sha256(root / "config.json"),
        ),
        output,
    )
    return dict(
        output=str(output), sha256=file_sha256(output), width=3072, patch=[1, 2, 2]
    )


def initialize_embedding(model, path):
    """The adapter checkpoint embeds these weights, so deployment needs no export."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.input.load_state_dict({key: state[key] for key in ("weight", "bias")})
    model.input.requires_grad_(False)

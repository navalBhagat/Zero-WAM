"""Pretrained patch tokens are frozen, correctly ordered, and self-contained."""

from dataclasses import asdict
import json

import pytest
import torch
from torch import nn

from wan_va.noise_inversion.adapter import AdapterConfig, NoiseAdapter, load_adapter
from wan_va.noise_inversion.embedding import export_embedding, initialize_embedding


@pytest.mark.parametrize(
    "preset,total,trainable",
    [
        ("zerowam44m", 44309696, 43716800),
        ("zerowam200m", 199986880, 199393984),
    ],
)
def test_preset_parameter_counts_without_allocating_weights(preset, total, trainable):
    from experiments.noiseicl.config import PRETRAINED_ADAPTER_PRESETS

    with torch.device("meta"):
        model = NoiseAdapter(AdapterConfig(**PRETRAINED_ADAPTER_PRESETS[preset]))
    assert sum(p.numel() for p in model.parameters()) == total
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == trainable


def test_frozen_patch_projection_survives_training_and_checkpoint_loading(tmp_path):
    config = AdapterConfig(
        width=16, layers=1, heads=2, embedding_width=24, ffn_width=32
    )
    model = NoiseAdapter(config)
    weight, bias = torch.randn(24, 192), torch.randn(24)
    export = tmp_path / "embedding.pt"
    torch.save(dict(weight=weight, bias=bias), export)
    initialize_embedding(model, export)
    # Match the backbone's channel / spatial-patch flattening order exactly.
    noise = torch.randn(1, 48, 2, 4, 4)
    reference = (
        noise.reshape(1, 48, 2, 2, 2, 2, 2)
        .permute(0, 2, 3, 5, 1, 4, 6)
        .reshape(1, 8, 192)
    )
    captured = []
    handle = model.input.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach())
    )
    nn.init.normal_(model.output.weight)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=0.001
    )
    prediction = model(noise, noise, noise, torch.zeros(1, 30, 2, 16, 1))
    prediction.square().mean().backward()
    optimizer.step()
    handle.remove()
    assert torch.equal(captured[0], reference)
    assert model.input.weight.grad is None
    assert model.reduce.weight.grad is not None
    assert torch.equal(model.input.weight, weight)
    checkpoint = tmp_path / "adapter.pt"
    torch.save(dict(config=asdict(config), model=model.state_dict()), checkpoint)
    export.unlink()
    restored = load_adapter(checkpoint, "cpu")
    assert torch.equal(restored.input.weight, weight)
    assert not restored.input.weight.requires_grad


def test_export_selects_checkpoint_projection_not_random_weights(tmp_path):
    from safetensors.torch import save_file

    root = tmp_path / "model/transformer"
    root.mkdir(parents=True)
    (root / "config.json").write_text(
        json.dumps(
            dict(
                patch_size=[1, 2, 2],
                in_channels=48,
                num_attention_heads=24,
                attention_head_dim=128,
            )
        )
    )
    weights = {
        "patch_embedding_mlp.weight": torch.randn(3072, 192),
        "patch_embedding_mlp.bias": torch.randn(3072),
        "unrelated": torch.zeros(1),
    }
    save_file(weights, root / "diffusion_pytorch_model-00001.safetensors")
    output = tmp_path / "embedding.pt"
    result = export_embedding(root.parent, output)
    assert result["width"] == 3072
    state = torch.load(output, weights_only=True)
    assert torch.equal(state["weight"], weights["patch_embedding_mlp.weight"])
    with pytest.raises(FileExistsError):
        export_embedding(root.parent, output)

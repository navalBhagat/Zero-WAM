"""CPU contracts for frozen weights, stateless refinement and small checkpoints."""

from dataclasses import asdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from wan_va.noise_inversion.adapter import adapter_state, load_adapter
from wan_va.noise_inversion.lora import (
    LoRAConfig, LoRALinear, LoRANoiseRefiner, adapted_block, describe_backbone,
)
from wan_va.noise_inversion.training import save_training_state, restore_training_state


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        for name in ("to_q", "to_k", "to_v"):
            setattr(self, name, nn.Linear(8, 8))
        self.to_out = nn.ModuleList([nn.Linear(8, 8)])
        self.self_block_mask = "student_self"
        self.cross_block_mask = "student_cross"
        self.attn_caches = {"pos": {"k": torch.ones(1)}}

    def set_block_masks(self, self_mask=None, cross_mask=None):
        self.self_block_mask, self.cross_block_mask = self_mask, cross_mask


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1, self.attn2 = Attention(), Attention()

    def forward(self, video, action, pad, text, video_time, action_time, rotary,
                update_cache=0, cache_name="pos"):
        assert not update_cache and cache_name == "noise_refiner"
        assert self.attn1.self_block_mask == "refiner_self"
        assert self.attn2.cross_block_mask == "refiner_cross"
        context = video.mean(1, keepdim=True)
        if action is not None:
            context = context + action.mean(1, keepdim=True)
        query = self.attn1.to_q(video + context)
        key = self.attn1.to_k(video + context)
        value = self.attn1.to_v(video + context)
        return video + self.attn1.to_out[0](torch.tanh(query + key + value)), action


class Backbone(nn.Module):
    patch_size = (1, 2, 2)
    inner_dim = 8

    def __init__(self):
        super().__init__()
        self.patch_embedding_mlp = nn.Linear(192, 8)
        self.action_embedder = nn.Linear(30, 8)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.condition_embedder = nn.Module()
        self.condition_embedder.text_embedder = nn.Linear(4096, 8)
        self.norm_out = nn.LayerNorm(8)
        self.scale_shift_table = nn.Parameter(torch.zeros(1, 2, 8))

    def _training_embed(self, value, times, mode):
        if mode == "video":
            b, c, f, h, w = value.shape
            tokens = value.reshape(b, c, f, h // 2, 2, w // 2, 2)
            tokens = tokens.permute(0, 2, 3, 5, 1, 4, 6).reshape(b, -1, 192)
            hidden = self.patch_embedding_mlp(tokens)
        else:
            hidden = self.action_embedder(value.flatten(2).transpose(1, 2))
        return hidden, torch.zeros_like(hidden), hidden[:, :, None].expand(-1, -1, 6, -1)

    def rope(self, grid):
        return torch.zeros(1, grid.shape[-1], 4)


class Backend:
    self_mask, cross_mask = "global_self", "global_cross"
    metadata = None

    @classmethod
    def build_training_self_mask(cls, **kwargs):
        cls.metadata = kwargs
        cls.self_mask = "refiner_self"
        return cls.self_mask

    @classmethod
    def build_cross_mask(cls, **kwargs):
        cls.cross_mask = "refiner_cross"
        return cls.cross_mask


@pytest.fixture
def refiner(tmp_path, monkeypatch):
    root = tmp_path / "transformer"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"patch_size": [1, 2, 2]}))
    (root / "weights.safetensors").write_bytes(b"test backbone identity")
    path, hashes = describe_backbone(root)
    monkeypatch.setitem(sys.modules, "wan_va.modules.icl_model", SimpleNamespace(ICLAttentionBackend=Backend))
    model = LoRANoiseRefiner(LoRAConfig(path, hashes, rank=2, alpha=2), Backbone())
    return model


def inputs(chunk=1):
    return (torch.randn(1, 48, 2, 4, 4), torch.randn(1, 48, 3, 4, 4),
            torch.randn(1, 48, 2 * chunk if chunk else 1, 4, 4),
            torch.randn(1, 30, 2 * chunk if chunk else 1, 2, 1))


def test_lora_gradient_and_disabled_base():
    base = nn.Linear(8, 8)
    value = torch.randn(2, 8)
    expected = base(value).detach()
    layer = LoRALinear(base, rank=2, alpha=2)
    layer.enabled = True
    layer(value).square().sum().backward()
    assert layer.up.grad.abs().sum() > 0
    assert base.weight.grad is None
    with torch.no_grad():
        layer.up.add_(1)
    layer.enabled = False
    assert torch.equal(layer(value), expected)


def test_masks_and_lora_restore_after_exception(refiner):
    block = refiner.backbone.blocks[0]
    with pytest.raises(RuntimeError):
        with adapted_block(block, "temporary", "temporary"):
            assert block.attn1.to_q.enabled
            raise RuntimeError("failed forward")
    assert not block.attn1.to_q.enabled
    assert block.attn1.self_block_mask == "student_self"
    assert block.attn2.cross_block_mask == "student_cross"


@pytest.mark.parametrize("chunk", [0, 1, 3])
def test_stateless_forward_and_gradient_checkpointing(refiner, chunk):
    values = inputs(chunk)
    assert torch.equal(refiner(*values, chunk), values[0])
    with torch.no_grad():
        refiner.output.weight.normal_(std=0.01)
        for layer in refiner.modules():
            if isinstance(layer, LoRALinear):
                layer.up.normal_(std=0.01)
    refiner.config.gradient_checkpointing = False
    expected = refiner(*values, chunk)
    expected.square().mean().backward()
    gradients = {name: p.grad.clone() for name, p in refiner.named_parameters() if p.grad is not None}
    refiner.zero_grad(set_to_none=True)
    refiner.config.gradient_checkpointing = True
    actual = refiner(*values, chunk)
    actual.square().mean().backward()
    torch.testing.assert_close(actual, expected)
    for name, parameter in refiner.named_parameters():
        if name in gradients:
            torch.testing.assert_close(parameter.grad, gradients[name])
        elif not parameter.requires_grad:
            assert parameter.grad is None
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for name, p in refiner.named_parameters() if name.endswith(".up"))
    if chunk == 0:
        assert torch.equal(actual[:, :, :1], values[0][:, :, :1])
    for block in refiner.backbone.blocks:
        assert not block.attn1.to_q.enabled
        assert block.attn1.self_block_mask == "student_self"
        assert set(block.attn1.attn_caches) == {"pos"}
    assert (Backend.self_mask, Backend.cross_mask) == ("global_self", "global_cross")


def test_adapter_only_checkpoint_resume_and_loading(refiner, tmp_path):
    state = adapter_state(refiner)
    assert all(not name.startswith("backbone.") or name.endswith((".up", ".down")) for name in state)
    optimizer = torch.optim.AdamW(p for p in refiner.parameters() if p.requires_grad)
    values = inputs()
    refiner(*values, 1).square().mean().backward()
    optimizer.step()
    path = tmp_path / "latest.pt"
    save_training_state(path, refiner, optimizer, 1, 0.1, "signature")
    saved = torch.load(path, weights_only=False)
    assert saved["optimizer"]["state"]
    assert restore_training_state(path, refiner, optimizer, "signature", torch.device("cpu")) == (1, 0.1)
    torch.save(dict(config=asdict(refiner.config), model=adapter_state(refiner)), tmp_path / "adapter.pt")
    # Share the same frozen weights, as online inference does; no second model copy.
    expected = refiner.eval()(*values, 1)
    loaded = load_adapter(tmp_path / "adapter.pt", "cpu", refiner.backbone, refiner.config.backbone)
    torch.testing.assert_close(loaded(*values, 1), expected)
    with pytest.raises(ValueError, match="same frozen checkpoint"):
        load_adapter(tmp_path / "adapter.pt", "cpu", loaded.backbone, tmp_path / "other")
    (Path(refiner.config.backbone) / "weights.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed since planning"):
        LoRANoiseRefiner(refiner.config, Backbone())


def test_rejects_future_history_and_unexpected_checkpoint_keys(refiner):
    values = inputs(chunk=2)
    with pytest.raises(ValueError, match="completed chunks"):
        refiner(*values, chunk=1)
    state = adapter_state(refiner)
    state["backbone.patch_embedding_mlp.weight"] = torch.zeros(8, 192)
    with pytest.raises(ValueError, match="frozen backbone weights"):
        refiner.load_checkpoint_state(state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native flex attention needs CUDA")
def test_native_zerowam_backbone_forward_backward(tmp_path):
    """Run on DAS6 to exercise the real attention kernel, RoPE and timestep layers."""
    pytest.importorskip("diffusers")
    from wan_va.modules.icl_model import WanICLTransformer3DModel

    backbone = WanICLTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=18,
        in_channels=48, out_channels=48, action_dim=30, text_dim=4096,
        freq_dim=4, ffn_dim=64, num_layers=2, rope_max_seq_len=64,
        action_inner_dim=36, action_ffn_dim=64, enable_mcp=False,
    )
    backbone.save_pretrained(tmp_path / "transformer")
    path, hashes = describe_backbone(tmp_path)
    model = LoRANoiseRefiner(LoRAConfig(path, hashes, rank=2), backbone.to(dtype=torch.bfloat16)).cuda()
    values = [value.cuda() for value in inputs()]
    with torch.no_grad():
        model.output.weight.normal_(std=0.01)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(*values, chunk=1)
        loss = result.square().mean()
    loss.backward()
    assert torch.isfinite(result).all()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for name, p in model.named_parameters() if name.endswith(".up"))
    assert all(p.grad is None for name, p in model.named_parameters()
               if name.startswith("backbone.") and not name.endswith((".up", ".down")))

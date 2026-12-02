"""Repeated seeds reuse clean contexts without sharing generated predictions."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from wan_va.noise_inversion.cache_snapshot import ICLCacheSnapshot, METADATA
from wan_va.noise_inversion.collection import collect_context
from wan_va.noise_inversion.context_cache import FixedContextCache


class Transformer:
    def __init__(self):
        self.blocks = [SimpleNamespace(attn1=SimpleNamespace(attn_caches={}))]
        self.clear_cache()

    def clear_cache(self, *args):
        for name in METADATA:
            setattr(self, name, None)
        self.blocks[0].attn1.attn_caches.clear()

    def append(self, value, kind):
        # Same replace-on-append / replace-on-prune contract as the ICL model.
        cache = self.blocks[0].attn1.attn_caches.setdefault("pos", {})
        for name in ("k", "v"):
            cache[name] = (
                torch.cat([cache[name], value], 1) if name in cache else value.clone()
            )
        for name in METADATA:
            entry = torch.full((value.shape[1],), kind, dtype=torch.int)
            previous = getattr(self, name)
            setattr(
                self,
                name,
                torch.cat([previous, entry]) if previous is not None else entry,
            )

    def __call__(self, value, **kwargs):
        self.append(value, 0)

    def snapshot_context_cache(self, name):
        return ICLCacheSnapshot.capture(self, name)

    def restore_context_cache(self, snapshot):
        snapshot.restore(self)


class Server:
    def __init__(self):
        self.device, self.dtype, self.cache_name = "cpu", torch.float32, "pos"
        self.job_config = SimpleNamespace(
            video_state_fp32=True,
            frame_chunk_size=2,
            action_dim=30,
            num_inference_steps=2,
            model_path="model",
        )
        self.transformer = Transformer()
        self.streaming_vae = SimpleNamespace(clear_cache=lambda: None, feat_cache=[])
        self.streaming_vae_half = None
        self.scheduler = SimpleNamespace(
            sigmas=torch.tensor([1.0, 0.5]),
            num_train_timesteps=1000,
            set_timesteps=lambda _: None,
        )
        self.resets = self.loads = 0

    def _load_or_encode_icl(self, *args):
        self.loads += 1
        return torch.zeros(1, 48, 2, 4, 4), torch.ones(1)

    def _reset(self, **kwargs):
        self.resets += 1
        self.transformer.clear_cache()
        self.use_icl, self.use_text = kwargs["use_icl"], kwargs["use_text"]
        self.cached_caption_used = self.use_icl
        self.prompt_embeds = torch.tensor([float(self.use_icl)])
        self.init_latent, self.chunk_idx = None, 0
        self.latent_height = self.latent_width = 4
        self.action_per_frame = 16
        if self.use_icl:
            self.transformer.append(torch.ones(1, 2, 1), 2)

    def _prepare_icl_stream(self, value, *args):
        return value.reshape(1, -1, 1)

    def _infer_icl(self, observation):
        assert observation["video_only"]
        assert self.use_icl and self.use_text and self.cached_caption_used
        cache = self.transformer.blocks[0].attn1.attn_caches["pos"]["k"]
        # A previous prediction must never influence the next seed.
        assert not (self.transformer.cache_type_ids_cache == 1).any()
        self.last_predicted_latents = observation["video_noise"].clone() + cache.mean()
        if self.chunk_idx == 0:
            self.last_predicted_latents[:, :, :1] = observation["initial_latent"]
        self.transformer.append(torch.full((1, 1, 1), 999.0), 1)

    def _video_velocity(self, value, timestep):
        assert not self.use_icl and not self.use_text and not self.cached_caption_used
        assert self.prompt_embeds.item() == 0
        assert (
            self.transformer.cache_type_ids_cache is None
            or not (self.transformer.cache_type_ids_cache == 1).any()
        )
        cache = self.transformer.blocks[0].attn1.attn_caches.get("pos")
        history_value = cache["k"].mean() if cache else 0
        return torch.ones_like(value) * (1 + history_value)


@pytest.fixture(params=[0, 1])
def context(tmp_path, request):
    demo, initial, history = (
        tmp_path / name for name in ("demo.pt", "initial.pt", "history.pt")
    )
    demo.touch()
    torch.save(dict(initial_frame=torch.zeros(1, 48, 1, 4, 4)), initial)
    torch.save(
        dict(video=torch.ones(1, 48, 2, 4, 4), actions=torch.zeros(1, 30, 2, 16, 1)),
        history,
    )
    path = tmp_path / "context.json"
    path.write_text(
        json.dumps(
            dict(
                demo_latent=str(demo),
                initial=str(initial),
                history=[str(history)] if request.param else [],
            )
        )
    )
    return path


def run(server, path, seed, output):
    result = collect_context(
        server, dict(collect_context=str(path), seed=seed, output=str(output))
    )["pair"]
    return result, torch.load(result["pair"], weights_only=True)


def test_cache_reuses_both_roles_and_matches_uncached_pairs(
    context, tmp_path, monkeypatch
):
    monkeypatch.setitem(
        sys.modules,
        "wan_va.modules.icl_model",
        SimpleNamespace(OBSERVATION_CACHE_TYPE=0),
    )
    cached = Server()
    for seed in (11, 12, 13):
        monkeypatch.setenv("NOISE_COLLECTION_CACHE_MIB", "1")
        record, tensors = run(cached, context, seed, tmp_path / f"cached_{seed}")
        monkeypatch.setenv("NOISE_COLLECTION_CACHE_MIB", "0")
        baseline, expected = run(Server(), context, seed, tmp_path / f"baseline_{seed}")
        for name in tensors:
            assert torch.equal(tensors[name], expected[name])
        assert record["reconstruction_error"] == baseline["reconstruction_error"]
        assert record["context_cache"]["hits"] == (0 if seed == 11 else 2)
    assert cached.loads == 1
    assert cached.resets == 3  # initial reset, teacher, student; not three per seed


def test_changed_context_assets_or_settings_invalidate_reuse(
    context, tmp_path, monkeypatch
):
    monkeypatch.setitem(
        sys.modules,
        "wan_va.modules.icl_model",
        SimpleNamespace(OBSERVATION_CACHE_TYPE=0),
    )
    monkeypatch.setenv("NOISE_COLLECTION_CACHE_MIB", "1")
    server = Server()
    run(server, context, 11, tmp_path / "first")
    data = json.loads(context.read_text())
    Path(data["demo_latent"]).write_bytes(b"changed")
    record, _ = run(server, context, 12, tmp_path / "changed_demo")
    assert record["context_cache"]["hits"] == 0
    server.job_config.num_inference_steps = 3
    record, _ = run(server, context, 13, tmp_path / "changed_settings")
    assert record["context_cache"]["hits"] == 0
    assert server.loads == 3


def test_snapshot_container_isolation_and_memory_fallback():
    model = Transformer()
    model.append(torch.ones(1, 2, 1), 0)
    snapshot = model.snapshot_context_cache("pos")
    model.append(torch.zeros(1, 1, 1), 1)
    # Pruning replaces dictionary entries in place, not tensor contents.
    layer = model.blocks[0].attn1.attn_caches["pos"]
    layer["k"] = layer["k"][:, :1]
    snapshot.restore(model)
    assert model.blocks[0].attn1.attn_caches["pos"]["k"].shape[1] == 2
    assert (model.cache_type_ids_cache == 0).all()
    server = Server()
    server.transformer = model
    cache = FixedContextCache(server, 1)
    cache.capture(False)
    assert cache.disabled and cache.nbytes == 0
    assert not cache.restore(False)
    model.append(torch.ones(1, 1, 1), 1)
    with pytest.raises(ValueError, match="prediction tokens"):
        model.snapshot_context_cache("pos")


def test_report_exposes_cache_reuse_and_memory(tmp_path):
    from experiments.noiseicl.reporting import report
    from wan_va.noise_inversion.records import save_json

    save_json(
        tmp_path / "manifest.json",
        dict(
            stage="collect",
            settings={},
            jobs=[dict(name="collect", kind="collect", pairs=[{}, {}])],
        ),
    )
    for number in range(2):
        save_json(
            tmp_path / "pairs" / str(number) / "record.json",
            dict(
                status="completed",
                seconds=1,
                reconstruction_error=0.03,
                context_cache=dict(
                    enabled=True,
                    hits=2 if number else 0,
                    misses=0 if number else 2,
                    bytes=1024**2,
                ),
            ),
        )
    cache = report(tmp_path)["collection"]["context_cache"]
    assert cache["pairs_with_reuse"] == 1
    assert cache["hits"] == cache["misses"] == 2
    assert cache["peak_retained_mib"] == 1

"""Bounded teacher/student context reuse for recorded collection only."""

import logging
import os
from pathlib import Path

from .records import file_sha256

# Conditioning must move with KV tensors: teacher captions must never reach the
# unconditioned inversion, even though both states share one server instance.
SERVER_FIELDS = (
    "use_icl",
    "use_text",
    "use_icl_cfg",
    "target_text_cfg_active",
    "video_guidance_scale",
    "icl_guidance_scale",
    "icl_text_source",
    "target_text_source",
    "cached_caption_used",
    "prompt_embeds",
    "negative_prompt_embeds",
    "target_prompt_embeds",
    "init_latent",
    "chunk_idx",
    "action_mask",
    "action_per_frame",
    "height",
    "width",
    "latent_height",
    "latent_width",
    "actions_q01",
    "actions_q99",
    "action_norm_method",
)


class FixedContextCache:
    def __init__(self, server, limit_bytes):
        self.server = server
        self.limit_bytes = limit_bytes
        self.states = {}
        self.disabled = limit_bytes == 0
        self.hits = self.misses = 0

    @property
    def nbytes(self):
        return sum(snapshot.nbytes for snapshot, _ in self.states.values())

    def restore(self, use_demo):
        if use_demo not in self.states:
            self.misses += 1
            return False
        snapshot, fields = self.states[use_demo]
        self.server.transformer.restore_context_cache(snapshot)
        for name, value in fields.items():
            setattr(self.server, name, value)
        self.server.last_predicted_latents = None
        self.server.last_predicted_actions = None
        self.server.streaming_vae.clear_cache()
        if self.server.streaming_vae_half is not None:
            self.server.streaming_vae_half.clear_cache()
        self.hits += 1
        return True

    def capture(self, use_demo):
        if self.disabled:
            return
        snapshot = self.server.transformer.snapshot_context_cache(
            self.server.cache_name
        )
        if self.nbytes + snapshot.nbytes > self.limit_bytes:
            self.states.clear()
            self.disabled = True
            logging.getLogger(__name__).info(
                "Collection context exceeds cache budget; rebuilding context for this history"
            )
            return
        fields = {
            name: getattr(self.server, name)
            for name in SERVER_FIELDS
            if hasattr(self.server, name)
        }
        self.states[use_demo] = (snapshot, fields)


def context_identity(server, path, context):
    assets = [context["demo_latent"], context["initial"], *context["history"]]
    signatures = []
    for asset in assets:
        file = Path(asset).resolve()
        stat = file.stat()
        signatures.append((str(file), stat.st_size, stat.st_mtime_ns))
    return (
        str(path.resolve()),
        file_sha256(path),
        tuple(signatures),
        id(server.transformer),
        str(server.device),
        str(server.dtype),
        server.cache_name,
        repr(server.job_config),
    )


class RecordedContextReuse:
    """Keep one recorded session; reseed independently for every requested pair."""

    def __init__(self, server, limit_bytes):
        self.server = server
        self.limit_bytes = limit_bytes
        self.identity = self.session = None

    def prepare(self, path, context, seed, output):
        from .collection import recorded_session

        identity = context_identity(self.server, path, context)
        if identity != self.identity:
            # Release the previous history before loading another one.
            self.identity = self.session = None
            session = recorded_session(self.server, context, "oracle", seed, output)
            session.context_cache = FixedContextCache(self.server, self.limit_bytes)
            self.identity, self.session = identity, session
        session = self.session
        session.context_cache.hits = session.context_cache.misses = 0
        session.settings.update(seed=int(seed), directory=str(output))
        session.generator.manual_seed(int(seed))
        session.root = Path(output)
        session.root.mkdir(parents=True, exist_ok=True)
        return session


def collection_session(server, path, context, seed, output, limit_mib=None):
    from .collection import recorded_session

    if limit_mib is None:
        limit_mib = int(os.environ.get("NOISE_COLLECTION_CACHE_MIB", "1024"))
    if limit_mib < 0:
        raise ValueError("Collection cache memory budget cannot be negative")
    supported = hasattr(server.transformer, "snapshot_context_cache")
    if not limit_mib or not supported:
        server.recorded_context_reuse = None
        return recorded_session(server, context, "oracle", seed, output)
    reuse = getattr(server, "recorded_context_reuse", None)
    if reuse is None or reuse.limit_bytes != limit_mib * 1024**2:
        reuse = server.recorded_context_reuse = RecordedContextReuse(
            server, limit_mib * 1024**2
        )
    return reuse.prepare(path, context, seed, output)

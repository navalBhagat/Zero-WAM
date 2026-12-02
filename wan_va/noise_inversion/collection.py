"""Load a fixed recorded history and collect one paired-noise target."""

from pathlib import Path

import torch

from .online import OnlineSession
from .dataset import read_lines
from .records import read_json


def recorded_session(server, context, method, seed, output):
    settings = dict(
        method=method, directory=str(output), seed=int(seed), save_demo=False
    )
    session = OnlineSession(
        server,
        dict(
            prompt="",
            icl_video_path="",
            icl_latent_path=context["demo_latent"],
            noise_session=settings,
        ),
    )
    session.initial_frame = torch.load(
        context["initial"], map_location="cpu", weights_only=True
    )["initial_frame"]
    session.history = [
        torch.load(path, map_location="cpu", weights_only=True)
        for path in context["history"]
    ]
    return session


def collect_context(server, request):
    path = Path(request["collect_context"])
    from .context_cache import collection_session

    session = collection_session(
        server,
        path,
        read_json(path),
        request["seed"],
        request["output"],
        limit_mib=request.get("collection_cache_mib"),
    )
    # Each fixed-history pair starts its own noise stream, regardless of chunk.
    session.sample({}, collection_only=True)
    record = read_lines(session.root / "chunks.jsonl")[-1]
    cache = session.context_cache
    record["context_cache"] = dict(
        enabled=cache is not None and not cache.disabled,
        hits=cache.hits if cache is not None else 0,
        misses=cache.misses if cache is not None else 0,
        bytes=cache.nbytes if cache is not None else 0,
    )
    record.update(
        context=str(path.resolve()),
        pair=str(
            (session.root / "pairs" / f"chunk_{len(session.history):04d}.pt").resolve()
        ),
    )
    return dict(pair=record)

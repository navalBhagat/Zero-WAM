"""Stateless pretrained attention over a demo, observed history and query noise.

No future observations, captions or saved teacher activations enter this path.
Each block restores its inference masks, including during backward recomputation.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .lora import adapted_block


@dataclass
class EmbeddedContext:
    video: torch.Tensor
    actions: torch.Tensor | None
    video_times: torch.Tensor
    action_times: torch.Tensor | None
    query_embedding: torch.Tensor
    query_start: int
    query_length: int
    grid: torch.Tensor
    metadata: tuple


def grid_for(latent, *, action=False, start=0, height_shift=0):
    frames, height, width = latent.shape[2:]
    if not action:
        height, width = height // 2, width // 2
    axes = (
        torch.arange(start, start + frames, device=latent.device),
        torch.arange(height_shift, height_shift + height, device=latent.device),
        torch.arange(width, device=latent.device),
    )
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij")).flatten(1)
    return torch.cat((grid, torch.full_like(grid[:1], int(action))))


def validate_inputs(config, noise, demo, robot, actions, chunk):
    if noise.ndim != 5 or noise.shape[:3] != (1, 48, config.chunk_size):
        raise ValueError("LoRA refiner expects one two-frame video noise chunk")
    if noise.shape[-2] % 2 or noise.shape[-1] % 2 or chunk < 0:
        raise ValueError("Invalid query patch geometry or chunk index")
    if robot.shape[:2] != (1, 48) or robot.shape[-2:] != noise.shape[-2:]:
        raise ValueError("Observed robot history must match the query geometry")
    if demo.shape[:2] != (1, 48) or demo.shape[-2] % 2 or demo.shape[-1] % 2:
        raise ValueError("Invalid human demo latent geometry")
    expected_frames = chunk * config.chunk_size if chunk else 1
    if (
        robot.shape[2] != expected_frames
        or actions.shape[:3] != (1, 30, expected_frames)
    ):
        raise ValueError("History must contain only the completed chunks")


def embed_context(backbone, config, noise, demo, robot, actions, chunk):
    # At chunk zero the first frame is observed, as in the original sampler.
    query = noise.clone()
    query_times = noise.new_full((1, noise.shape[2]), config.noise_timestep)
    if chunk == 0:
        query[:, :, :1] = robot
        query_times[:, :1] = 0

    parts = []
    if chunk:
        parts.append((robot, "video", grid_for(robot), False, False))
    parts.append((
        demo, "video", grid_for(demo, height_shift=config.icl_rope_h), True, False,
    ))
    parts.append((
        query, "video", grid_for(query, start=chunk * config.chunk_size), False, True,
    ))
    if chunk:
        parts.append((actions, "action", grid_for(actions, action=True), False, False))

    video_hidden, video_times, grids = [], [], []
    frame_ids, noise_ids, type_ids, icl_ids = [], [], [], []
    action_hidden = action_times = None
    query_start = 0
    for latent, mode, grid, human, noisy in parts:
        times = query_times if noisy else latent.new_zeros((1, latent.shape[2]))
        hidden, time_embedding, modulation = backbone._training_embed(
            latent, times, mode
        )
        count = hidden.shape[1]
        if noisy:
            query_start = sum(item.shape[1] for item in video_hidden)
            query_embedding = time_embedding
            query_length = count
        if mode == "video":
            video_hidden.append(hidden)
            video_times.append(modulation)
        else:
            action_hidden, action_times = hidden, modulation
        grids.append(grid)
        frame = (grid[0] // config.chunk_size * 2 + int(mode == "action")).int()
        frame_ids.append(frame)
        noise_ids.append(torch.full_like(frame, 0 if noisy else 1))
        type_ids.append(torch.full_like(frame, int(mode == "action")))
        icl_ids.append(torch.full_like(frame, int(human)))

    return EmbeddedContext(
        video=torch.cat(video_hidden, dim=1),
        actions=action_hidden,
        video_times=torch.cat(video_times, dim=1),
        action_times=action_times,
        query_embedding=query_embedding,
        query_start=query_start,
        query_length=query_length,
        grid=torch.cat(grids, dim=1),
        metadata=(frame_ids, noise_ids, type_ids, icl_ids),
    )


def attention_masks(context, text, padding, window_size):
    from ..modules.icl_model import ICLAttentionBackend

    device = context.video.device
    length = context.grid.shape[1]
    seq_ids = F.pad(
        torch.zeros(length, device=device, dtype=torch.int),
        (0, padding), value=-1,
    )
    metadata = [
        F.pad(torch.cat(values), (0, padding), value=-1)
        for values in context.metadata
    ]
    previous_masks = (ICLAttentionBackend.self_mask, ICLAttentionBackend.cross_mask)
    try:
        self_mask = ICLAttentionBackend.build_training_self_mask(
            seq_ids=seq_ids,
            frame_ids=metadata[0],
            noise_ids=metadata[1],
            type_ids=metadata[2],
            icl_ids=metadata[3],
            window_size=window_size,
            device=device,
        )
        cross_mask = ICLAttentionBackend.build_cross_mask(
            query_seq_ids=seq_ids,
            encoder_seq_ids=torch.zeros(
                text.shape[1], device=device, dtype=torch.int
            ),
            device=device,
        )
        return self_mask, cross_mask
    finally:
        ICLAttentionBackend.self_mask, ICLAttentionBackend.cross_mask = previous_masks


def run_blocks(model, context):
    backbone = model.backbone
    hidden, action_hidden = context.video, context.actions
    padding = 128 - context.grid.shape[1] % 128
    pad_hidden = hidden.new_zeros((1, padding, backbone.inner_dim))
    rotary = F.pad(
        backbone.rope(context.grid[None])[:, :, None], (0, 0, 0, 0, 0, padding)
    )
    text = backbone.condition_embedder.text_embedder(model.empty_text.to(hidden))
    self_mask, cross_mask = attention_masks(
        context, text, padding, model.config.window_size
    )
    for block in backbone.blocks:
        # Bind block to this closure: checkpoint backward runs after the loop.
        def run(video, action, current=block):
            with adapted_block(current, self_mask, cross_mask):
                if current.attn1.attn_caches.get("noise_refiner") is not None:
                    raise ValueError(
                        "Noise refinement must not read an inference KV cache"
                    )
                return current(
                    video, action, pad_hidden, text,
                    context.video_times, context.action_times, rotary,
                    update_cache=0, cache_name="noise_refiner",
                )

        if (
            model.training and model.config.gradient_checkpointing
            and torch.is_grad_enabled()
        ):
            hidden, action_hidden = checkpoint(
                run, hidden, action_hidden, use_reentrant=False
            )
        else:
            hidden, action_hidden = run(hidden, action_hidden)

    return hidden[:, context.query_start:context.query_start + context.query_length]


def refine(model, noise, demo, robot, actions, chunk):
    validate_inputs(model.config, noise, demo, robot, actions, chunk)
    backbone = model.backbone
    context = embed_context(backbone, model.config, noise, demo, robot, actions, chunk)
    query_hidden = run_blocks(model, context)
    shift, scale = (
        backbone.scale_shift_table[None] + context.query_embedding[:, :, None]
    ).unbind(dim=2)
    query_hidden = backbone.norm_out(query_hidden.float()) * (1 + scale) + shift
    residual = model.output(query_hidden.to(model.output.weight.dtype))
    _, channels, frames, height, width = noise.shape
    residual = residual.reshape(1, frames, height // 2, width // 2, channels, 2, 2)
    residual = residual.permute(0, 4, 1, 2, 5, 3, 6).reshape_as(noise)
    if chunk == 0:
        residual = torch.cat(
            (torch.zeros_like(residual[:, :, :1]), residual[:, :, 1:]), dim=2
        )
    return noise + residual.to(noise.dtype)

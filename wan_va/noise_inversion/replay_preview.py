"""Small labelled comparisons of standalone decoded future chunks."""

from pathlib import Path

import numpy as np
import torch

LABELS = ("teacher", "gaussian", "oracle", "learned", "wrong_demo")
CAMERAS = ("head", "left wrist", "right wrist")


@torch.no_grad()
def write_preview(server, videos, path):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    from ..modules.phase_separation import encode_with_phase_separation

    reference = next(iter(videos))
    if videos[reference].shape[-1] % 3:
        raise ValueError("Preview expects three equally sized camera views")

    labels = tuple(label for label in LABELS if label in videos)
    if "same_demo" in videos:
        labels += ("same_demo",)
    labels += tuple(label for label in videos if label.startswith("scale_"))
    if "icl" in videos:
        labels = ("icl", "plus", "minus")

    def decode_views(_):
        vae = server.vae
        original_device = next(vae.parameters()).device
        vae.to(server.device)
        decoded = {}
        try:
            parameter = next(vae.parameters())
            mean = parameter.new_tensor(vae.config.latents_mean).view(1, 48, 1, 1, 1)
            std = parameter.new_tensor(vae.config.latents_std).view(1, 48, 1, 1, 1)
            for label in labels:
                views = videos[label].chunk(3, dim=-1)
                for camera, view in enumerate(views):
                    latent = view.to(device=server.device, dtype=parameter.dtype)
                    pixels = vae.decode(latent * std + mean, return_dict=False)[0][0]
                    pixels = pixels.float().permute(1, 2, 3, 0).cpu().clamp(-1, 1)
                    decoded[label, camera] = (
                        ((pixels + 1) * 127.5).numpy().astype(np.uint8)
                    )
        finally:
            vae.to(original_device)
        return decoded

    # Reuse the existing transformer offload/cache checks around VAE work.
    decoded = encode_with_phase_separation(server, decode_views, None, "replay_preview")
    frames = []
    for index in range(len(decoded[reference, 0])):
        rows = [
            np.concatenate([decoded[label, camera][index] for label in labels], axis=1)
            for camera in range(3)
        ]
        grid = np.concatenate(rows, axis=0)
        frame = Image.new("RGB", (grid.shape[1], grid.shape[0] + 32))
        frame.paste(Image.fromarray(grid), (0, 32))
        draw = ImageDraw.Draw(frame)
        width = decoded[reference, 0].shape[2]
        height = decoded[reference, 0].shape[1]
        for column, label in enumerate(labels):
            draw.text((column * width + 5, 8), label, fill="white")
        for camera, name in enumerate(CAMERAS):
            draw.text((5, 36 + camera * height), name, fill="yellow")
        frames.append(np.asarray(frame))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(str(path), frames, fps=12.5, codec="libx264", macro_block_size=16)
    Image.fromarray(frames[len(frames) // 2]).save(path.with_suffix(".png"))

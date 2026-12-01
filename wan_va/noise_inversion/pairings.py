"""Resolve released RoboTwin human/robot pairings from HumanGen metadata."""

from pathlib import Path
import re


def robotwin_pairings(manifest, tasks=None):
    pairs = {}
    for sample in manifest["samples"]:
        video = (sample.get("status_info") or {}).get("video_rel_path", "")
        parts = Path(video).parts
        if not parts or (tasks and parts[0].split("-")[0] not in tasks):
            continue
        episode = re.match(r"episode_(\d+)", Path(video).stem)
        if episode is None:
            continue
        human = sample["human_video_path"].split("human_data/", 1)[1]
        latent = (Path("human_latents") / Path(human).with_suffix(".pth")).as_posix()
        key = (parts[0], int(episode[1]))
        if key in pairs and pairs[key] != latent:
            raise ValueError(f"Ambiguous paired human demonstration: {key}")
        pairs[key] = latent
    return pairs

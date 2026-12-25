"""Explicit campaign sizes and reproducible sampling settings."""

from dataclasses import asdict, dataclass

from wan_va.noise_inversion.tasks import UNSEEN_TASKS
from wan_va.noise_inversion.training_config import TrainingHyperparameters

STAGES = {
    1: "smoke",
    2: "signal",
    3: "benchmark",
    4: "collect",
    5: "train_evaluate",
}


PRETRAINED_ADAPTER_PRESETS = {
    "zerowam44m": dict(
        width=512, layers=8, heads=8, embedding_width=3072, ffn_width=2048
    ),
    "zerowam200m": dict(
        width=1024, layers=9, heads=16, embedding_width=3072, ffn_width=4352
    ),
    "zerowam-dit512": dict(
        architecture="dit", width=512, layers=8, heads=8,
        embedding_width=3072, ffn_width=2048,
    ),
    "zerowam-dit200m": dict(
        architecture="dit", width=1024, layers=6, heads=16,
        embedding_width=3072, ffn_width=4352,
    ),
}


@dataclass(frozen=True)
class Settings:
    stage: int
    cluster: str = "das6"
    scene_count: int = 1
    sampling_seed: int = 1234
    scene_start: int = 100000
    hours: float = 3.0
    pairs_per_job: int = 25
    collection_cache_mib: int = 1024
    points_per_trajectory: int = 10
    seeds_per_point: int = 2
    train_steps: int = 5000
    learning_rate: float = TrainingHyperparameters.learning_rate
    weight_decay: float = TrainingHyperparameters.weight_decay
    validate_every: int = TrainingHyperparameters.validate_every
    effective_batch: int = 64
    architecture: str = "vit"
    width: int = 512
    layers: int = 8
    heads: int = 8
    overfit_pairs: int = 0
    training_only: bool = False
    skip_dataset_audit: bool = False
    embedding_width: int = 0
    ffn_width: int = 0
    patch_embedding: str | None = None
    lora_backbone: str | None = None
    lora_rank: int = 16
    lora_alpha: float = 16.0
    gradient_checkpointing: bool = True

    def validate(self):
        if self.skip_dataset_audit and not (self.stage == 5 and self.training_only):
            raise ValueError("--skip-dataset-audit requires stage 5 and --training-only")
        TrainingHyperparameters(
            self.learning_rate, self.weight_decay, self.validate_every
        ).validate()
        if self.stage not in STAGES or self.cluster not in ("das6", "snellius"):
            raise ValueError("Invalid stage or cluster")
        if (
            min(
                self.scene_count,
                self.hours,
                self.pairs_per_job,
                self.train_steps,
                self.effective_batch,
                self.points_per_trajectory,
                self.seeds_per_point,
            )
            <= 0
        ):
            raise ValueError("Counts, steps and walltime must be positive")
        if min(self.sampling_seed, self.scene_start) < 0:
            raise ValueError("Seeds must be nonnegative")
        if (
            min(self.width, self.layers, self.heads) < 1
            or self.architecture not in ("vit", "mlp", "dit", "zerowam_lora")
            or self.width % self.heads
        ):
            raise ValueError("Invalid adapter architecture")
        if self.architecture == "zerowam_lora":
            import math

            if self.stage != 5 or not self.lora_backbone or self.patch_embedding:
                raise ValueError(
                    "LoRA is stage-5 training with --lora-backbone, without --patch-embedding"
                )
            if (
                self.lora_rank < 1 or not math.isfinite(self.lora_alpha)
                or self.lora_alpha <= 0
            ):
                raise ValueError("LoRA rank and alpha must be positive")
        elif self.lora_backbone:
            raise ValueError("--lora-backbone requires --adapter-preset zerowam-lora")
        if self.embedding_width < 0 or self.ffn_width < 0:
            raise ValueError("Embedding and feedforward widths cannot be negative")
        if bool(self.embedding_width) != bool(self.patch_embedding):
            raise ValueError(
                "Pretrained embedding width and exported weights must be supplied together"
            )
        if self.collection_cache_mib < 0:
            raise ValueError("Collection cache memory budget cannot be negative")
        if self.overfit_pairs < 0:
            raise ValueError("overfit_pairs cannot be negative")
        if self.training_only and self.stage != 5:
            raise ValueError("training_only is only available for stage 5")
        if self.hours * 60 != int(self.hours * 60):
            raise ValueError("Walltime must be a whole number of minutes")

    def to_dict(self):
        return asdict(self)

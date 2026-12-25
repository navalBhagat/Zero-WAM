"""The planner CLI exposes both pretrained sizes and preserves the baseline."""

import sys
from unittest.mock import patch

import pytest

from experiments.noiseicl.cli import main


@pytest.mark.parametrize(
    "preset,width,layers,heads",
    [("zerowam44m", 512, 8, 8), ("zerowam200m", 1024, 9, 16),
     ("zerowam-dit512", 512, 8, 8), ("zerowam-dit200m", 1024, 6, 16)],
)
def test_pretrained_cli_preserves_dataset_and_embedding(
    tmp_path, monkeypatch, preset, width, layers, heads
):
    dataset, embedding = tmp_path / "dataset", tmp_path / "embedding.pt"
    monkeypatch.setattr(
        sys, "argv",
        [
            "noiseicl.py", "plan", "--stage", "5", "--training-only",
            "--dataset", str(dataset), "--directory", str(tmp_path / "training"),
            "--adapter-preset", preset, "--patch-embedding", str(embedding),
        ],
    )
    with patch(
        "experiments.noiseicl.cli.plan", return_value=dict(stage="train", jobs=[])
    ) as plan:
        main()
    settings = plan.call_args.args[1]
    settings.validate()
    assert (settings.width, settings.layers, settings.heads) == (width, layers, heads)
    assert settings.architecture == ("dit" if preset.startswith("zerowam-dit") else "vit")
    assert settings.embedding_width == 3072
    assert settings.patch_embedding == str(embedding)
    assert plan.call_args.args[3] == dataset


def test_small_pretrained_cli_requires_exported_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        [
            "noiseicl.py", "plan", "--stage", "5",
            "--directory", str(tmp_path / "training"),
            "--adapter-preset", "zerowam44m",
        ],
    )
    with pytest.raises(SystemExit):
        main()


def test_baseline_still_uses_original_architecture(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        [
            "noiseicl.py", "plan", "--stage", "5",
            "--directory", str(tmp_path / "training"),
            "--adapter-preset", "baseline",
        ],
    )
    with patch(
        "experiments.noiseicl.cli.plan", return_value=dict(stage="train", jobs=[])
    ) as plan:
        main()
    settings = plan.call_args.args[1]
    assert (settings.width, settings.layers, settings.heads) == (512, 8, 8)
    assert settings.embedding_width == 0
    assert settings.patch_embedding is None


def test_lora_cli_uses_full_backbone_and_exposes_rank(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "noiseicl.py", "plan", "--stage", "5", "--training-only", "--cluster", "das6",
        "--directory", str(tmp_path / "training"), "--adapter-preset", "zerowam-lora",
        "--lora-backbone", str(tmp_path / "backbone"), "--lora-rank", "8",
        "--lora-alpha", "4", "--no-gradient-checkpointing",
    ])
    with patch("experiments.noiseicl.cli.plan", return_value=dict(stage="train", jobs=[])) as plan:
        main()
    settings = plan.call_args.args[1]
    settings.validate()
    assert settings.architecture == "zerowam_lora"
    assert settings.lora_rank == 8 and settings.lora_alpha == 4
    assert not settings.gradient_checkpointing
    assert settings.patch_embedding is None


@pytest.mark.parametrize("overrides", [
    {}, {"lora_backbone": "checkpoint", "lora_rank": 0},
    {"lora_backbone": "checkpoint", "lora_alpha": float("nan")},
    {"lora_backbone": "checkpoint", "stage": 4},
    {"lora_backbone": "checkpoint", "patch_embedding": "patch.pt", "embedding_width": 3072},
])
def test_invalid_lora_settings_fail(overrides):
    from experiments.noiseicl.config import Settings

    values = dict(stage=5, architecture="zerowam_lora")
    values.update(overrides)
    with pytest.raises(ValueError):
        Settings(**values).validate()


def test_cli_forwards_training_hyperparameters(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        [
            "noiseicl.py", "plan", "--stage", "5",
            "--directory", str(tmp_path / "training"), "--learning-rate", "0.0003",
            "--weight-decay", "0.02", "--validate-every", "500",
        ],
    )
    with patch(
        "experiments.noiseicl.cli.plan", return_value=dict(stage="train", jobs=[])
    ) as plan:
        main()
    settings = plan.call_args.args[1]
    settings.validate()
    assert settings.learning_rate == 0.0003
    assert settings.weight_decay == 0.02
    assert settings.validate_every == 500


@pytest.mark.parametrize(
    "option,value",
    [
        ("learning_rate", 0), ("learning_rate", float("nan")),
        ("weight_decay", -1), ("weight_decay", float("inf")),
        ("validate_every", 0), ("validate_every", 2.5),
    ],
)
def test_training_hyperparameters_reject_invalid_values(option, value):
    from experiments.noiseicl.config import Settings

    with pytest.raises(ValueError):
        Settings(stage=5, **{option: value}).validate()

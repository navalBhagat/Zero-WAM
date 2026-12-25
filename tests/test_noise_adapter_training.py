"""Small CPU runs cover resume state and the distinction between overfit/test."""

import pytest
import torch

from wan_va.noise_inversion.adapter import load_adapter
from wan_va.noise_inversion.records import save_json
from wan_va.noise_inversion.training import train


@pytest.fixture
def dataset(tmp_path):
    dataset = tmp_path / "dataset"
    for split in ("train", "val", "test"):
        demo = tmp_path / f"{split}_demo.pt"
        torch.save(dict(latent=torch.randn(1, 48, 2, 4, 4)), demo)
        initial = tmp_path / f"{split}_initial.pt"
        torch.save(dict(initial_frame=torch.randn(1, 48, 1, 4, 4)), initial)
        context = tmp_path / f"{split}.json"
        save_json(
            context,
            dict(
                task="seen_example",
                scene_id=split,
                simulator_seed=None,
                demo_id=split,
                demo_latent=str(demo),
                initial=str(initial),
                history=[],
                split=split,
                chunk=0,
            ),
        )
        destination = dataset / "pairs" / split
        destination.mkdir(parents=True)
        original = torch.randn(1, 48, 2, 4, 4)
        mask = torch.ones_like(original)
        mask[:, :, :1] = 0
        pair = destination / "pair.pt"
        torch.save(dict(original=original, recovered=original * 0.5, mask=mask), pair)
        save_json(
            destination / "record.json",
            dict(
                status="completed", context=str(context), pair=str(pair), fallback=False
            ),
        )
    return dataset


def settings(**overrides):
    values = dict(
        sampling_seed=1234,
        train_steps=2,
        effective_batch=1,
        width=32,
        layers=1,
        heads=4,
        architecture="vit",
        overfit_pairs=0,
    )
    return dict(values, **overrides)


@pytest.mark.parametrize("architecture", ["vit", "dit"])
def test_training_checkpoint_restores_model_optimizer_and_rng(dataset, tmp_path, architecture):
    def run_settings(**overrides):
        return {**settings(**overrides), "architecture": architecture}
    output = tmp_path / "resumed"
    assert train(dataset, output, run_settings())["status"] == "completed"
    assert load_adapter(output / "adapter.pt", "cpu").config.width == 32
    train(dataset, output, run_settings(train_steps=3))
    train(dataset, tmp_path / "continuous", run_settings(train_steps=3))
    resumed = torch.load(output / "latest.pt", weights_only=False)
    continuous = torch.load(tmp_path / "continuous/latest.pt", weights_only=False)
    assert resumed["step"] == 3
    for name, value in resumed["model"].items():
        assert torch.equal(value, continuous["model"][name])
    assert resumed["random_state"] == continuous["random_state"]
    assert torch.equal(resumed["torch_rng"], continuous["torch_rng"])


def test_overfit_measures_training_subset_without_reading_test_tensors(
    dataset, tmp_path, monkeypatch
):
    from wan_va.noise_inversion import training

    original_loader = training.load_example

    def training_only(record, context, device):
        assert context["split"] == "train"
        return original_loader(record, context, device)

    monkeypatch.setattr(training, "load_example", training_only)
    result = train(
        dataset, tmp_path / "overfit", settings(overfit_pairs=1, train_steps=5)
    )
    assert result["mode"] == "overfit"
    assert result["selection_split"] == "train"
    assert result["test"] is None
    assert result["best_validation_mse"] is None
    assert (
        result["selected_metrics"]["mse"]
        < result["selected_metrics"]["zero_residual_mse"]
    )


def test_resume_rejects_changed_batch_or_overfit_subset(dataset, tmp_path):
    output = tmp_path / "training"
    train(dataset, output, settings())
    with pytest.raises(ValueError, match="training settings changed"):
        train(dataset, output, settings(effective_batch=2))
    with pytest.raises(ValueError, match="larger than the training split"):
        train(dataset, tmp_path / "overfit", settings(overfit_pairs=100))


@pytest.mark.parametrize("architecture", ["vit", "dit"])
def test_training_initializes_and_preserves_exported_embedding(dataset, tmp_path, architecture):
    from wan_va.noise_inversion.records import file_sha256

    export = tmp_path / "embedding.pt"
    weight, bias = torch.randn(24, 192), torch.randn(24)
    torch.save(dict(weight=weight, bias=bias), export)
    config = settings(
        architecture=architecture,
        embedding_width=24,
        ffn_width=64,
        patch_embedding=str(export),
        patch_embedding_sha256=file_sha256(export),
    )
    output = tmp_path / "pretrained"
    result = train(dataset, output, config)
    model = load_adapter(output / "adapter.pt", "cpu")
    assert torch.equal(model.input.weight, weight)
    assert (
        result["parameters"] - result["trainable_parameters"]
        == weight.numel() + bias.numel()
    )
    torch.save(dict(weight=weight + 1, bias=bias), export)
    with pytest.raises(ValueError, match="changed since planning"):
        train(dataset, output, config)


def test_optimizer_options_and_validation_interval_are_applied(dataset, tmp_path):
    import json

    output = tmp_path / "configured"
    result = train(
        dataset, output,
        settings(train_steps=5, learning_rate=3e-4, weight_decay=0.02, validate_every=2),
    )
    state = torch.load(output / "latest.pt", weights_only=False)
    group = state["optimizer"]["param_groups"][0]
    assert group["lr"] == 3e-4
    assert group["weight_decay"] == 0.02
    progress = [
        json.loads(line) for line in (output / "training.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in progress] == [2, 4, 5]
    assert result["training_hyperparameters"]["validate_every"] == 2


@pytest.mark.parametrize(
    "change",
    [dict(learning_rate=3e-4), dict(weight_decay=0.02), dict(validate_every=2)],
)
def test_resume_rejects_changed_optimizer_or_validation_settings(
    dataset, tmp_path, change
):
    output = tmp_path / "resume"
    train(dataset, output, settings())
    with pytest.raises(ValueError, match="training settings changed"):
        train(dataset, output, settings(**change))


def test_completed_campaign_extension_preserves_exact_resume(dataset, tmp_path, monkeypatch):
    from experiments.noiseicl.config import Settings
    from experiments.scripts.extend_noise_training import extend_training

    source = tmp_path / "source"
    output = source / "jobs/train"
    config = Settings(
        stage=5, training_only=True, architecture="dit", width=32, layers=1,
        heads=4, train_steps=2, effective_batch=1,
    )
    summary = train(dataset, output, config.to_dict())
    save_json(output / "summary.json", summary)
    save_json(source / "manifest.json", dict(
        stage="train", settings=config.to_dict(), jobs=[dict(
            name="train", kind="train", dataset=str(dataset), submissions=[],
        )],
    ))
    monkeypatch.setattr(
        "experiments.noiseicl.planning.completed_collection", lambda path: dataset
    )
    extended = tmp_path / "extended"
    assert extend_training(source, extended, 2, 3, True) == 4
    from wan_va.noise_inversion.records import read_json

    planned = read_json(extended / "manifest.json")
    assert planned["settings"]["train_steps"] == 4
    assert not (extended / "jobs/train/summary.json").exists()
    train(dataset, extended / "jobs/train", planned["settings"])
    train(dataset, tmp_path / "continuous", {**config.to_dict(), "train_steps": 4})
    resumed = torch.load(extended / "jobs/train/latest.pt", weights_only=False)
    continuous = torch.load(tmp_path / "continuous/latest.pt", weights_only=False)
    for key, value in resumed["model"].items():
        assert torch.equal(value, continuous["model"][key])
    assert torch.equal(resumed["torch_rng"], continuous["torch_rng"])
    assert read_json(source / "manifest.json")["settings"]["train_steps"] == 2

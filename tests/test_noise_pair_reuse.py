"""Reuse actual tensor fixtures while preserving source and split provenance."""

from copy import deepcopy
from pathlib import Path

import pytest

from test_noise_dataset_quality import collection
from experiments.noiseicl.reuse import import_pairs
from experiments.noiseicl.reporting import report
from wan_va.noise_inversion.quality import inspect_dataset
from wan_va.noise_inversion.records import read_json, save_json


@pytest.fixture
def campaigns(collection, tmp_path):
    source = collection
    for path in source.glob("pairs/*/record.json"):
        record = read_json(path)
        record.update(
            chunk=0,
            seconds=2,
            method="oracle",
            solver_steps=10,
            dtype="torch.bfloat16",
            model_path="/model",
            teacher_uses_text=True,
            teacher_caption_source="cached",
            target_text_source="empty",
            student_uses_text=False,
            student_uses_icl=False,
            noise_schedule="episode_stream",
        )
        save_json(path, record)
    target = tmp_path / "target"
    manifest = deepcopy(read_json(source / "manifest.json"))
    manifest.update(source_digest="new-source", settings={})
    manifest["jobs"][0]["submissions"] = []
    save_json(target / "manifest.json", manifest)
    return source, target


@pytest.mark.parametrize("mode", ["copy", "hardlink"])
def test_reuse_is_idempotent_self_contained_and_passes_quality(campaigns, mode):
    source, target = campaigns
    before = read_json(target / "manifest.json")
    preview = import_pairs(target, [source], mode=mode)
    assert preview["reusable_pairs"] == 6
    assert not (target / "pairs").exists()
    assert read_json(target / "manifest.json") == before
    result = import_pairs(target, [source], apply=True, mode=mode)
    assert result["reusable_pairs"] == 6
    assert (
        read_json(target / "jobs/collect_000000/summary.json")["status"] == "completed"
    )
    assert inspect_dataset(target)["passed"]
    imported = read_json(target / "pairs/0_10/record.json")
    assert imported["source_digest"] == "collected-source"
    assert Path(imported["pair"]).is_relative_to(target)
    assert Path(imported["reused_from"]["archived_record"]).is_file()
    assert report(target)["collection"]["reused_pairs"] == 6
    assert import_pairs(target, [source], apply=True)["reusable_pairs"] == 0
    original = read_json(source / "pairs/0_10/record.json")
    Path(original["pair"]).unlink()
    assert inspect_dataset(target)["passed"]


def test_corrupted_imported_tensor_fails_quality(campaigns):
    source, target = campaigns
    import_pairs(target, [source], apply=True)
    record = read_json(target / "pairs/0_10/record.json")
    Path(record["pair"]).write_bytes(b"corrupted")
    quality = inspect_dataset(target, check_tensors=False)
    assert not quality["passed"]
    assert any("tensors changed" in error for error in quality["errors"])


def test_reuse_rejects_protocol_changes_before_writing(campaigns):
    source, target = campaigns
    path = source / "pairs/0_20/record.json"
    record = read_json(path)
    record["solver_steps"] = 20
    save_json(path, record)
    with pytest.raises(ValueError, match="protocol differs"):
        import_pairs(target, [source], apply=True)
    assert not (target / "pairs").exists()


def test_reuse_rejects_submitted_target_and_changed_splits(campaigns):
    source, target = campaigns
    manifest = read_json(target / "manifest.json")
    manifest["jobs"][0]["submissions"] = [dict(job_id="1")]
    save_json(target / "manifest.json", manifest)
    with pytest.raises(ValueError, match="before submitting"):
        import_pairs(target, [source], apply=True)
    manifest["jobs"][0]["submissions"] = []
    manifest["jobs"][0]["pairs"][0]["split"] = "test"
    save_json(target / "manifest.json", manifest)
    with pytest.raises(ValueError, match="split|does not match destination"):
        import_pairs(target, [source], apply=True)


def test_partial_import_resumes_without_recollecting_completed_pairs(campaigns):
    from unittest.mock import Mock
    from experiments.noiseicl.execution import collect

    source, target = campaigns
    manifest = read_json(source / "manifest.json")
    original_first = manifest["jobs"][0]["pairs"][0]
    for pair in manifest["jobs"][0]["pairs"][1:]:
        (source / "pairs" / pair["id"] / "record.json").unlink()
    result = import_pairs(target, [source], apply=True)
    assert result["reusable_pairs"] == 1
    assert read_json(target / "jobs/collect_000000/summary.json")["status"] == "pending"
    destination_manifest = read_json(target / "manifest.json")
    job = dict(name="one", pairs=[original_first])
    client = Mock()
    assert collect(target, job, client, "new-source")["status"] == "completed"
    client.infer.assert_not_called()
    # Repair a job-summary interruption without copying or regenerating pairs.
    summary_path = target / "jobs/collect_000000/summary.json"
    summary_path.unlink()
    assert import_pairs(target, [source], apply=True)["reusable_pairs"] == 0
    assert summary_path.exists()
    assert inspect_dataset(target, check_tensors=False)["eligible_pairs"] == 1


def test_imported_dataset_can_be_resplit_with_explicit_view_receipts(
    campaigns, tmp_path
):
    from wan_va.noise_inversion.resplit import resplit_collection

    source, target = campaigns
    import_pairs(target, [source], apply=True)
    view = tmp_path / "split_view"
    assert resplit_collection(target, view)["pairs"] == 6
    assert inspect_dataset(view)["passed"]

"""Collection protocol checks and explicit provenance for imported noise pairs."""

from pathlib import Path

from .records import file_sha256

PROTOCOL_FIELDS = (
    "method",
    "solver_steps",
    "dtype",
    "model_path",
    "teacher_uses_text",
    "teacher_caption_source",
    "target_text_source",
    "student_uses_text",
    "student_uses_icl",
    "noise_schedule",
)


def collection_protocol(record):
    missing = [key for key in PROTOCOL_FIELDS if key not in record]
    if missing:
        raise ValueError(f"Missing collection protocol fields: {missing}")
    protocol = {key: record[key] for key in PROTOCOL_FIELDS}
    protocol["model_path"] = str(Path(protocol["model_path"]).resolve())
    return protocol


def verify_protocol(record, expected):
    actual = collection_protocol(record)
    different = [key for key in PROTOCOL_FIELDS if actual[key] != expected[key]]
    if different:
        raise ValueError(f"Collection protocol differs: {different}")


def verify_pair_provenance(record_path, record, manifest):
    imported = manifest.get("imported_pairs", {}).get(record["id"])
    if imported is None:
        if record.get("source_digest") != manifest["source_digest"]:
            raise ValueError("Pair source digest differs from collection source digest")
        if record.get("reused_from"):
            raise ValueError("Imported pair is missing its manifest receipt")
        return
    if record.get("source_digest") != imported["source_digest"]:
        raise ValueError("Imported source digest differs from receipt")
    if file_sha256(record_path) != imported["record_sha256"]:
        raise ValueError("Imported pair record changed after reuse")
    if file_sha256(record["pair"]) != imported["tensor_sha256"]:
        raise ValueError("Imported pair tensors changed after reuse")

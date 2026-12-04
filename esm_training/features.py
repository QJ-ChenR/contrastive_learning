"""Strict dual-pooling frozen ESM2 feature caches, independent of Torch."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

from dna_training.common import write_json
from dna_training.data import SPLITS, file_sha256
from .inputs import (ENCODER_FILES, POLICY, SCHEMA as INPUT_SCHEMA, InputBundle, _artifact_file, _read_rows, _require,
                     _valid_hash, _validate_rows, _write_rows, exact_input_overlap, load_inputs)


SCHEMA = "esm_frozen_features_v1"
FEATURE_POLICY_BASE = {
    "poolings": ["bos", "mean"],
    "bgc_pooling": "equal_token_mean",
    "normalization": "L2_after_BGC_mean",
    "token_normalization": None,
    "max_residues": 1021,
    "window_policy": "disjoint_full_coverage",
    "window_aggregation": "residue_count_weighted_mean_per_original_token",
    "mean_special_tokens": "exclude_BOS_EOS_PAD",
}


@dataclass
class FeatureBundle:
    root: Path
    ids: list[str]
    vectors: np.ndarray
    rows: list[dict[str, str]]
    metadata: dict
    fingerprint: dict
    _index: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self):
        self._index = {key: index for index, key in enumerate(self.ids)}

    def for_ids(self, ids):
        ids = list(ids)
        _require(len(ids) == len(set(ids)), "Duplicate requested feature IDs")
        missing = set(ids) - self._index.keys()
        _require(not missing, f"Unknown ESM feature IDs: {sorted(missing)}")
        return self.vectors[[self._index[key] for key in ids]].copy()


def _model_policy(model, policy):
    _require(isinstance(model, dict) and model.get("encoder") == "ESM2", "Expected ESM2 model metadata")
    _require(_valid_hash(model.get("checkpoint_sha256")), "Missing ESM2 checkpoint identity")
    for key in ("embedding_dim", "layer"):
        _require(isinstance(model.get(key), int) and not isinstance(model[key], bool) and model[key] > 0,
                 f"Invalid ESM2 {key}")
    _require(isinstance(policy, dict) and policy == {**FEATURE_POLICY_BASE, "input_policy": POLICY},
             "Frozen ESM2 pooling/window policy differs")


def _array(array, count, dimension, pooling):
    _require(isinstance(array, np.ndarray) and array.shape == (count, dimension),
             f"Wrong {pooling} feature shape")
    _require(array.dtype == np.dtype("float32"), f"{pooling} features must be float32")
    _require(np.isfinite(array).all(), f"Non-finite {pooling} vectors")
    norms = np.linalg.norm(array.astype(np.float64), axis=1)
    _require(np.allclose(norms, 1, atol=1e-5, rtol=0), f"{pooling} vectors must have unit L2 norm")


def save_features(output, input_bundle, vectors, model, policy, extra_metadata=None):
    """Write a new complete BOS/residue-mean cache; never overwrite a run."""
    destination = Path(output).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new ESM feature directory: {destination}")
    _require(isinstance(input_bundle, InputBundle), "Expected verified InputBundle")
    verified = load_inputs(input_bundle.root)
    _require(verified.metadata == input_bundle.metadata and verified.rows == input_bundle.rows
             and verified.tokens == input_bundle.tokens, "Input package changed before feature export")
    _require(not destination.is_relative_to(input_bundle.root), "Feature output overlaps input package")
    _model_policy(model, policy)
    _require(set(vectors) == {"bos", "mean"}, "Both BOS and residue-mean exports are required")
    for pooling in ("bos", "mean"):
        _array(vectors[pooling], len(verified.rows), model["embedding_dim"], pooling)
    metadata = {"schema": SCHEMA, "status": "complete", "sample_count": len(verified.rows),
                "dimension": model["embedding_dim"], "dtype": "float32",
                "input_fingerprint": verified.fingerprint,
                "input_package_fingerprint": verified.package_fingerprint,
                "model": model, "policy": policy,
                "encoder_source_sha256": verified.metadata["encoder_source_sha256"],
                "input_preparation_code_sha256": verified.metadata["preparation_code_sha256"],
                "input_preparation_versions": verified.metadata["versions"],
                "annotation_context": verified.metadata["annotation_context"],
                "training_ready": verified.metadata["training_ready"],
                "exact_input_overlap": verified.metadata["exact_input_overlap"]}
    extra_metadata = extra_metadata or {}
    _require(not set(extra_metadata) & (set(metadata) | {"artifacts_sha256"}), "Extra metadata overwrites required identity")
    metadata.update(extra_metadata)
    destination.mkdir(parents=True, exist_ok=False)
    _write_rows(destination / "manifest.tsv", verified.rows)
    for pooling in ("bos", "mean"):
        with (destination / f"{pooling}.npy").open("xb") as handle:
            np.save(handle, vectors[pooling], allow_pickle=False)
    metadata["artifacts_sha256"] = {name: file_sha256(destination / name)
                                    for name in ("manifest.tsv", "bos.npy", "mean.npy")}
    write_json(destination / "metadata.json", metadata)
    return load_features(destination, "mean")


def load_features(cache_dir, pooling, cohort=None):
    """Check both arrays and provenance, then expose one chosen pooling route."""
    _require(pooling in {"bos", "mean"}, "Pooling must be bos or mean")
    root = Path(cache_dir).expanduser().resolve()
    metadata = json.loads(_artifact_file(root, "metadata.json").read_text(encoding="utf-8"))
    _require(metadata.get("schema") == SCHEMA and metadata.get("status") == "complete",
             "Incomplete or unsupported ESM feature cache")
    _model_policy(metadata.get("model"), metadata.get("policy"))
    _require(metadata.get("dimension") == metadata["model"]["embedding_dim"]
             and metadata.get("dtype") == "float32", "Feature dimension/dtype metadata differs")
    hashes = metadata.get("artifacts_sha256", {})
    _require(set(hashes) == {"manifest.tsv", "bos.npy", "mean.npy"}, "Missing or unexpected ESM feature artifacts")
    for name, digest in hashes.items():
        _require(_valid_hash(digest) and file_sha256(_artifact_file(root, name)) == digest,
                 f"ESM feature artifact hash mismatch: {name}")
    rows = _read_rows(root / "manifest.tsv")
    ids = _validate_rows(rows)
    _require(metadata.get("sample_count") == len(rows), "ESM feature count mismatch")
    overlap = exact_input_overlap(rows)
    _require(metadata.get("exact_input_overlap") == overlap
             and metadata.get("training_ready") is overlap["training_ready"], "Feature leakage audit differs")
    package = metadata.get("input_package_fingerprint", {})
    _require(package.get("schema") == INPUT_SCHEMA and _valid_hash(package.get("metadata_sha256"))
             and set(package.get("artifacts_sha256", {})) == {"manifest.tsv", "tokens.jsonl"}
             and all(_valid_hash(digest) for digest in package["artifacts_sha256"].values()),
             "Missing frozen feature input-package identity")
    _require(package["artifacts_sha256"]["manifest.tsv"] == hashes["manifest.tsv"],
             "Feature manifest differs from input package")
    encoder = metadata.get("encoder_source_sha256", {})
    _require(set(encoder) == set(ENCODER_FILES) and all(_valid_hash(value) for value in encoder.values()),
             "Missing frozen encoder source identity")
    input_fingerprint = metadata.get("input_fingerprint", {})
    _require(input_fingerprint.get("schema") == "dna_training_cohort_v1", "Missing chemical-cohort identity")
    split_ids = {split: [row["sample_id"] for row in rows if row["split"] == split] for split in SPLITS}
    _require({split: len(ids) for split, ids in split_ids.items()} == input_fingerprint.get("split_counts"),
             "Feature coverage differs from chemical cohort")
    if cohort is not None:
        _require(input_fingerprint == cohort.fingerprint, "ESM features belong to a different chemical cohort")
        if isinstance(cohort, InputBundle):
            _require(rows == cohort.rows and package == cohort.package_fingerprint, "Feature/input package identity differs")
        else:
            _require(split_ids == cohort.ids_by_split, "ESM internal IDs/order differ from cohort")
            for row in rows:
                if row["split"] not in SPLITS:
                    continue
                original = cohort.records[row["sample_id"]]
                for key in ("gbk_sha256", "dna_sha256", "record_id", "homology_group_id"):
                    _require(row[key] == original[key], f"ESM/cohort {key} mismatch")
    arrays = {}
    for route in ("bos", "mean"):
        array = np.load(root / f"{route}.npy", allow_pickle=False)
        _array(array, len(rows), metadata["dimension"], route)
        arrays[route] = array
    fingerprint = {"schema": SCHEMA, "pooling": pooling,
                   "metadata_sha256": file_sha256(root / "metadata.json"), "artifacts_sha256": hashes}
    return FeatureBundle(root, ids, arrays[pooling], rows, metadata, fingerprint)

"""Frozen ESM2 export: BOS and residue mean share every backbone forward.

Input tokens retain the existing aSDomain/whole-CDS policy. Long tokens are
split into disjoint windows, merged by residue count, and only then averaged
with equal token weights at BGC level. No sequence or token is dropped.
"""

from __future__ import annotations

import importlib.util
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import time

import numpy as np

from dna_training.common import sha256, write_json


# Identity recorded by the existing B/E/G/H ESM2 exports. An explicit override
# supports a separately documented checkpoint; dimensions/layer remain fixed.
ESM2_CHECKPOINT_SHA256 = "ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c"
SOURCE_FILES = ("data_preparation/feature_inputs.py", "data_preparation/frozen_esm.py")
MAX_RESIDUES = 1021


def _versions():
    versions = {"python": platform.python_version()}
    for package in ("torch", "numpy", "biopython", "fair-esm"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _source_hashes(encoder_project):
    root = Path(encoder_project).expanduser().resolve()
    return {name: sha256(root / name) for name in SOURCE_FILES}


def _load_encoder(bundle, encoder_project, checkpoint, *, device, batch_size,
                  trusted, expected_checkpoint_sha256):
    """Use the already-audited local loader, bound to the prepared input code."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not (device == "cpu" or device == "cuda" or device.startswith("cuda:")):
        raise ValueError("device must be cpu, cuda, or cuda:N")
    sources = _source_hashes(encoder_project)
    if sources != bundle.metadata["encoder_source_sha256"]:
        raise ValueError("Encoder/parser source differs from the prepared ESM input package")
    checkpoint = Path(checkpoint).expanduser().resolve()
    expected = expected_checkpoint_sha256
    if (not isinstance(expected, str) or len(expected) != 64
            or any(c not in "0123456789abcdef" for c in expected)):
        raise ValueError("expected_checkpoint_sha256 must be a lowercase SHA256")
    if sha256(checkpoint) != expected:
        raise ValueError("ESM2 checkpoint SHA256 does not match the fixed export protocol")
    path = Path(encoder_project).expanduser().resolve() / SOURCE_FILES[1]
    spec = importlib.util.spec_from_file_location("_esm_training_source_frozen_esm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    encoder = module.FrozenESM2.from_checkpoint(
        checkpoint, device=device, pooling="bos", max_residues=MAX_RESIDUES,
        batch_size=batch_size, trusted=trusted,
    )
    if encoder.checkpoint_sha256 != expected:
        raise ValueError("ESM2 checkpoint changed while it was being loaded")
    if encoder.layer != 33 or encoder.embedding_dim != 1280:
        raise ValueError("This protocol requires ESM2 t33 / 1280-dimensional features")
    if _source_hashes(encoder_project) != sources:
        raise ValueError("Encoder/parser source changed during model loading")
    encoder.model.float()
    encoder.model.requires_grad_(False)
    encoder.model.eval()
    return encoder


def encode_dual(encoder, tokens):
    """Return both unnormalized [original_tokens, D] pools using one pass.

    ``encoder`` is the existing FrozenESM2 wrapper. Keeping this helper separate
    permits deterministic tensor-model tests without downloading model weights.
    """
    import torch

    tokens = list(tokens)
    if not tokens:
        raise ValueError("Cannot encode an empty BGC")
    windows, lengths = [], []
    for token_index, token in enumerate(tokens):
        sequence = token["sequence"]
        intervals = encoder._windows(sequence)
        lengths.append(len(sequence))
        for start, end in intervals:
            windows.append((token_index, sequence[start:end]))
    outputs = {pooling: torch.zeros(len(tokens), encoder.embedding_dim, dtype=torch.float32)
               for pooling in ("bos", "mean")}
    encoder.model.requires_grad_(False)
    encoder.model.eval()
    with torch.inference_mode():
        for offset in range(0, len(windows), encoder.batch_size):
            batch = windows[offset:offset + encoder.batch_size]
            _, strings, batch_tokens = encoder.batch_converter(
                [(str(index), sequence) for index, sequence in batch]
            )
            if list(strings) != [sequence for _, sequence in batch]:
                raise ValueError("ESM batch conversion changed input sequences")
            expected_lengths = torch.tensor([len(sequence) + 2 for sequence in strings])
            actual_lengths = (batch_tokens != encoder.alphabet.padding_idx).sum(dim=1).cpu()
            if not torch.equal(expected_lengths, actual_lengths):
                raise ValueError("ESM tokenization changed sequence lengths")
            representations = encoder.model(
                batch_tokens.to(encoder.device), repr_layers=[encoder.layer],
                return_contacts=False,
            )["representations"][encoder.layer]
            if (representations.shape[:2] != batch_tokens.shape
                    or representations.shape[-1] != encoder.embedding_dim):
                raise ValueError("Unexpected ESM representation shape")
            for batch_index, (token_index, sequence) in enumerate(batch):
                vectors = {
                    "bos": representations[batch_index, 0].float(),
                    "mean": representations[batch_index, 1:len(sequence) + 1].float().mean(dim=0),
                }
                weight = len(sequence) / lengths[token_index]
                for pooling, vector in vectors.items():
                    vector = vector.detach().to(device="cpu", dtype=torch.float32)
                    if not torch.isfinite(vector).all():
                        raise FloatingPointError(f"Non-finite {pooling} ESM vector for token {token_index}")
                    outputs[pooling][token_index] += vector * weight
    for pooling, values in outputs.items():
        if not torch.isfinite(values).all():
            raise FloatingPointError(f"Non-finite merged {pooling} ESM vectors")
    return outputs


def pool_bgc(token_vectors):
    """Equal token mean followed by L2, preserving the existing BGC baseline."""
    import torch

    if token_vectors.ndim != 2 or not token_vectors.shape[0]:
        raise ValueError("BGC pooling requires a nonempty token matrix")
    pooled = token_vectors.float().mean(dim=0)
    norm = torch.linalg.vector_norm(pooled)
    if not torch.isfinite(pooled).all() or not torch.isfinite(norm) or norm <= 0:
        raise FloatingPointError("BGC mean must be finite and have a nonzero norm")
    return (pooled / norm).detach().cpu().numpy().copy()


def _statistics(tokens):
    lengths = [len(token["sequence"]) for token in tokens]
    return {
        "token_count": len(lengths), "residue_count": sum(lengths),
        "max_token_residues": max(lengths),
        "window_count": sum((length + MAX_RESIDUES - 1) // MAX_RESIDUES for length in lengths),
        "long_token_count": sum(length > MAX_RESIDUES for length in lengths),
    }


def _model_metadata(encoder):
    return {
        "encoder": "ESM2", "model_name": "esm2_t33_650M_UR50D",
        "checkpoint_path": encoder.checkpoint_path,
        "checkpoint_sha256": encoder.checkpoint_sha256,
        "layer": encoder.layer, "embedding_dim": encoder.embedding_dim,
        "dtype": "float32", "frozen": True,
    }


def _output_path(output, input_dir):
    path = Path(output).expanduser().resolve()
    if path.exists():
        raise FileExistsError(f"Choose a new ESM export directory: {path}")
    if path.is_relative_to(Path(input_dir).expanduser().resolve()):
        raise ValueError("Export output must not be inside the immutable input package")
    return path


def export_features(input_dir, encoder_project, checkpoint, output, *, device="cuda",
                    batch_size=8, trusted=False,
                    expected_checkpoint_sha256=ESM2_CHECKPOINT_SHA256):
    """Export both pooling arms for every prepared BGC in fixed manifest order."""
    from .features import FEATURE_POLICY_BASE, save_features
    from .inputs import load_inputs

    destination = _output_path(output, input_dir)
    bundle = load_inputs(input_dir)
    initial_metadata_sha256 = sha256(bundle.root / "metadata.json")
    started = time.monotonic()
    encoder = _load_encoder(
        bundle, encoder_project, checkpoint, device=device, batch_size=batch_size,
        trusted=trusted, expected_checkpoint_sha256=expected_checkpoint_sha256,
    )
    load_seconds = time.monotonic() - started
    vectors = {pooling: [] for pooling in ("bos", "mean")}
    statistics = []
    inference_started = time.monotonic()
    for index, row in enumerate(bundle.rows):
        key = row["sample_id"]
        tokens = bundle.tokens[key]
        encoded = encode_dual(encoder, tokens)
        for pooling in vectors:
            vectors[pooling].append(pool_bgc(encoded[pooling]))
        statistics.append({"sample_id": key, **_statistics(tokens)})
        if (index + 1) % 25 == 0 or index + 1 == len(bundle.rows):
            print(f"ESM2 dual pooling: {index + 1}/{len(bundle.rows)} BGCs", flush=True)
    inference_seconds = time.monotonic() - inference_started
    # Revalidate the package after inference, before signing its output cache.
    load_inputs(input_dir)
    if sha256(bundle.root / "metadata.json") != initial_metadata_sha256:
        raise ValueError("ESM input package changed during inference")
    if _source_hashes(encoder_project) != bundle.metadata["encoder_source_sha256"]:
        raise ValueError("Encoder/parser source changed during inference")
    arrays = {pooling: np.stack(rows).astype(np.float32, copy=False)
              for pooling, rows in vectors.items()}
    saved = save_features(
        destination, bundle, arrays, _model_metadata(encoder),
        {**FEATURE_POLICY_BASE, "input_policy": bundle.metadata["policy"]},
        extra_metadata={
            "export": {
                "device": str(encoder.device), "batch_size": batch_size,
                "precision": "float32", "poolings_share_backbone_forward": True,
                "model_load_seconds": load_seconds, "inference_seconds": inference_seconds,
                "versions": _versions(), "export_source_sha256": sha256(__file__),
                "sample_statistics": statistics,
            },
        },
    )
    return saved.metadata


def probe_features(input_dir, encoder_project, checkpoint, output, *, device="cuda",
                   batch_size=8, trusted=False,
                   expected_checkpoint_sha256=ESM2_CHECKPOINT_SHA256):
    """Check real-checkpoint dual-pool parity on representative complete BGCs."""
    from .inputs import load_inputs

    destination = _output_path(output, input_dir)
    bundle = load_inputs(input_dir)
    initial_metadata_sha256 = sha256(bundle.root / "metadata.json")
    stats = {row["sample_id"]: _statistics(bundle.tokens[row["sample_id"]]) for row in bundle.rows}
    # Resource probes use train examples when available, avoiding test selection.
    eligible = [row["sample_id"] for row in bundle.rows if row["split"] == "train"]
    selection_source = "train"
    if not eligible:
        selection_source = "non_test"
        eligible = [row["sample_id"] for row in bundle.rows if row["split"] != "test"]
    if not eligible:
        raise ValueError("Probe requires train or external inputs; test-only probes are not supported")
    ordered = sorted(eligible, key=lambda key: (stats[key]["residue_count"], key))
    selected = list(dict.fromkeys([
        ordered[0], ordered[len(ordered) // 2], ordered[-1],
        max(ordered, key=lambda key: (stats[key]["max_token_residues"], key)),
    ]))
    started = time.monotonic()
    encoder = _load_encoder(
        bundle, encoder_project, checkpoint, device=device, batch_size=batch_size,
        trusted=trusted, expected_checkpoint_sha256=expected_checkpoint_sha256,
    )
    rows, vectors = [], {pooling: [] for pooling in ("bos", "mean")}
    for key in selected:
        dual = encode_dual(encoder, bundle.tokens[key])
        errors = {}
        for pooling in ("bos", "mean"):
            encoder.pooling = pooling
            reference = encoder.encode(bundle.tokens[key])
            difference = float((reference - dual[pooling]).abs().max())
            if difference > 1e-5:
                raise ValueError(f"Dual-pooling parity failed for {key}/{pooling}: {difference}")
            errors[pooling] = difference
            vectors[pooling].append(pool_bgc(dual[pooling]))
        rows.append({"sample_id": key, **stats[key], "token_pool_max_abs_error": errors})
    load_inputs(input_dir)
    if sha256(bundle.root / "metadata.json") != initial_metadata_sha256:
        raise ValueError("ESM input package changed during probe")
    if _source_hashes(encoder_project) != bundle.metadata["encoder_source_sha256"]:
        raise ValueError("Encoder/parser source changed during probe")
    destination.mkdir(parents=True, exist_ok=False)
    arrays = {pooling: np.stack(values).astype(np.float32, copy=False)
              for pooling, values in vectors.items()}
    np.savez(destination / "embeddings.npz", ids=np.asarray(selected), **arrays)
    with np.load(destination / "embeddings.npz", allow_pickle=False) as restored:
        if restored["ids"].tolist() != selected or any(
            not np.array_equal(restored[pooling], values) for pooling, values in arrays.items()
        ):
            raise ValueError("Probe cache save/reload did not preserve vectors")
    result = {
        "schema": "esm_frozen_probe_v1", "status": "passed", "model": _model_metadata(encoder),
        "input_metadata_sha256": initial_metadata_sha256,
        "encoder_source_sha256": bundle.metadata["encoder_source_sha256"],
        "export_source_sha256": sha256(__file__), "versions": _versions(),
        "device": str(encoder.device), "batch_size": batch_size,
        "elapsed_seconds": time.monotonic() - started,
        "selection": "min_median_max_total_residues_and_longest_token",
        "selection_source": selection_source,
        "samples": rows, "tolerance": 1e-5, "cache_roundtrip_max_abs_error": 0.0,
        "artifacts_sha256": {"embeddings.npz": sha256(destination / "embeddings.npz")},
    }
    write_json(destination / "metadata.json", result)
    return result

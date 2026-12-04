"""Read-only selected-checkpoint inference for the fixed 20-query manual audit.

The portable input inventory is verified before loading training artifacts or
the original cohort. Only the selected test queries and a few validation
preflight sequences are encoded; saved gallery vectors are never recomputed.
Legacy head runs are tied to their saved validation vectors through their
verified frozen-base cache because those checkpoints predate snapshots.
"""
from __future__ import annotations

import gc
import hashlib
from pathlib import Path
import time

import numpy as np

from .common import package_versions, sha256, source_hashes, write_json
from .config import load_config
from .external_export import (
    RUN_FILES, _canonical, _checked_snapshot, _check_loaded_adapters, _json,
    _preflight, _relative_file, _rows, _selected_run, _unit_vectors,
)


QUERY_COUNT = 20
GALLERY_COUNT = 1443
WIDTH = 256
PREFLIGHT_ATOL = 1e-4
HEAD_REFERENCE_ATOL = 1e-5
HEAD_RUN_FILES = (*RUN_FILES, "base_features.npz", "base_features.json")


def _verified_inputs(inputs):
    """Check every packaged byte before interpreting its tables or vectors."""
    protocol = _json(inputs / "protocol.json")
    if (protocol.get("schema") != "manual_retrieval_inputs_v1"
            or protocol.get("status") != "complete"
            or protocol.get("query_count") != QUERY_COUNT
            or protocol.get("gallery_count") != GALLERY_COUNT):
        raise ValueError("Expected complete manual_retrieval_inputs_v1 with 20 queries and 1443 candidates")
    artifacts = protocol.get("artifact_sha256")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("Input protocol lacks its complete artifact inventory")
    actual = {p.relative_to(inputs).as_posix() for p in inputs.rglob("*") if p.is_file()}
    if actual != set(artifacts) | {"protocol.json"} or "protocol.json" in artifacts:
        raise ValueError("Input artifact inventory differs from the packaged files")
    for name, checksum in artifacts.items():
        if sha256(_relative_file(inputs, name)) != checksum:
            raise ValueError(f"Input artifact hash mismatch: {name}")
    ids = protocol.get("query_ids")
    if (not isinstance(ids, list) or len(ids) != QUERY_COUNT
            or any(not isinstance(key, str) or not key or key != key.strip()
                   or Path(key).name != key or key in {".", ".."} for key in ids)
            or len(set(ids)) != QUERY_COUNT or protocol.get("query_split") != "test"
            or protocol.get("seed") != 42):
        raise ValueError("Expected 20 distinct fixed test queries selected with seed 42")
    required = {"queries.tsv", "gallery_head.npz", "gallery_lora.npz", "catalog.json"}
    required.update(f"query_dna/{key}.txt" for key in ids)
    if not required <= set(artifacts):
        raise ValueError("Input artifact inventory is missing a required audit file")
    checkpoints = protocol.get("source_checkpoints", {})
    if set(checkpoints) != {"head", "lora"}:
        raise ValueError("Both selected head and LoRA checkpoint identities are required")
    for mode, value in checkpoints.items():
        checksum = value.get("sha256")
        epoch = value.get("epoch")
        if (not isinstance(checksum, str) or len(checksum) != 64
                or set(checksum) - set("0123456789abcdef")
                or isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0):
            raise ValueError(f"Invalid selected {mode} checkpoint identity")
    rows = _rows(inputs / "queries.tsv")
    if [row["sample_id"] for row in rows] != ids:
        raise ValueError("Query table differs from protocol query order")
    sequences = {}
    from Bio.Seq import Seq

    for row in rows:
        key = row["sample_id"]
        sequence = (inputs / "query_dna" / f"{key}.txt").read_text(encoding="ascii").strip()
        if not sequence or set(sequence) - set("ACGTRYSWKMBDHVN"):
            raise ValueError(f"Empty or unsupported original-orientation DNA for {key}")
        canonical = min(sequence, str(Seq(sequence).reverse_complement()))
        if (len(sequence) != int(row["dna_length_bp"])
                or hashlib.sha256(sequence.encode("ascii")).hexdigest() != row["dna_sha256"]
                or hashlib.sha256(canonical.encode("ascii")).hexdigest()
                != row["dna_rc_canonical_sha256"]):
            raise ValueError(f"Portable query sequence metadata differs for {key}")
        sequences[key] = sequence
    galleries = {}
    for mode in ("head", "lora"):
        with np.load(inputs / f"gallery_{mode}.npz", allow_pickle=False) as data:
            gallery_ids = data["ids"].tolist()
            values = data["embeddings"].copy()
        if (len(gallery_ids) != GALLERY_COUNT or len(set(gallery_ids)) != GALLERY_COUNT
                or any(not isinstance(key, str) or not key for key in gallery_ids)
                or set(ids) & set(gallery_ids)):
            raise ValueError(f"Invalid {mode} gallery IDs or a test query entered the gallery")
        _unit_vectors(values, GALLERY_COUNT, WIDTH)
        galleries[mode] = (gallery_ids, values)
    if set(galleries["head"][0]) != set(galleries["lora"][0]):
        raise ValueError("Head and LoRA candidate cohorts differ")
    return protocol, rows, sequences, galleries


def _selected_head(run):
    """Read the selected legacy head without assuming a validation snapshot."""
    import torch
    from .runtime import load_state

    hashes = {name: sha256(run / name) for name in HEAD_RUN_FILES}
    state = load_state(run / "best.pt")
    summary, record = _json(run / "summary.json"), _json(run / "run.json")
    config, history = _json(run / "config.json"), _json(run / "history.json")
    if (config["mode"] != "head" or summary["mode"] != "head"
            or summary["status"] != "completed" or state["model"]["identity"]["mode"] != "head"
            or state["model"]["adapters"] or state["signature"] != record["signature"]
            or _canonical(state["config"]) != _canonical(config)
            or state["epoch"] != state["best_epoch"] or state["epoch"] != summary["best_epoch"]
            or record["selection"] != "validation_vs_train_gallery_ndcg@10_gain_S"
            or record["test_used_for_training_or_selection"] or summary["test_evaluated"]):
        raise ValueError("Expected the completed, chemical-validation-selected head best.pt")
    if (not history or [row["epoch"] for row in history] != list(range(len(history)))
            or history[-1]["epoch"] != summary["completed_epochs"]
            or history[-1]["optimizer_step"] != summary["optimizer_steps"]):
        raise ValueError("Incomplete head training history")
    best_epoch, score = 0, history[0]["validation"]["ndcg_at_k"]
    for row in history[1:]:
        selected = row["validation"]["ndcg_at_k"] > score + config["min_delta"]
        if row["selected"] != selected:
            raise ValueError("Head checkpoint selection history disagrees with min_delta")
        if selected:
            best_epoch, score = row["epoch"], row["validation"]["ndcg_at_k"]
    if (best_epoch != state["epoch"] or score != state["best_score"]
            or history[best_epoch]["validation"] != summary["best_validation"]
            or history[best_epoch]["optimizer_step"] != state["optimizer_step"]):
        raise ValueError("Saved head checkpoint is not the selected validation optimum")
    identity = state["model"]["identity"]
    if (config["max_tokens"] is not None or identity["embedding_dim"] != WIDTH
            or identity["projection"] != "linear_without_bias"
            or state["model"].get("schema") != "dna_encoder_trainable_v1"
            or set(state["model"]["head"]) != {"weight"}):
        raise ValueError("Expected an untruncated full-DNA 256-D linear head")
    weight = state["model"]["head"]["weight"]
    if (not isinstance(weight, torch.Tensor) or weight.dtype != torch.float32
            or tuple(weight.shape) != (WIDTH, identity["hidden_size"])
            or not torch.isfinite(weight).all()):
        raise ValueError("Invalid selected head projection weight")
    return state, summary, record, hashes


def _head_reference(state, cohort, run):
    from scripts.evaluate_head_begh import project_cpu
    from .metrics import retrieval_metrics

    meta = _json(run / "base_features.json")
    signature_hash = hashlib.sha256(_canonical(state["signature"]).encode()).hexdigest()
    if (meta.get("kind") != "normalized_frozen_base"
            or meta.get("signature") != signature_hash
            or meta.get("sha256") != sha256(run / "base_features.npz")):
        raise ValueError("Head frozen-base cache identity/hash mismatch")
    queries, gallery = cohort.ids_by_split["validation"], cohort.ids_by_split["train"]
    ids = gallery + queries
    with np.load(run / "base_features.npz", allow_pickle=False) as data:
        if data["ids"].tolist() != ids:
            raise ValueError("Head frozen-base cache differs from train/validation order")
        base = data["embeddings"].copy()
    _unit_vectors(base, len(ids), state["model"]["identity"]["hidden_size"])
    arrays = {}
    with np.load(run / "validation/embeddings.npz", allow_pickle=False) as data:
        for kind, expected in (("query", queries), ("gallery", gallery)):
            if data[kind + "_ids"].tolist() != expected:
                raise ValueError("Head saved validation IDs differ from the original split")
            arrays[kind] = data[kind + "_embeddings"].copy()
            _unit_vectors(arrays[kind], len(expected), WIDTH)
    rebuilt = project_cpu(base, state["model"]["head"]["weight"].detach().cpu().contiguous())
    error = float(np.max(np.abs(rebuilt - np.concatenate((arrays["gallery"], arrays["query"])))))
    if not np.isfinite(error) or error > HEAD_REFERENCE_ATOL:
        raise ValueError(f"Selected head fails saved validation reconstruction: {error}")
    metrics = retrieval_metrics(queries, gallery, arrays["query"], arrays["gallery"],
                                cohort.scores(queries, gallery),
                                k=state["signature"]["settings"]["eval_k"])
    if not np.isclose(metrics["aggregate"]["ndcg_at_k"], state["best_score"], rtol=0, atol=1e-12):
        raise ValueError("Head saved validation vectors do not reproduce the selected score")
    return dict(zip(queries, arrays["query"])), {
        "status": "passed", "method": "selected head reconstruction of verified frozen-base cache",
        "sample_count": len(ids), "atol": HEAD_REFERENCE_ATOL, "max_abs_error": error,
        "selected_validation_ndcg_reproduced": True,
    }


def _check_query_cohort(protocol, rows, sequences, cohort):
    if cohort.fingerprint != protocol["cohort_fingerprint"]:
        raise ValueError("Input package and local training cohort fingerprints differ")
    if not set(protocol["query_ids"]) <= set(cohort.ids_by_split["test"]):
        raise ValueError("Every audit query must belong to the original internal test partition")
    expected = np.random.default_rng(protocol["seed"]).choice(
        sorted(cohort.ids_by_split["test"]), QUERY_COUNT, replace=False,
    ).tolist()
    if protocol["query_ids"] != expected:
        raise ValueError("Audit queries differ from the fixed seed-42 sampling protocol")
    for row in rows:
        key = row["sample_id"]
        original = cohort.records[key]
        if (original["split_status"] != "test" or original["dna_sha256"] != row["dna_sha256"]
                or original["dna_rc_canonical_sha256"] != row["dna_rc_canonical_sha256"]
                or int(original["dna_length_bp"]) != int(row["dna_length_bp"])
                or cohort.sequence(key) != sequences[key]):
            raise ValueError(f"Portable query differs from the original test BGC: {key}")


def _check_internal_gallery(gallery, cohort, run):
    ids, values = gallery
    indices = {key: index for index, key in enumerate(ids)}
    if set(ids) & set(cohort.ids_by_split["test"]):
        raise ValueError("The prepared gallery must not contain original test-partition samples")
    with np.load(run / "validation/embeddings.npz", allow_pickle=False) as data:
        for kind, split in (("gallery", "train"), ("query", "validation")):
            expected = cohort.ids_by_split[split]
            if (data[kind + "_ids"].tolist() != expected or not set(expected) <= set(indices)
                    or not np.array_equal(values[[indices[key] for key in expected]],
                                          data[kind + "_embeddings"])):
                raise ValueError("Prepared gallery differs from the selected train/validation vectors")


def _encode_queries(mode, config, state, reference, cohort, run, rows, sequences, output):
    import torch
    from .engine import seed_everything
    from .model import load_encoder
    from .runtime import _state_hash, encode_ids

    seed_everything(config.seed)
    model = None
    try:
        model = load_encoder(config.model_settings())
        model.load_trainable_state(state["model"])
        saved_hash = _state_hash(state["model"])
        if _state_hash(model.trainable_state()) != saved_hash:
            raise ValueError(f"Loaded {mode} tensors differ from the selected checkpoint")
        layer_count = _check_loaded_adapters(model, state["model"]) if mode == "lora" else 0
        model.eval()
        model.requires_grad_(False)
        preflight = _preflight(model, cohort, run, reference, PREFLIGHT_ATOL)
        tokens, token_rows = {}, []
        for row in rows:
            key = row["sample_id"]
            tokens[key], token_info = model.tokenize(sequences[key])
            if (token_info["sequence_sha256"] != row["dna_sha256"]
                    or token_info["sequence_length"] != int(row["dna_length_bp"])
                    or token_info["sequence_mode"] != "full" or token_info["window_count"] != 1
                    or token_info["content_token_count"] <= 0
                    or token_info["token_count"] != token_info["content_token_count"]
                    or token_info["total_input_tokens"] != token_info["content_token_count"] + 2):
                raise ValueError(f"Incomplete or changed query tokenization for {key}")
            token_rows.append({"sample_id": key, **token_info})
        ids = [row["sample_id"] for row in rows]
        values = encode_ids(model, tokens, ids)
        norm_error = _unit_vectors(values, QUERY_COUNT, WIDTH)
        if _state_hash(model.trainable_state()) != saved_hash:
            raise ValueError(f"Selected {mode} weights changed during query inference")
        np.savez(output / f"{mode}.npz", ids=np.asarray(ids), embeddings=values)
        print(f"Exported {mode}: {len(ids)} internal test queries x {WIDTH}", flush=True)
        return {"model_state_sha256": saved_hash, "model": model.metadata,
                "preflight": preflight, "token_lengths": token_rows,
                "loaded_lora_modules": layer_count, "max_unit_norm_error": norm_error,
                "inference_config": config.to_dict()}
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def export_queries(inputs, output, head_run, lora_run, project_root, backbone=None, device=None):
    """Export both fixed selected models' query vectors to a new directory.

    ``backbone`` optionally relocates the complete original model, tokenizer and
    configuration directory. All saved settings are preserved except explicit
    project/device/path overrides; a device override never changes precision or
    attention implementation. Returned metadata is also saved as metadata.json.
    """
    inputs, output, head_run, lora_run, project_root = (
        Path(path).expanduser().resolve()
        for path in (inputs, output, head_run, lora_run, project_root)
    )
    if output.exists():
        raise FileExistsError(f"Choose a new query export directory: {output}")
    if any(output.is_relative_to(path) for path in (inputs, head_run, lora_run)):
        raise ValueError("Query output must be outside read-only inputs and training runs")
    protocol_hash = sha256(inputs / "protocol.json")
    protocol, rows, sequences, galleries = _verified_inputs(inputs)
    if sha256(inputs / "protocol.json") != protocol_hash:
        raise ValueError("Input protocol changed during input verification")
    # Do this before importing inference dependencies or loading either model.
    from .data import load_cohort

    overrides = {"project_root": str(project_root), "device": device}
    if backbone is not None:
        overrides.update({name: str(Path(backbone).expanduser().resolve())
                          for name in ("checkpoint", "tokenizer_path", "config_path")})
    runs = {"head": head_run, "lora": lora_run}
    configs = {mode: load_config(run / "config.json", overrides) for mode, run in runs.items()}
    cohort = load_cohort(project_root, configs["head"].path("split_dir"), configs["head"].path("matrix_path"))
    _check_query_cohort(protocol, rows, sequences, cohort)
    # Different paths may relocate equal bytes. Verify the LoRA source rather
    # than assuming the two saved configurations point to the same snapshot.
    lora_cohort = load_cohort(project_root, configs["lora"].path("split_dir"), configs["lora"].path("matrix_path"))
    if lora_cohort.fingerprint != cohort.fingerprint or lora_cohort.ids_by_split != cohort.ids_by_split:
        raise ValueError("Selected head and LoRA runs use different training cohorts")
    bundles = {}
    for mode, run in runs.items():
        expected = protocol["source_checkpoints"][mode]
        if sha256(run / "best.pt") != expected["sha256"]:
            raise ValueError(f"Selected {mode} best.pt differs from the prepared gallery checkpoint")
        state, summary, record, hashes = _selected_head(run) if mode == "head" else _selected_run(run)
        if (state["epoch"] != expected["epoch"] or state["signature"]["input"] != cohort.fingerprint
                or hashes["best.pt"] != expected["sha256"]):
            raise ValueError(f"Selected {mode} checkpoint epoch/cohort differs from the input package")
        if mode == "head":
            reference, reference_check = _head_reference(state, cohort, run)
        else:
            reference = _checked_snapshot(state, cohort, run)
            reference_check = {"status": "passed", "method": "checkpoint validation snapshot",
                               "selected_validation_ndcg_reproduced": True}
        _check_internal_gallery(galleries[mode], cohort, run)
        bundles[mode] = (state, summary, record, hashes, reference, reference_check)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        models = {}
        for mode, run in runs.items():
            state, summary, record, hashes, reference, reference_check = bundles[mode]
            result = _encode_queries(mode, configs[mode], state, reference, cohort, run,
                                     rows, sequences, output)
            models[mode] = {**result, "checkpoint_sha256": hashes["best.pt"], "epoch": state["epoch"],
                            "optimizer_step": state["optimizer_step"], "selection": record["selection"],
                            "best_validation": summary["best_validation"],
                            "saved_validation_check": reference_check, "run_artifact_sha256": hashes}
        # A failed or concurrently modified export must never acquire a complete
        # marker. The read-only sources are checked again after both inferences.
        _verified_inputs(inputs)
        if sha256(inputs / "protocol.json") != protocol_hash:
            raise ValueError("Input protocol changed during inference")
        for mode, run in runs.items():
            if any(sha256(run / name) != checksum
                   for name, checksum in bundles[mode][3].items()):
                raise ValueError(f"Read-only {mode} run changed during inference")
        code = source_hashes()
        entry = Path(__file__).resolve().parents[1] / "scripts/evaluate_head_begh.py"
        code["scripts/evaluate_head_begh.py"] = sha256(entry)
        for mode in models:
            models[mode]["training_code_differences"] = [
                name for name, checksum in bundles[mode][0]["signature"]["code"].items()
                if code.get(name) != checksum
            ]
        metadata = {
            "schema": "manual_retrieval_queries_v1", "status": "complete",
            "inputs_protocol_sha256": protocol_hash, "query_ids": protocol["query_ids"],
            "query_split": "test", "seed": protocol["seed"], "sample_count": QUERY_COUNT,
            "test_metrics_computed": False, "gallery_reencoded": False,
            "embedding_dim": WIDTH, "dtype": "float32", "centering_applied": False,
            "sequence_policy": "full original DNA orientation; UNK retained; no truncation or filtering",
            "cohort_fingerprint": cohort.fingerprint, "models": models,
            "artifact_sha256": {f"{mode}.npz": sha256(output / f"{mode}.npz") for mode in models},
            "versions": package_versions(), "code_sha256": code,
            "inference_seconds_including_preflight": time.monotonic() - started,
        }
        write_json(output / "metadata.json", metadata)
        return metadata
    except Exception as error:
        write_json(output / "failure.json", {"status": "failed", "type": type(error).__name__, "error": str(error)})
        raise

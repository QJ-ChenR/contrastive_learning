"""Selected LoRA checkpoint inference for a fixed, portable external DNA cohort.

Training directories are read-only. No optimizer, resume/repair, frozen feature
cache, centering, clustering, or test-set selection is used by this module.
Torch imports are confined to inference helpers; verification works on CPU with
NumPy alone and never dereferences recorded server paths.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .common import package_versions, sha256, source_hashes, write_json, write_tsv
from .config import load_config
from .external_inputs import DATASETS, DATASET_COUNTS, load_inputs, read_sequence


RUN_FILES = ("best.pt", "config.json", "run.json", "summary.json", "history.json",
             "token_lengths.tsv", "validation/embeddings.npz")


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def _canonical(value):
    return json.dumps(value, sort_keys=True)


def _relative_file(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Expected a safe relative artifact path: {name}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        raise ValueError(f"Missing or escaped artifact: {name}")
    return resolved


def _unit_vectors(values, count, width):
    if (values.dtype != np.float32 or values.shape != (count, width)
            or not np.isfinite(values).all()):
        raise ValueError("Embedding dtype, shape or finiteness mismatch")
    error = float(np.max(np.abs(np.linalg.norm(values.astype(np.float64), axis=1) - 1)))
    if error > 1e-5:
        raise ValueError(f"Embeddings are not unit vectors: max norm error {error}")
    return error


def _selected_run(run):
    from .runtime import load_state

    hashes = {name: sha256(run / name) for name in RUN_FILES}
    state = load_state(run / "best.pt")
    summary, record = _json(run / "summary.json"), _json(run / "run.json")
    config, history = _json(run / "config.json"), _json(run / "history.json")
    if (config["mode"] != "lora" or summary["mode"] != "lora"
            or summary["status"] != "completed" or state["model"]["identity"]["mode"] != "lora"
            or not state["model"]["adapters"] or state["signature"] != record["signature"]
            or _canonical(state["config"]) != _canonical(config)
            or state["epoch"] != state["best_epoch"] or state["epoch"] != summary["best_epoch"]
            or record["selection"] != "validation_vs_train_gallery_ndcg@10_gain_S"
            or record["test_used_for_training_or_selection"] or summary["test_evaluated"]):
        raise ValueError("Expected the completed, chemical-validation-selected LoRA best.pt")
    if (not history or [r["epoch"] for r in history] != list(range(len(history)))
            or history[-1]["epoch"] != summary["completed_epochs"]
            or history[-1]["optimizer_step"] != summary["optimizer_steps"]):
        raise ValueError("Incomplete training history")
    best_epoch, score = 0, history[0]["validation"]["ndcg_at_k"]
    for row in history[1:]:
        selected = row["validation"]["ndcg_at_k"] > score + config["min_delta"]
        if row["selected"] != selected:
            raise ValueError("Checkpoint selection history disagrees with min_delta")
        if selected:
            best_epoch, score = row["epoch"], row["validation"]["ndcg_at_k"]
    if (best_epoch != state["epoch"] or score != state["best_score"]
            or history[best_epoch]["validation"] != summary["best_validation"]):
        raise ValueError("Saved best checkpoint is not the selected validation optimum")
    if config["max_tokens"] is not None or state["model"]["identity"]["embedding_dim"] != 256:
        raise ValueError("B/E/G/H protocol requires untruncated full DNA and 256-D projected output")
    return state, summary, record, hashes


def _checked_snapshot(state, cohort, run):
    from .runtime import _state_hash
    from .metrics import retrieval_metrics

    snapshot = state.get("best_validation")
    signature_hash = hashlib.sha256(_canonical(state["signature"]).encode()).hexdigest()
    if (not snapshot or snapshot.get("schema") != "dna_validation_snapshot_v1"
            or snapshot["epoch"] != state["epoch"]
            or snapshot["signature_sha256"] != signature_hash
            or snapshot["model_sha256"] != _state_hash(state["model"])
            or snapshot["query_ids"] != cohort.ids_by_split["validation"]
            or snapshot["gallery_ids"] != cohort.ids_by_split["train"]):
        raise ValueError("Best validation snapshot identity mismatch")
    width = state["model"]["identity"]["embedding_dim"]
    arrays = {}
    with np.load(run / "validation/embeddings.npz", allow_pickle=False) as exported:
        for kind in ("query", "gallery"):
            key = kind + "_embeddings"
            value = snapshot[key].detach().cpu().numpy()
            _unit_vectors(value, len(snapshot[kind + "_ids"]), width)
            if (hashlib.sha256(value.tobytes()).hexdigest() != snapshot["embeddings_sha256"][key]
                    or not np.array_equal(exported[key], value)
                    or exported[kind + "_ids"].tolist() != snapshot[kind + "_ids"]):
                raise ValueError("Best validation snapshot/export content mismatch")
            arrays[key] = value
    metrics = retrieval_metrics(snapshot["query_ids"], snapshot["gallery_ids"],
                                arrays["query_embeddings"], arrays["gallery_embeddings"],
                                cohort.scores(snapshot["query_ids"], snapshot["gallery_ids"]),
                                k=state["signature"]["settings"]["eval_k"])
    # Identical stored vectors can differ at roundoff scale across NumPy/BLAS
    # reductions. This score tolerance does not relax the forward preflight.
    if not np.isclose(metrics["aggregate"]["ndcg_at_k"], state["best_score"], rtol=0, atol=1e-12):
        raise ValueError("Best validation vectors do not reproduce the selected score")
    return dict(zip(snapshot["query_ids"], arrays["query_embeddings"]))


def _check_loaded_adapters(model, saved):
    from peft.tuners.lora.layer import LoraLayer
    from .runtime import _state_hash

    if _state_hash(model.trainable_state()) != _state_hash(saved):
        raise ValueError("Loaded adapter/head tensors differ from best.pt")
    layers = [(name, layer) for name, layer in model.backbone.named_modules()
              if isinstance(layer, LoraLayer)]
    targets = saved["identity"]["lora_target_modules"]
    if len(layers) != len(targets) or any(
        sum(name.endswith("." + target) or name == target for name, _ in layers) != 1
        for target in targets
    ):
        raise ValueError("Loaded LoRA target layers differ from the checkpoint")
    for name, layer in layers:
        if (layer.disable_adapters or layer.merged or list(layer.active_adapters) != ["default"]
                or "default" not in layer.lora_A or "default" not in layer.lora_B):
            raise ValueError(f"LoRA adapter is disabled, merged or not active: {name}")
    return len(layers)


def _preflight(model, cohort, run, reference, atol):
    import torch

    inventory = _rows(run / "token_lengths.tsv")
    if [r["bgc_id"] for r in inventory] != cohort.ids_by_split["train"] + cohort.ids_by_split["validation"]:
        raise ValueError("Training token inventory differs from the split")
    rows = sorted((r for r in inventory if r["split"] == "validation"),
                  key=lambda r: (int(r["total_input_tokens"]), r["bgc_id"]))
    if {r["bgc_id"] for r in rows} != set(reference):
        raise ValueError("Validation token inventory differs from the snapshot")
    chosen = {rows[i]["bgc_id"]: rows[i] for i in (0, len(rows) // 2, len(rows) - 1)}
    unknown = next((r for r in rows if int(r["unknown_token_count"]) > 0), None)
    if unknown is not None:
        chosen[unknown["bgc_id"]] = unknown
    results = []
    model.eval()
    with torch.no_grad():
        for key, row in chosen.items():
            tokens, metadata = model.tokenize(cohort.sequence(key))
            if any(str(value) != row[name] for name, value in metadata.items()):
                raise ValueError(f"Reloaded validation tokenization differs for {key}")
            actual = model.encode_tokens(tokens).detach().cpu().numpy()
            _unit_vectors(actual[None], 1, len(reference[key]))
            error = float(np.max(np.abs(actual - reference[key])))
            results.append({"bgc_id": key, **metadata, "max_abs_error": error})
            print(f"Validation reload check {key}: max_abs_error={error:.3g}", flush=True)
            if error > atol:
                raise ValueError(f"Validation-vector reproduction failed for {key}: {error} > {atol}; "
                                 "inspect model/environment identity before exporting B/E/G/H")
    return {"status": "passed", "selection": "validation shortest/median/longest plus first UNK if present",
            "atol": atol, "samples": results, "max_abs_error": max(r["max_abs_error"] for r in results)}


def export_lora(run_dir, inputs, output, *, project_root=None, checkpoint=None,
                tokenizer_path=None, config_path=None, device=None, preflight_atol=1e-4):
    """Export all final unit vectors using the chosen adapter and its own head."""
    from .data import load_cohort
    from .engine import seed_everything
    from .model import load_encoder
    from .runtime import _state_hash, encode_ids

    run, inputs, output = (Path(p).expanduser().resolve() for p in (run_dir, inputs, output))
    if output.exists():
        raise FileExistsError(f"Choose a new export directory: {output}")
    if output.is_relative_to(run) or output.is_relative_to(inputs):
        raise ValueError("Export must be outside the read-only training run and input bundle")
    if not np.isfinite(preflight_atol) or not 0 < preflight_atol < 1:
        raise ValueError("preflight_atol must be finite and between zero and one")
    rows, input_meta = load_inputs(inputs)
    input_metadata_hash = sha256(inputs / "metadata.json")
    state, summary, record, run_hashes = _selected_run(run)
    overrides = {"project_root": str(Path(project_root or Path(__file__).resolve().parents[1]).resolve()),
                 "device": device}
    for name, path in (("checkpoint", checkpoint), ("tokenizer_path", tokenizer_path), ("config_path", config_path)):
        if path is not None:
            overrides[name] = str(Path(path).expanduser().resolve())
    config = load_config(run / "config.json", overrides)
    cohort = load_cohort(config.project_root, config.path("split_dir"), config.path("matrix_path"))
    if not (cohort.fingerprint == state["signature"]["input"] == input_meta["training_cohort_fingerprint"]):
        raise ValueError("Input package, training run and local training split/matrix identity differ")
    reference = _checked_snapshot(state, cohort, run)
    seed_everything(config.seed)
    model = load_encoder(config.model_settings())
    model.load_trainable_state(state["model"])
    layer_count = _check_loaded_adapters(model, state["model"])
    model.eval()
    model.requires_grad_(False)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        preflight = _preflight(model, cohort, run, reference, preflight_atol)
        write_json(output / "preflight.json", preflight)
        shutil.copyfile(inputs / "manifest.tsv", output / "samples.tsv")
        shutil.copyfile(inputs / "metadata.json", output / "input_metadata.json")
        tokens, token_rows = {}, []
        for row in rows:
            key = row["sample_id"]
            ids, metadata = model.tokenize(read_sequence(inputs, row))
            tokens[key] = ids
            token_rows.append({"sample_id": key, "dataset": row["dataset"], **metadata})
        write_tsv(output / "token_lengths.tsv", token_rows)
        for dataset in DATASETS.values():
            ids = [row["sample_id"] for row in rows if row["dataset"] == dataset]
            vectors = encode_ids(model, tokens, ids)
            _unit_vectors(vectors, DATASET_COUNTS[dataset], 256)
            target = output / "projected" / dataset
            target.mkdir(parents=True)
            np.savez(target / "embeddings.npz", ids=np.asarray(ids), embeddings=vectors)
            print(f"Exported {dataset}: {len(ids)} x 256", flush=True)
        if _state_hash(model.trainable_state()) != _state_hash(state["model"]):
            raise ValueError("Trainable weights changed during inference")
        load_inputs(inputs)
        if sha256(inputs / "metadata.json") != input_metadata_hash or any(
            sha256(run / name) != checksum for name, checksum in run_hashes.items()
        ):
            raise ValueError("Training run or input bundle changed during export")
        code = source_hashes()
        entry = Path(__file__).resolve().parents[1] / "scripts/export_lora_begh.py"
        code["scripts/export_lora_begh.py"] = sha256(entry)
        write_json(output / "checkpoint.json", {
            "schema": "dna_lora_external_checkpoint_v1", "mode": "lora", "epoch": state["epoch"],
            "optimizer_step": state["optimizer_step"], "selection": record["selection"],
            "best_validation": summary["best_validation"], "model": model.metadata,
            "model_state_sha256": _state_hash(state["model"]), "loaded_lora_modules": layer_count,
            "checkpoint_sha256": run_hashes["best.pt"], "run_artifact_sha256": run_hashes,
            "training_signature": state["signature"], "inference_config": config.to_dict(),
            "code_sha256": code, "versions": package_versions(),
            "training_code_differences": [name for name, checksum in state["signature"]["code"].items()
                                          if code.get(name) != checksum],
        })
        metadata = {
            "schema": "dna_lora_begh_export_v1", "status": "complete", "mode": "lora",
            "datasets": DATASETS, "dataset_counts": DATASET_COUNTS,
            "sample_count": len(rows), "embedding_dim": 256, "dtype": "float32",
            "representation": "LoRA backbone content mean / L2 / selected head / L2",
            "sequence_policy": "full original DNA orientation; UNK retained; no truncation or filtering",
            "input_metadata_sha256": input_metadata_hash,
            "sample_sequence_paths": "relative to the prepared input bundle, not this output directory",
            "checkpoint_sha256": run_hashes["best.pt"], "checkpoint_epoch": state["epoch"],
            "centering_applied": False, "clustering_performed": False,
            "inference_seconds_including_preflight": time.monotonic() - started,
            "artifact_sha256": {p.relative_to(output).as_posix(): sha256(p)
                                for p in sorted(output.rglob("*")) if p.is_file()},
        }
        write_json(output / "metadata.json", metadata)
        return verify_export(output, inputs=inputs)
    except Exception as error:
        # A partial directory is retained for diagnosis and never accepted by verify.
        if (output / "metadata.json").exists():
            failed = _json(output / "metadata.json")
            failed["status"] = "failed"
            write_json(output / "metadata.json", failed)
        write_json(output / "failure.json", {"status": "failed", "error": str(error),
                                            "type": type(error).__name__})
        raise


def verify_export(output, *, inputs=None, head_reference=None):
    """Check a relocated export without Torch, backbone weights or server files."""
    root = Path(output).expanduser().resolve()
    meta = _json(root / "metadata.json")
    if (meta.get("schema") != "dna_lora_begh_export_v1" or meta.get("status") != "complete"
            or meta.get("mode") != "lora" or meta.get("dataset_counts") != DATASET_COUNTS
            or meta.get("embedding_dim") != 256 or meta.get("sample_count") != sum(DATASET_COUNTS.values())
            or meta.get("centering_applied") is not False or meta.get("clustering_performed") is not False
            or (root / "failure.json").exists()):
        raise ValueError("Not a complete fixed-cohort LoRA export")
    expected_files = {"samples.tsv", "token_lengths.tsv", "checkpoint.json", "preflight.json", "input_metadata.json"}
    expected_files.update(f"projected/{dataset}/embeddings.npz" for dataset in DATASETS.values())
    if set(meta["artifact_sha256"]) != expected_files:
        raise ValueError("Export artifact inventory is incomplete or unexpected")
    for name, checksum in meta["artifact_sha256"].items():
        if sha256(_relative_file(root, name)) != checksum:
            raise ValueError(f"Export artifact changed: {name}")
    rows, token_rows = _rows(root / "samples.tsv"), _rows(root / "token_lengths.tsv")
    if (len(rows) != len({r["sample_id"] for r in rows}) or Counter(r["dataset"] for r in rows) != DATASET_COUNTS
            or [r["sample_id"] for r in rows] != [r["sample_id"] for r in token_rows]):
        raise ValueError("Export sample/token inventory mismatch")
    for row, token in zip(rows, token_rows):
        if (row["dataset"] != token["dataset"] or row["dna_sha256"] != token["sequence_sha256"]
                or int(row["dna_length_bp"]) != int(token["sequence_length"])
                or token["sequence_mode"] != "full" or token["window_count"] != "1"
                or int(token["content_token_count"]) <= 0
                or int(token["content_token_count"]) != int(token["token_count"])
                or int(token["total_input_tokens"]) != int(token["content_token_count"]) + 2):
            raise ValueError("Export DNA/token semantics mismatch")
    if sha256(root / "input_metadata.json") != meta["input_metadata_sha256"]:
        raise ValueError("Input metadata provenance mismatch")
    input_meta = _json(root / "input_metadata.json")
    if (input_meta.get("schema") != "dna_lora_external_inputs_v1"
            or input_meta.get("status") != "complete"
            or input_meta.get("dataset_counts") != DATASET_COUNTS
            or input_meta.get("sample_count") != len(rows)
            or sha256(root / "samples.tsv") != input_meta["artifact_sha256"]["manifest.tsv"]):
        raise ValueError("Export sample manifest differs from its verified input provenance")
    checkpoint = _json(root / "checkpoint.json")
    preflight = _json(root / "preflight.json")
    if (checkpoint["mode"] != "lora" or checkpoint["checkpoint_sha256"] != meta["checkpoint_sha256"]
            or checkpoint["epoch"] != meta["checkpoint_epoch"] or preflight["status"] != "passed"
            or checkpoint["training_signature"]["input"] != input_meta["training_cohort_fingerprint"]
            or not preflight["samples"] or not 0 < preflight["atol"] < 1
            or not np.isfinite(preflight["max_abs_error"])
            or preflight["max_abs_error"] > preflight["atol"]):
        raise ValueError("Checkpoint or validation reload provenance mismatch")
    if inputs is not None:
        original, _ = load_inputs(inputs)
        if original != rows or sha256(Path(inputs) / "metadata.json") != meta["input_metadata_sha256"]:
            raise ValueError("Export differs from the supplied input package")
    head_root, head_meta = None, None
    if head_reference is not None:
        head_root = Path(head_reference).expanduser().resolve()
        head_meta = _json(head_root / "metadata.json")
        if head_meta.get("schema") != "head_begh_clustering_v1" or head_meta.get("status") != "complete":
            raise ValueError("Expected a completed historical frozen/head comparison")
    norm_error = 0.0
    for dataset in DATASETS.values():
        selected = [r for r in rows if r["dataset"] == dataset]
        ids = [r["sample_id"] for r in selected]
        if ids != sorted(ids):
            raise ValueError("Sample IDs must be sorted within each dataset")
        with np.load(root / "projected" / dataset / "embeddings.npz", allow_pickle=False) as data:
            if set(data.files) != {"ids", "embeddings"} or data["ids"].tolist() != ids:
                raise ValueError("Export vectors and sample IDs differ")
            norm_error = max(norm_error, _unit_vectors(data["embeddings"], len(ids), 256))
        if head_reference is not None:
            previous = head_root / dataset / "head" / "raw" / "samples.tsv"
            projected = head_root / "projected" / dataset / "embeddings.npz"
            for path in (previous, projected):
                if sha256(path) != head_meta["artifact_sha256"].get(path.relative_to(head_root).as_posix()):
                    raise ValueError(f"Historical head reference artifact changed: {path.name}")
            saved = _rows(previous)
            if [(r["sample_id"], r["gcf_raw"], r["gbk_sha256"]) for r in selected] != [
                (r["sample_id"], r["gcf_raw"], r["source_sha256"]) for r in saved
            ]:
                raise ValueError(f"LoRA/head sample IDs, GCF labels or source DNA files differ: {dataset}")
            with np.load(projected, allow_pickle=False) as old:
                if old["ids"].tolist() != ids:
                    raise ValueError(f"LoRA/head projected ID order differs: {dataset}")
    return {"status": "passed", "sample_count": len(rows), "dataset_counts": DATASET_COUNTS,
            "checkpoint_epoch": meta["checkpoint_epoch"], "embedding_dim": 256,
            "max_unit_norm_error": norm_error, "input_package_checked": inputs is not None,
            "head_ids_and_labels_checked": head_reference is not None,
            "clustering_performed": False}

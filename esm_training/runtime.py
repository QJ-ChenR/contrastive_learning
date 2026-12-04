"""Train projections from verified frozen vectors; never load a backbone."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from dna_training.common import package_versions, sha256, write_json, write_tsv
from dna_training.data import TripletSampler, load_cohort
from dna_training.metrics import retrieval_metrics
from .config import load_config
from .features import load_features


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    names = [f"esm_training/{name}.py" for name in ("config", "model", "runtime", "features", "inputs")]
    names += [f"dna_training/{name}.py" for name in ("common", "data", "engine", "metrics")]
    names += ["scripts/manifest_matrix.py"]
    return {name: sha256(root / name) for name in names}


def _cohort(config):
    return load_cohort(config.project_root, config.path("split_dir"), config.path("matrix_path"))


def _inputs(config):
    config.validate()
    cohort = _cohort(config)
    features = load_features(config.path("feature_dir"), config.pooling, cohort)
    if config.mode == "head" and features.metadata["training_ready"] is not True:
        raise ValueError("ESM input overlap audit is not training_ready; inspect exact-input conflicts")
    return cohort, features


def _sampler(cohort, seed):
    ids = cohort.ids_by_split["train"]
    return TripletSampler(ids, cohort.scores(ids, ids), seed)


def audit(config):
    cohort, features = _inputs(config)
    sampler = _sampler(cohort, config.seed)
    return {
        "status": "passed", "schema": "esm_head_audit_v1", "mode": config.mode,
        "pooling": config.pooling, "input_dim": features.vectors.shape[1],
        "split_counts": {key: len(ids) for key, ids in cohort.ids_by_split.items()},
        "training_ready": features.metadata["training_ready"], "sampler": sampler.metadata,
        "epoch_0_triplets": len(sampler.epoch(0)), "input_fingerprint": cohort.fingerprint,
        "feature_fingerprint": features.fingerprint, "loss": "margin_mse",
        "target_gap_scale": 1.0, "test_used_for_training_or_selection": False,
    }


def _representation(features):
    return {key: features.metadata[key] for key in ("model", "policy", "encoder_source_sha256")}


def _signature(config, cohort, features, model):
    settings = config.to_dict()
    for key in ("project_root", "split_dir", "matrix_path", "feature_dir", "output_dir"):
        settings.pop(key)
    versions = package_versions()
    return {
        "schema": "esm_head_signature_v1", "settings": settings,
        "cohort": cohort.fingerprint, "features": features.fingerprint,
        "representation": _representation(features), "model": model.metadata,
        "code": source_hashes(), "versions": {key: versions[key] for key in ("python", "numpy", "torch")},
    }


@contextmanager
def _run_lock(directory):
    import fcntl
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is using {directory}") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _save_state(path, state):
    import torch
    path = Path(path)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_state(path):
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("schema") != "esm_head_checkpoint_v1":
        raise ValueError("Expected an ESM head checkpoint")
    return state


def _encode(model, features, ids):
    import torch
    model.eval()
    with torch.no_grad():
        return model.project(torch.from_numpy(features.for_ids(ids))).cpu().numpy().copy()


def _evaluate(model, cohort, features, split):
    query_ids, gallery_ids = cohort.ids_by_split[split], cohort.ids_by_split["train"]
    query = _encode(model, features, query_ids)
    gallery = _encode(model, features, gallery_ids)
    return query_ids, gallery_ids, query, gallery, cohort.scores(query_ids, gallery_ids)


def _evaluation(model, cohort, features, split, k):
    query_ids, gallery_ids, query, gallery, relevance = _evaluate(model, cohort, features, split)
    metrics = retrieval_metrics(query_ids, gallery_ids, query, gallery, relevance, k=k)
    arrays = {"query_ids": np.asarray(query_ids), "gallery_ids": np.asarray(gallery_ids),
              "query_embeddings": query, "gallery_embeddings": gallery}
    return metrics, arrays


def _export_evaluation(destination, metrics, arrays):
    destination.mkdir(parents=True, exist_ok=True)
    np.savez(destination / "embeddings.npz", **arrays)
    write_json(destination / "metrics.json", metrics)
    write_tsv(destination / "per_query.tsv", metrics["per_query"])


def _snapshot(metrics, arrays):
    import torch
    return {"metrics": metrics, "query_ids": arrays["query_ids"].tolist(),
            "gallery_ids": arrays["gallery_ids"].tolist(),
            "query_embeddings": torch.from_numpy(arrays["query_embeddings"].copy()),
            "gallery_embeddings": torch.from_numpy(arrays["gallery_embeddings"].copy())}


def _write_best(output, state):
    selected = {"schema": "esm_head_checkpoint_v1", "signature": state["signature"],
                "epoch": state["best_epoch"], "model": state["best_model"],
                "validation": state["best_validation"]}
    _save_state(output / "best.pt", selected)


def train(config, resume=False, stop_after_epochs=None):
    import torch
    from dna_training.engine import (backward_triplet, capture_rng, finish_step, make_optimizer,
                                     restore_rng, seed_everything, set_learning_rate)
    from .model import FrozenFeatureHead

    if stop_after_epochs is not None and (isinstance(stop_after_epochs, bool)
            or not isinstance(stop_after_epochs, int) or stop_after_epochs <= 0):
        raise ValueError("stop_after_epochs must be a positive integer")
    cohort, features = _inputs(config)
    output = config.path("output_dir")
    if output == features.root or output.is_relative_to(features.root) or features.root.is_relative_to(output):
        raise ValueError("Training output must not overlap the frozen feature cache")
    with _run_lock(output):
        if not resume and any(path.name != ".lock" for path in output.iterdir()):
            raise FileExistsError(f"Choose a new run directory or --resume: {output}")
        seed_everything(config.seed)
        model = FrozenFeatureHead(features.vectors.shape[1], config)
        signature = _signature(config, cohort, features, model)
        sampler = _sampler(cohort, config.seed)
        optimizer = make_optimizer(model, config) if config.mode == "head" else None
        train_ids = cohort.ids_by_split["train"]
        base_features = {key: torch.from_numpy(value.copy())
                         for key, value in zip(train_ids, features.for_ids(train_ids))}
        if resume:
            state = load_state(output / "last.pt")
            if state["signature"] != signature:
                raise ValueError("Resume identity differs: configuration, cohort, cache, model, code or dependencies")
            model.load_trainable_state(state["model"])
            if optimizer is not None:
                optimizer.load_state_dict(state["optimizer"])
            restore_rng(state["rng"])
            _write_best(output, state)
        else:
            write_json(output / "config.json", config.to_dict())
            write_json(output / "run.json", {
                "schema": "esm_head_run_v1", "signature": signature,
                "loss": "margin_mse", "target_gap_scale": 1.0, "sampler": sampler.metadata,
                "selection": f"validation_vs_train_gallery_ndcg@{config.eval_k}_gain_S",
                "test_used_for_training_or_selection": False,
                "feature_cache": str(features.root), "training_ready": features.metadata["training_ready"],
                "epoch_zero_role": "random_projection_control" if config.mode == "head" else "frozen_baseline",
            })
            metrics, arrays = _evaluation(model, cohort, features, "validation", config.eval_k)
            score = metrics["aggregate"]["ndcg_at_k"]
            if score is None or not math.isfinite(score):
                raise ValueError("Undefined validation model-selection score")
            state = {
                "schema": "esm_head_checkpoint_v1", "signature": signature, "epoch": 0,
                "optimizer_step": 0, "model": model.trainable_state(),
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
                "rng": capture_rng(), "best_score": score, "best_epoch": 0, "stale_epochs": 0,
                "best_model": model.trainable_state(), "best_validation": _snapshot(metrics, arrays),
                "history": [{"epoch": 0, "train_loss": None, "optimizer_step": 0,
                             "validation": metrics["aggregate"]}],
            }
            _export_evaluation(output / "initial_validation", metrics, arrays)
            _save_state(output / "initial.pt", {"schema": "esm_head_checkpoint_v1", "signature": signature,
                        "epoch": 0, "model": state["model"], "validation": state["best_validation"]})
            _save_state(output / "last.pt", state)
            _write_best(output, state)
        completed_this_call = 0
        interrupted = False
        total_steps = math.ceil(len(train_ids) / config.triplets_per_update) * config.max_epochs
        if optimizer is not None and state["stale_epochs"] < config.patience:
            for epoch in range(state["epoch"] + 1, config.max_epochs + 1):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                triplets = sampler.epoch(epoch - 1)
                losses = []
                step = state["optimizer_step"]
                for offset in range(0, len(triplets), config.triplets_per_update):
                    batch = triplets[offset:offset + config.triplets_per_update]
                    set_learning_rate(optimizer, step, total_steps, config.warmup_ratio)
                    for triplet in batch:
                        losses.append(backward_triplet(model, {}, triplet, divisor=len(batch),
                                                       replay=False, base_features=base_features))
                    finish_step(model, optimizer, config.max_grad_norm)
                    step += 1
                metrics, arrays = _evaluation(model, cohort, features, "validation", config.eval_k)
                score = metrics["aggregate"]["ndcg_at_k"]
                if score is None or not math.isfinite(score):
                    raise ValueError("Undefined validation model-selection score")
                improved = score > state["best_score"] + config.min_delta
                if improved:
                    state.update(best_score=score, best_epoch=epoch, stale_epochs=0,
                                 best_model=model.trainable_state(), best_validation=_snapshot(metrics, arrays))
                else:
                    state["stale_epochs"] += 1
                state.update(epoch=epoch, optimizer_step=step, model=model.trainable_state(),
                             optimizer=optimizer.state_dict(), rng=capture_rng())
                state["history"].append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                                         "optimizer_step": step, "triplets": len(triplets),
                                         "validation": metrics["aggregate"]})
                # last.pt is the recovery authority and contains the selected model.
                _save_state(output / "last.pt", state)
                _write_best(output, state)
                write_json(output / "history.json", state["history"])
                print(f"Epoch {epoch}: loss={np.mean(losses):.6f}, validation nDCG@{config.eval_k}={score:.6f}", flush=True)
                completed_this_call += 1
                if state["stale_epochs"] >= config.patience:
                    break
                if stop_after_epochs is not None and completed_this_call >= stop_after_epochs and epoch < config.max_epochs:
                    interrupted = True
                    break
        model.load_trainable_state(state["best_model"])
        metrics, arrays = _evaluation(model, cohort, features, "validation", config.eval_k)
        _export_evaluation(output / "validation", metrics, arrays)
        write_json(output / "history.json", state["history"])
        summary = {
            "schema": "esm_head_summary_v1", "status": "interrupted_at_epoch_boundary" if interrupted else "completed",
            "mode": config.mode, "pooling": config.pooling, "seed": config.seed,
            "completed_epochs": state["epoch"], "optimizer_steps": state["optimizer_step"],
            "best_epoch": state["best_epoch"], "best_validation": metrics["aggregate"],
            "best_checkpoint": "best.pt", "best_checkpoint_sha256": sha256(output / "best.pt"),
            "resume_checkpoint": "last.pt", "test_evaluated": False,
        }
        write_json(output / "summary.json", summary)
        return summary


def _selected(run_dir, overrides=None):
    from .model import FrozenFeatureHead
    run_dir = Path(run_dir).expanduser().resolve()
    overrides = dict(overrides or {})
    if set(overrides) - {"project_root", "feature_dir", "device"}:
        raise ValueError("Evaluation overrides are limited to project_root, feature_dir and device")
    config = load_config(run_dir / "config.json", overrides)
    state = load_state(run_dir / "best.pt")
    run = json.loads((run_dir / "run.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    if (run.get("schema") != "esm_head_run_v1" or run["signature"] != state["signature"]
            or sha256(run_dir / "best.pt") != summary.get("best_checkpoint_sha256")
            or state["epoch"] != summary.get("best_epoch")):
        raise ValueError("Selected checkpoint/run/summary identity differs")
    cohort, features = _inputs(config)
    model = FrozenFeatureHead(features.vectors.shape[1], config)
    actual = _signature(config, cohort, features, model)
    # Evaluation may move the head to CPU; training/resume retain device identity.
    actual["settings"]["device"] = state["signature"]["settings"]["device"]
    if actual != state["signature"]:
        raise ValueError("Evaluation identity differs: configuration, cohort, cache, model, code or dependencies")
    model.load_trainable_state(state["model"])
    return run_dir, config, cohort, features, model, state


def evaluate_run(run_dir, split="validation", overrides=None):
    run_dir = Path(run_dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Training run does not exist: {run_dir}")
    with _run_lock(run_dir):
        return _evaluate_run_locked(run_dir, split, overrides)


def _evaluate_run_locked(run_dir, split, overrides):
    if split not in {"validation", "test"}:
        raise ValueError("Evaluation split must be validation or test")
    run_dir, config, cohort, features, model, state = _selected(run_dir, overrides)
    destination = run_dir / f"evaluation_{split}"
    if destination.exists():
        raise FileExistsError(f"Evaluation output already exists: {destination}")
    metrics, arrays = _evaluation(model, cohort, features, split, config.eval_k)
    _export_evaluation(destination, metrics, arrays)
    write_json(destination / "metadata.json", {
        "schema": "esm_head_evaluation_v1", "split": split, "best_epoch": state["epoch"],
        "checkpoint_sha256": sha256(run_dir / "best.pt"), "feature_fingerprint": features.fingerprint,
        "cohort_fingerprint": cohort.fingerprint,
        "artifacts_sha256": {name: sha256(destination / name) for name in ("embeddings.npz", "metrics.json", "per_query.tsv")},
    })
    return metrics["aggregate"]


def export_head(run_dir, feature_dir, output, overrides=None):
    run_dir = Path(run_dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Training run does not exist: {run_dir}")
    with _run_lock(run_dir):
        return _export_head_locked(run_dir, feature_dir, output, overrides)


def _export_head_locked(run_dir, feature_dir, output, overrides):
    run_dir, config, cohort, original, model, state = _selected(run_dir, overrides)
    features = load_features(feature_dir, config.pooling, cohort)
    if config.mode == "head" and features.metadata["training_ready"] is not True:
        raise ValueError("External cache input overlap audit is not training_ready")
    if _representation(features) != state["signature"]["representation"]:
        raise ValueError("External cache model, pooling or encoder-source identity differs")
    # A new extraction may add external samples, but cannot replace old internal inputs.
    by_id = {row["sample_id"]: row for row in features.rows}
    old_rows = {row["sample_id"]: row for row in original.rows}
    shared = [key for key in original.ids if key in by_id]
    for key in shared:
        fields = (old_rows[key].keys() | by_id[key].keys()) - {"row", "gbk_path"}
        if any(old_rows[key].get(name, "") != by_id[key].get(name, "") for name in fields):
            raise ValueError(f"External cache reuses an existing ID with different input: {key}")
    if shared and not np.array_equal(original.for_ids(shared), features.for_ids(shared)):
        raise ValueError("External cache changed existing frozen vectors")
    destination = Path(output).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new head-export directory: {destination}")
    arrays = _encode(model, features, features.ids)
    destination.mkdir(parents=True, exist_ok=False)
    np.savez(destination / "embeddings.npz", ids=np.asarray(features.ids), embeddings=arrays)
    shutil.copyfile(features.root / "manifest.tsv", destination / "manifest.tsv")
    metadata = {
        "schema": "esm_head_export_v1", "status": "complete", "mode": config.mode,
        "pooling": config.pooling, "dimension": arrays.shape[1], "sample_count": len(features.ids),
        "feature_fingerprint": features.fingerprint, "feature_dir": str(features.root),
        "cohort_fingerprint": cohort.fingerprint,
        "training_ready": features.metadata["training_ready"],
        "exact_input_overlap": features.metadata["exact_input_overlap"],
        "feature_model": features.metadata["model"], "feature_policy": features.metadata["policy"],
        "encoder_source_sha256": features.metadata["encoder_source_sha256"],
        "checkpoint_sha256": sha256(run_dir / "best.pt"), "best_epoch": state["epoch"], "run_dir": str(run_dir),
        "artifacts_sha256": {name: sha256(destination / name) for name in ("embeddings.npz", "manifest.tsv")},
    }
    write_json(destination / "metadata.json", metadata)
    return metadata

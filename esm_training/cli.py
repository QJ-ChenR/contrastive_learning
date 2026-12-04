"""Separate entry points for preparation, frozen extraction and head learning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _training_arguments(parser):
    parser.add_argument("--config", help="JSON config; relative paths resolve from project-root")
    parser.add_argument("--project-root")
    parser.add_argument("--feature-dir", help="Verified dual-pooling frozen cache")
    parser.add_argument("--pooling", choices=("mean", "bos"))
    parser.add_argument("--mode", choices=("frozen", "head"))
    parser.add_argument("--seed", type=int, help="Training seed; does not change the BGC split")
    parser.add_argument("--device", help="cpu or cuda:N; head training uses FP32")
    parser.add_argument("--output-dir")


def build_parser():
    parser = argparse.ArgumentParser(description="Frozen ESM2 BGC features and continuous product-supervised heads")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Package protein inputs and audit exact cross-split input duplicates")
    prepare.add_argument("--project-root", default=str(ROOT))
    prepare.add_argument("--encoder-project", required=True, help="Existing BGC_annotation checkout")
    prepare.add_argument("--benchmark-root", help="BGC_retrieve checkout; include all 421 B/E/G/H inputs")
    prepare.add_argument("--split-dir", default="data/processed/dna_homology_split_v1")
    prepare.add_argument("--matrix-path", default="data/raw/BGC-clustering-benchmark/tanimoto_results/NPAtlas_bm_v1.tsv")
    prepare.add_argument("--output", required=True)
    check_inputs = commands.add_parser("check-inputs", help="Verify a portable input package without ESM2")
    check_inputs.add_argument("--inputs", required=True)
    for name in ("export-features", "probe"):
        export = commands.add_parser(name, help=("Encode both pooling routes in shared frozen forwards" if name == "export-features"
                                                else "Check representative real ESM2 forwards against the existing extractor"))
        export.add_argument("--inputs", required=True)
        export.add_argument("--encoder-project", required=True)
        export.add_argument("--checkpoint", required=True, help="Local esm2_t33_650M_UR50D.pt")
        export.add_argument("--output", required=True)
        export.add_argument("--device", default="cuda")
        export.add_argument("--batch-size", type=int, default=8, help="ESM2 window batch size")
        export.add_argument("--trusted-input", action="store_true", help="Allow loading the verified original ESM checkpoint")
    check_features = commands.add_parser("check-features", help="Verify IDs, hashes and both frozen vector arrays")
    check_features.add_argument("--features", required=True)
    check_features.add_argument("--pooling", choices=("mean", "bos"), default="mean")
    for name in ("audit", "train"):
        command = commands.add_parser(name, help="Validate frozen cache and training cohort" if name == "audit"
                                      else "Run frozen baseline or train a head; validation selects the checkpoint")
        _training_arguments(command)
        if name == "train":
            command.add_argument("--resume", action="store_true")
            command.add_argument("--stop-after-epochs", type=int)
    evaluate = commands.add_parser("evaluate", help="Explicit best-checkpoint validation or test evaluation")
    evaluate.add_argument("--run-dir", required=True)
    evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluate.add_argument("--project-root")
    evaluate.add_argument("--feature-dir")
    evaluate.add_argument("--device")
    project = commands.add_parser("export-head", help="Apply a selected checkpoint to a compatible frozen cache")
    project.add_argument("--run-dir", required=True)
    project.add_argument("--features", required=True)
    project.add_argument("--output", required=True)
    project.add_argument("--project-root")
    project.add_argument("--feature-dir", help="Relocated original training cache; --features is the target cache")
    project.add_argument("--device")
    cluster = commands.add_parser("cluster-begh", help="Compare matched frozen/head B/E/G/H clustering conditions")
    cluster.add_argument("--features", required=True)
    cluster.add_argument("--head-export", required=True)
    cluster.add_argument("--benchmark-root", required=True)
    cluster.add_argument("--output", required=True)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "prepare":
        from .inputs import prepare_inputs
        result = prepare_inputs(args.project_root, args.encoder_project, args.output,
                                benchmark_root=args.benchmark_root, split_dir=args.split_dir,
                                matrix_path=args.matrix_path)
        if hasattr(result, "metadata"):
            result = result.metadata
        result = {key: result[key] for key in ("schema", "status", "sample_count", "training_ready", "exact_input_overlap")}
        result["output"] = str(Path(args.output).resolve())
    elif args.command == "check-inputs":
        from .inputs import load_inputs
        package = load_inputs(args.inputs)
        result = {"status": "verified", "sample_count": len(package.rows),
                  "training_ready": package.metadata["training_ready"],
                  "metadata_sha256": _digest(package.root / "metadata.json")}
    elif args.command in ("export-features", "probe"):
        from .export import export_features, probe_features
        function = export_features if args.command == "export-features" else probe_features
        result = function(args.inputs, args.encoder_project, args.checkpoint, args.output,
                          device=args.device, batch_size=args.batch_size, trusted=args.trusted_input)
        if hasattr(result, "metadata"):
            result = result.metadata
        if args.command == "export-features":
            result = {key: result[key] for key in ("schema", "status", "sample_count", "dimension", "training_ready")}
            result["output"] = str(Path(args.output).resolve())
    elif args.command == "check-features":
        from .features import load_features
        features = load_features(args.features, args.pooling)
        result = {"status": "verified", "sample_count": len(features.ids), "pooling": args.pooling,
                  "dimension": features.vectors.shape[1], "training_ready": features.metadata["training_ready"],
                  "fingerprint": features.fingerprint}
    elif args.command in ("train", "audit"):
        from .config import TrainingConfig, load_config
        from .runtime import audit, train
        overrides = {key: getattr(args, key) for key in (
            "project_root", "feature_dir", "pooling", "mode", "seed", "device", "output_dir"
        ) if getattr(args, key) is not None}
        config_path = args.config
        if args.command == "train" and args.resume and config_path is None:
            config_path = TrainingConfig(**overrides).path("output_dir") / "config.json"
        config = load_config(config_path, overrides)
        result = audit(config) if args.command == "audit" else train(config, args.resume, args.stop_after_epochs)
    elif args.command == "evaluate":
        from .runtime import evaluate_run
        overrides = {key: getattr(args, key) for key in ("project_root", "feature_dir", "device")
                     if getattr(args, key) is not None}
        result = evaluate_run(args.run_dir, args.split, overrides)
    elif args.command == "export-head":
        from .runtime import export_head
        overrides = {key: getattr(args, key) for key in ("project_root", "feature_dir", "device")
                     if getattr(args, key) is not None}
        result = export_head(args.run_dir, args.features, args.output, overrides)
    else:
        from .clustering import compare_begh
        result = compare_begh(args.features, args.head_export, args.benchmark_root, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
    return 0


def _digest(path):
    from dna_training.common import sha256
    return sha256(path)

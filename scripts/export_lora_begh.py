#!/usr/bin/env python3
"""Prepare portable B/E/G/H DNA, export LoRA vectors on the server, or verify them."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prepare = stages.add_parser("prepare-inputs", help="Package all 421 verified DNAs; no model required")
    prepare.add_argument("--project-root", type=Path, default=ROOT)
    prepare.add_argument("--benchmark-root", type=Path, default=ROOT.parent / "BGC_retrieve")
    prepare.add_argument("--output", type=Path, required=True)
    export = stages.add_parser("export", help="Load the selected LoRA + head and re-encode every DNA")
    export.add_argument("--run-dir", type=Path, required=True)
    export.add_argument("--inputs", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--project-root", type=Path, default=ROOT)
    export.add_argument("--checkpoint", type=Path, help="Original full ModernBERT backbone directory")
    export.add_argument("--tokenizer-path", type=Path)
    export.add_argument("--config-path", type=Path)
    export.add_argument("--device", help="Defaults to the saved run's device")
    export.add_argument("--preflight-atol", type=float, default=1e-4,
                        help="Maximum absolute validation-vector error; default 1e-4")
    verify = stages.add_parser("verify", help="Verify a returned export without Torch or server paths")
    verify.add_argument("--output", type=Path, required=True)
    verify.add_argument("--inputs", type=Path)
    verify.add_argument("--head-reference", type=Path)
    args = parser.parse_args(argv)
    if args.stage == "prepare-inputs":
        from dna_training.external_inputs import prepare_inputs
        metadata = prepare_inputs(args.project_root, args.benchmark_root, args.output)
        result = {key: metadata[key] for key in ("status", "sample_count", "dataset_counts")}
        result["output"] = str(args.output.resolve())
    elif args.stage == "export":
        from dna_training.external_export import export_lora
        result = export_lora(args.run_dir, args.inputs, args.output,
                             project_root=args.project_root, checkpoint=args.checkpoint,
                             tokenizer_path=args.tokenizer_path, config_path=args.config_path,
                             device=args.device, preflight_atol=args.preflight_atol)
    else:
        from dna_training.external_export import verify_export
        result = verify_export(args.output, inputs=args.inputs, head_reference=args.head_reference)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

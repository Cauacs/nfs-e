#!/usr/bin/env python3
"""Merge a trained LoRA adapter, export grammar files, and optionally quantize to GGUF.

Example:
  python scripts/merge_and_export.py \
    --model-path resources/functiongemma-270m-it \
    --adapter-path runs/nfse-functiongemma-lora-v2 \
    --merged-dir runs/nfse-functiongemma-merged \
    --verify \
    --gguf-dir runs/nfse-functiongemma-gguf \
    --quantizations f16 q8_0 q6_k q5_k_m q4_k_m
"""

import argparse
import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
for root in (SCRIPT_DIR, SCRIPT_DIR.parent):
    if (root / "src/nfse/__init__.py").is_file():
        sys.path.insert(0, str(root / "src"))
        break
    if (root / "nfse-code.zip").is_file():
        sys.path.insert(0, f"{root / 'nfse-code.zip'}/src")
        break

from nfse.constrained import write_grammar_artifacts
from nfse.export import DEFAULT_GGUF_QUANTIZATIONS, export_to_gguf, merge_lora_adapter
from nfse.resources import load_data, resolve_paths
from nfse.tools import LookupTools


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--csv-path", type=Path, default=None)
    parser.add_argument("--adapter-path", type=Path, default=None,
                        help="LoRA adapter directory to merge into --model-path.")
    parser.add_argument("--merged-dir", required=True, type=Path,
                        help="Destination for merged HF checkpoint (or existing full-SFT checkpoint).")
    parser.add_argument("--merge-dtype", choices=("fp32", "bf16", "fp16"), default="fp32")
    parser.add_argument("--verify", action="store_true",
                        help="Verify greedy generation parity between unmerged LoRA and merged checkpoint.")
    parser.add_argument("--gguf-dir", type=Path, default=None,
                        help="If set, convert --merged-dir to GGUF and quantize via llama.cpp.")
    parser.add_argument("--base-outtype", default="f16",
                        help="Base GGUF output type before quantization (e.g. f16, bf16, f32).")
    parser.add_argument("--quantizations", nargs="+", default=list(DEFAULT_GGUF_QUANTIZATIONS),
                        help="GGUF quantization types to produce.")
    parser.add_argument("--llama-cpp-dir", type=Path, default=None,
                        help="Path to llama.cpp checkout containing convert_hf_to_gguf.py and llama-quantize.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Write GGUF export manifest and commands without invoking llama.cpp.")
    parser.add_argument("--grammar-dir", type=Path, default=None,
                        help="Optional directory to write EBNF (XGrammar/vLLM/SGLang) and GBNF (llama.cpp) files.")
    args = parser.parse_args()

    default_csv, default_model = resolve_paths()
    csv_path = args.csv_path or default_csv
    model_path = args.model_path or default_model

    if args.adapter_path is not None:
        lookup = LookupTools(load_data(csv_path)) if args.verify else None
        merge_manifest = merge_lora_adapter(
            model_path,
            args.adapter_path,
            args.merged_dir,
            dtype=args.merge_dtype,
            verify=args.verify,
            lookup=lookup,
        )
        print("Merge manifest:", json.dumps(merge_manifest, indent=2, ensure_ascii=False), flush=True)
        if args.verify and merge_manifest["mismatches"]:
            raise RuntimeError(
                f"Merged checkpoint parity check had {len(merge_manifest['mismatches'])} mismatch(es)."
            )

    grammar_dir = args.grammar_dir or (args.gguf_dir / "grammars" if args.gguf_dir else args.merged_dir / "grammars")
    grammars = write_grammar_artifacts(grammar_dir)
    print(f"Wrote grammar artifacts to {grammar_dir}: {sorted(grammars)}", flush=True)

    if args.gguf_dir is not None:
        export_manifest = export_to_gguf(
            args.merged_dir,
            args.gguf_dir,
            quantizations=args.quantizations,
            base_outtype=args.base_outtype,
            llama_cpp_dir=args.llama_cpp_dir,
            dry_run=args.dry_run,
        )
        print("GGUF export manifest:", json.dumps(export_manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

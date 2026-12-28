#!/usr/bin/env python3
"""Compare mitigation levers: Base vs LoRA vs Full SFT, unconstrained vs constrained decoding.

Evaluates each configured variant on:
  - ``v1_challenge``: exact 186-example original challenge suite (normalized to v2 schema)
  - ``v2_challenge``: 514-example 8-tool + hard-negative challenge suite
  - ``baseline_test``: 1,380-example v2 held-out test split

Separates syntax/schema errors (addressed by constrained decoding) from semantic
routing, argument extraction, and refusal errors (addressed by fine-tuning).
"""

import argparse
import gc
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

from nfse.benchmark import collect_system_metadata, format_mitigation_report
from nfse.constrained import build_logits_processor, is_xgrammar_available, write_grammar_artifacts
from nfse.datasets import (
    build_challenge_examples,
    build_examples,
    build_v1_challenge_examples,
    normalize_v1_challenge_rows,
    write_jsonl,
)
from nfse.evaluation import decompose_errors, evaluate_batched, summarize
from nfse.inference import PT_BR_PROMPT, FunctionGemma
from nfse.resources import load_data, resolve_paths
from nfse.tools import LookupTools


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _stratified_cap(rows: list[dict], max_examples: int | None) -> list[dict]:
    """Deterministically cap dataset size while keeping every task represented."""
    if max_examples is None or len(rows) <= max_examples:
        return list(rows)
    by_task: dict[str, list[dict]] = {}
    for row in rows:
        by_task.setdefault(row["task"], []).append(row)
    selected: list[dict] = []
    cursors = {task: 0 for task in by_task}
    tasks = list(by_task.keys())
    while len(selected) < max_examples:
        progressed = False
        for task in tasks:
            idx = cursors[task]
            if idx < len(by_task[task]):
                selected.append(by_task[task][idx])
                cursors[task] = idx + 1
                progressed = True
                if len(selected) >= max_examples:
                    break
        if not progressed:
            break
    return selected


def _release_runner(runner) -> None:
    del runner
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--csv-path", type=Path, default=None)
    parser.add_argument("--adapter-path", type=Path, default=None,
                        help="Trained v2 LoRA adapter directory.")
    parser.add_argument("--full-sft-path", type=Path, default=None,
                        help="Trained v2 full-SFT checkpoint directory.")
    parser.add_argument("--v1-challenge-jsonl", type=Path, default=None,
                        help="Optional path to original v1 challenge_test.jsonl; rebuilt deterministically if omitted.")
    parser.add_argument(
        "--datasets", nargs="+",
        choices=("v1_challenge", "v2_challenge", "baseline_test"),
        default=["v1_challenge", "v2_challenge"],
    )
    parser.add_argument("--skip-base", action="store_true",
                        help="Skip evaluating the base (un-finetuned) checkpoint.")
    parser.add_argument("--constrained-backend", choices=("auto", "xgrammar", "fsm", "none"), default="auto")
    parser.add_argument("--include-tool-only-ablation", action="store_true",
                        help="Also evaluate tool-call-only constrained decoding (disallowing refusal) as an ablation.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-examples", type=int, default=None,
                        help="Optional stratified cap per dataset for fast local runs.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/mitigation-comparison"))
    args = parser.parse_args()

    default_csv, default_model = resolve_paths()
    csv_path = args.csv_path or default_csv
    model_path = args.model_path or default_model

    df = load_data(csv_path)
    lookup = LookupTools(df)
    valid_tools = set(lookup.registry)

    datasets_map: dict[str, list[dict]] = {}
    if "v1_challenge" in args.datasets:
        if args.v1_challenge_jsonl is not None:
            v1_rows = normalize_v1_challenge_rows(_load_jsonl(args.v1_challenge_jsonl))
        else:
            v1_rows = build_v1_challenge_examples(df, v2_schema=True)
        datasets_map["v1_challenge"] = _stratified_cap(v1_rows, args.max_examples)
    if "v2_challenge" in args.datasets:
        datasets_map["v2_challenge"] = _stratified_cap(build_challenge_examples(df), args.max_examples)
    if "baseline_test" in args.datasets:
        baseline_test, _, _, _ = build_examples(df)
        datasets_map["baseline_test"] = _stratified_cap(baseline_test, args.max_examples)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_grammar_artifacts(args.output_dir / "grammars")

    # Build model specs to evaluate.
    model_specs: list[dict] = []
    if not args.skip_base:
        model_specs.append({
            "label": "base",
            "model_path": model_path,
            "adapter_path": None,
            "prompt": PT_BR_PROMPT,
        })
    if args.adapter_path is not None:
        model_specs.append({
            "label": "lora_v2",
            "model_path": model_path,
            "adapter_path": args.adapter_path,
            "prompt": PT_BR_PROMPT,
        })
    if args.full_sft_path is not None:
        model_specs.append({
            "label": "full_sft_v2",
            "model_path": args.full_sft_path,
            "adapter_path": None,
            "prompt": PT_BR_PROMPT,
        })
    if not model_specs:
        raise ValueError("No models selected to evaluate.")

    effective_backend = (
        None
        if args.constrained_backend == "none"
        else ("xgrammar" if (args.constrained_backend == "xgrammar" or (args.constrained_backend == "auto" and is_xgrammar_available())) else "fsm")
    )

    report: dict = {
        "system": collect_system_metadata(),
        "config": {
            "model_path": str(model_path),
            "adapter_path": str(args.adapter_path) if args.adapter_path else None,
            "full_sft_path": str(args.full_sft_path) if args.full_sft_path else None,
            "constrained_backend": effective_backend,
            "batch_size": args.batch_size,
            "max_examples": args.max_examples,
            "dataset_counts": {k: len(v) for k, v in datasets_map.items()},
        },
        "datasets": {k: [] for k in datasets_map},
    }

    for spec in model_specs:
        print(f"\n=== Loading {spec['label']} ===", flush=True)
        runner = FunctionGemma.from_pretrained(
            spec["model_path"],
            lookup,
            adapter_path=spec["adapter_path"],
            prompt=spec["prompt"],
        )

        modes: list[tuple[str, object]] = [(spec["label"], None)]
        if effective_backend is not None:
            modes.append((
                f"{spec['label']}+constrained({effective_backend})",
                build_logits_processor(runner.processor, backend=effective_backend, allow_refusal=True),
            ))
            if args.include_tool_only_ablation:
                modes.append((
                    f"{spec['label']}+constrained_tool_only({effective_backend})",
                    build_logits_processor(runner.processor, backend=effective_backend, allow_refusal=False),
                ))

        for variant_name, lp in modes:
            for ds_name, examples in datasets_map.items():
                print(f"Evaluating {variant_name} on {ds_name} ({len(examples)} examples)...", flush=True)
                rows = evaluate_batched(
                    examples,
                    lambda qs, _lp=lp: runner.generate_tool_calls(qs, logits_processor=_lp),
                    lookup.registry,
                    batch_size=args.batch_size,
                )
                acc = summarize(rows)
                err = decompose_errors(rows, valid_tools=valid_tools)
                safe_name = variant_name.replace("(", "_").replace(")", "").replace("+", "_")
                write_jsonl(args.output_dir / f"{ds_name}__{safe_name}_results.jsonl", rows)
                entry = {
                    "name": variant_name,
                    "base_model_label": spec["label"],
                    "constrained": lp is not None,
                    "constrained_backend": effective_backend if lp is not None else None,
                    "accuracy": acc,
                    "errors": err,
                }
                report["datasets"][ds_name].append(entry)
                print(
                    f"  -> EM={acc['overall_exact_match_rate']*100:.2f}% | "
                    f"DB_hit={(acc['overall_db_hit_rate'] or 0)*100:.2f}% | "
                    f"ParseErr={(err['rates']['parse_error_rate'] or 0)*100:.2f}% | "
                    f"Refusal P/R={acc['refusal_precision']}/{acc['refusal_recall']}",
                    flush=True,
                )

        _release_runner(runner)

    json_path = args.output_dir / "mitigation_comparison.json"
    md_path = args.output_dir / "mitigation_comparison.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_text = format_mitigation_report(report)
    md_path.write_text(md_text, encoding="utf-8")
    print(f"\nSaved JSON report to {json_path}")
    print(f"Saved Markdown report to {md_path}\n")
    print(md_text)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Quantization and serving benchmark runner (TTFT, tok/s, peak memory, accuracy drop).

Supports three execution modes (combinable in one run):
1. HuggingFace Transformers precisions (``--hf-precisions fp32 bf16 int8_dynamic bnb_8bit bnb_4bit``)
2. Local GGUF files via ``llama-server`` (``--gguf-paths path1.gguf path2.gguf``)
3. External OpenAI-compatible server (``--server-url http://127.0.0.1:8000 --server-type vllm|sglang|llama_cpp``)
"""

import argparse
import gc
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

SCRIPT_DIR = Path(__file__).resolve().parent
for root in (SCRIPT_DIR, SCRIPT_DIR.parent):
    if (root / "src/nfse/__init__.py").is_file():
        sys.path.insert(0, str(root / "src"))
        break
    if (root / "nfse-code.zip").is_file():
        sys.path.insert(0, f"{root / 'nfse-code.zip'}/src")
        break

from nfse.benchmark import (
    benchmark_runner,
    collect_system_metadata,
    compute_accuracy_drop,
    format_serving_report,
    stream_openai_completion,
)
from nfse.constrained import build_ebnf_grammar, build_gbnf_grammar, build_logits_processor
from nfse.datasets import (
    build_challenge_examples,
    build_examples,
    build_v1_challenge_examples,
    write_jsonl,
)
from nfse.export import _dir_size_mb, find_llama_cpp_tools
from nfse.inference import PT_BR_PROMPT, SUPPORTED_PRECISIONS, FunctionGemma
from nfse.resources import load_data, resolve_paths
from nfse.tools import LookupTools


def _stratified_cap(rows: list[dict], max_examples: int | None) -> list[dict]:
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


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_server(base_url: str, timeout: float = 60.0) -> None:
    deadline = time.perf_counter() + timeout
    health_urls = (base_url.rstrip("/") + "/health", base_url.rstrip("/") + "/v1/models")
    while time.perf_counter() < deadline:
        for url in health_urls:
            try:
                with urllib.request.urlopen(url, timeout=2.0) as resp:
                    if 200 <= resp.status < 300:
                        return
            except Exception:
                continue
        time.sleep(0.5)
    raise TimeoutError(f"Serving endpoint at {base_url} did not become ready within {timeout}s")


def _render_prompt_fn(tokenizer_path: Path, lookup: LookupTools, prompt_text: str):
    from transformers import AutoTokenizer
    from transformers.utils import get_json_schema

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, fix_mistral_regex=False)
    tools = [get_json_schema(fn) for fn in lookup.registry.values()]

    def render(question: str) -> str:
        return tokenizer.apply_chat_template(
            [
                {"role": "developer", "content": prompt_text},
                {"role": "user", "content": question},
            ],
            tools=tools,
            add_generation_prompt=True,
            tokenize=False,
        )

    return render


def _infer_gguf_precision(path: Path) -> str:
    stem = path.stem.lower()
    for tag in ("q2_k", "q3_k_m", "q4_0", "q4_k_m", "q4_k_s", "q5_0", "q5_k_m", "q6_k", "q8_0", "bf16", "f16", "f32"):
        if tag in stem:
            return tag
    return "gguf"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=None,
                        help="Merged, full-SFT, or base HF checkpoint directory.")
    parser.add_argument("--adapter-path", type=Path, default=None,
                        help="Optional LoRA adapter directory (if benchmarking unmerged LoRA).")
    parser.add_argument("--csv-path", type=Path, default=None)
    parser.add_argument(
        "--dataset", choices=("v1_challenge", "v2_challenge", "baseline_test"), default="v2_challenge",
    )
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--hf-precisions", nargs="*", default=[],
                        choices=list(SUPPORTED_PRECISIONS),
                        help="Transformers precisions to benchmark (e.g. fp32 bf16 int8_dynamic).")
    parser.add_argument("--gguf-paths", nargs="*", type=Path, default=[],
                        help="GGUF files to benchmark via llama-server.")
    parser.add_argument("--llama-cpp-dir", type=Path, default=None)
    parser.add_argument("--llama-ngl", type=int, default=99,
                        help="GPU layers to offload in llama-server (0 for CPU-only).")
    parser.add_argument("--llama-ctx-size", type=int, default=2048)
    parser.add_argument("--server-url", type=str, default=None,
                        help="Existing OpenAI-compatible server URL (vLLM / SGLang / llama-server).")
    parser.add_argument("--server-type", choices=("llama_cpp", "vllm", "sglang"), default="vllm")
    parser.add_argument("--server-model", type=str, default="default")
    parser.add_argument("--server-precision", type=str, default="bf16")
    parser.add_argument("--server-name", type=str, default=None)
    parser.add_argument("--constrained", action="store_true",
                        help="Enable grammar-constrained decoding during serving benchmark.")
    parser.add_argument("--constrained-backend", choices=("auto", "xgrammar", "fsm"), default="auto")
    parser.add_argument("--reference-variant", type=str, default=None,
                        help="Variant name used as accuracy reference (defaults to first variant).")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/serving-benchmark"))
    args = parser.parse_args()

    default_csv, default_model = resolve_paths()
    csv_path = args.csv_path or default_csv
    model_path = args.model_path or default_model

    if not args.hf_precisions and not args.gguf_paths and not args.server_url:
        args.hf_precisions = ["fp32"]

    df = load_data(csv_path)
    lookup = LookupTools(df)
    if args.dataset == "v1_challenge":
        examples = build_v1_challenge_examples(df, v2_schema=True)
    elif args.dataset == "v2_challenge":
        examples = build_challenge_examples(df)
    else:
        examples, _, _, _ = build_examples(df)
    examples = _stratified_cap(examples, args.max_examples)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    variants: list[dict] = []

    # 1. HuggingFace Transformers precision sweep
    for precision in args.hf_precisions:
        variant_name = f"transformers-{precision}" + ("-constrained" if args.constrained else "")
        print(f"\n=== Benchmarking {variant_name} ({len(examples)} examples) ===", flush=True)
        runner = FunctionGemma.from_pretrained(
            model_path,
            lookup,
            adapter_path=args.adapter_path,
            prompt=PT_BR_PROMPT,
            precision=precision,
        )
        lp = (
            build_logits_processor(runner.processor, backend=args.constrained_backend, allow_refusal=True)
            if args.constrained
            else None
        )
        size_mb = _dir_size_mb(model_path) if model_path.is_dir() else None
        record, rows = benchmark_runner(
            variant_name,
            examples,
            lambda q, _r=runner, _lp=lp: _r.generate_with_metrics(q, logits_processor=_lp),
            lookup.registry,
            warmup=args.warmup,
            backend="transformers",
            precision=precision,
            constrained=args.constrained,
            artifact_size_mb=size_mb,
        )
        write_jsonl(args.output_dir / f"{variant_name}_results.jsonl", rows)
        variants.append(record)
        del runner
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # 2. GGUF files via managed llama-server
    if args.gguf_paths:
        tools = find_llama_cpp_tools(args.llama_cpp_dir)
        llama_server = tools["llama_server"]
        if llama_server is None:
            raise FileNotFoundError(
                "llama-server not found. Install/build llama.cpp and pass --llama-cpp-dir or add llama-server to PATH."
            )
        tokenizer_src = args.adapter_path or model_path
        render_prompt = _render_prompt_fn(tokenizer_src, lookup, PT_BR_PROMPT)
        grammar_str = build_gbnf_grammar(allow_refusal=True) if args.constrained else None

        for gguf_path in args.gguf_paths:
            if not gguf_path.is_file():
                raise FileNotFoundError(f"GGUF file not found: {gguf_path}")
            precision = _infer_gguf_precision(gguf_path)
            variant_name = f"llama.cpp-{precision}" + ("-constrained" if args.constrained else "")
            port = _pick_free_port()
            base_url = f"http://127.0.0.1:{port}"
            cmd = [
                str(llama_server),
                "-m", str(gguf_path),
                "--host", "127.0.0.1",
                "--port", str(port),
                "-c", str(args.llama_ctx_size),
                "-ngl", str(args.llama_ngl),
            ]
            print(f"\n=== Launching llama-server for {variant_name} on port {port} ===", flush=True)
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                _wait_for_server(base_url, timeout=90.0)
                record, rows = benchmark_runner(
                    variant_name,
                    examples,
                    lambda q, _u=base_url: stream_openai_completion(
                        _u, render_prompt(q), server_type="llama_cpp", grammar=grammar_str,
                    ),
                    lookup.registry,
                    warmup=args.warmup,
                    backend="llama.cpp",
                    precision=precision,
                    constrained=args.constrained,
                    artifact_size_mb=_dir_size_mb(gguf_path),
                    server_pid=proc.pid,
                )
                write_jsonl(args.output_dir / f"{variant_name}_results.jsonl", rows)
                variants.append(record)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

    # 3. External OpenAI-compatible server (vLLM / SGLang / llama-server)
    if args.server_url:
        tokenizer_src = args.adapter_path or model_path
        render_prompt = _render_prompt_fn(tokenizer_src, lookup, PT_BR_PROMPT)
        grammar_str = (
            build_gbnf_grammar(allow_refusal=True)
            if (args.constrained and args.server_type == "llama_cpp")
            else (build_ebnf_grammar(allow_refusal=True) if args.constrained else None)
        )
        variant_name = args.server_name or (
            f"{args.server_type}-{args.server_precision}" + ("-constrained" if args.constrained else "")
        )
        print(f"\n=== Benchmarking {variant_name} at {args.server_url} ===", flush=True)
        record, rows = benchmark_runner(
            variant_name,
            examples,
            lambda q: stream_openai_completion(
                args.server_url,
                render_prompt(q),
                model=args.server_model,
                server_type=args.server_type,
                grammar=grammar_str,
            ),
            lookup.registry,
            warmup=args.warmup,
            backend=args.server_type,
            precision=args.server_precision,
            constrained=args.constrained,
        )
        write_jsonl(args.output_dir / f"{variant_name}_results.jsonl", rows)
        variants.append(record)

    # Compute accuracy drop vs reference variant.
    ref_name = args.reference_variant or (variants[0]["name"] if variants else None)
    ref_entry = next((v for v in variants if v["name"] == ref_name), variants[0] if variants else None)
    ref_acc = ref_entry["accuracy"] if ref_entry else None
    for v in variants:
        v["drop_vs_reference"] = compute_accuracy_drop(v["accuracy"], ref_acc)

    report = {
        "system": collect_system_metadata(),
        "dataset": args.dataset,
        "example_count": len(examples),
        "warmup": args.warmup,
        "reference_variant": ref_name,
        "variants": variants,
    }
    json_path = args.output_dir / "serving_benchmark.json"
    md_path = args.output_dir / "serving_benchmark.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_text = format_serving_report(report)
    md_path.write_text(md_text, encoding="utf-8")
    print(f"\nSaved JSON benchmark to {json_path}")
    print(f"Saved Markdown report to {md_path}\n")
    print(md_text)


if __name__ == "__main__":
    main()

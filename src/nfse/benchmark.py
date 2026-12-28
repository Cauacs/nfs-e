"""Systematic comparison and serving benchmark harness (TTFT, tok/s, memory, accuracy)."""

from collections.abc import Callable, Mapping, Sequence
import gc
import json
import math
import os
from pathlib import Path
import platform
import resource
import time
import urllib.request

from .evaluation import _score, decompose_errors, summarize


def _percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile (0 <= q <= 100) without extra dependencies."""
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    pos = (q / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return round(ordered[lo], 3)
    frac = pos - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 3)


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return round(sum(float(v) for v in values) / len(values), 3)


def summarize_latency_metrics(records: Sequence[Mapping]) -> dict:
    """Aggregate per-request TTFT, total latency, and throughput metrics."""
    ttfts = [r["ttft_ms"] for r in records if r.get("ttft_ms") is not None]
    totals = [r["total_latency_ms"] for r in records if r.get("total_latency_ms") is not None]
    tok_s = [r["tokens_per_sec"] for r in records if r.get("tokens_per_sec") is not None]
    decode_tok_s = [
        r["decode_tokens_per_sec"]
        for r in records
        if r.get("decode_tokens_per_sec") is not None and r["decode_tokens_per_sec"] > 0
    ]
    total_prompt = sum(int(r.get("prompt_tokens", 0)) for r in records)
    total_gen = sum(int(r.get("generated_tokens", 0)) for r in records)
    total_time_s = sum(float(r.get("total_latency_ms", 0.0)) for r in records) / 1000.0
    return {
        "requests": len(records),
        "total_prompt_tokens": total_prompt,
        "total_generated_tokens": total_gen,
        "ttft_ms": {
            "mean": _mean(ttfts),
            "p50": _percentile(ttfts, 50),
            "p95": _percentile(ttfts, 95),
            "p99": _percentile(ttfts, 99),
        },
        "total_latency_ms": {
            "mean": _mean(totals),
            "p50": _percentile(totals, 50),
            "p95": _percentile(totals, 95),
        },
        "tokens_per_sec": {
            "mean": _mean(tok_s),
            "p50": _percentile(tok_s, 50),
            "aggregate": round(total_gen / total_time_s, 3) if total_time_s > 0 else None,
        },
        "decode_tokens_per_sec": {
            "mean": _mean(decode_tok_s),
            "p50": _percentile(decode_tok_s, 50),
        },
    }


def _read_rss_mb(pid: int | None = None) -> float | None:
    """Read current resident set size (MB) for ``pid`` (defaults to current process)."""
    try:
        import psutil

        proc = psutil.Process(pid or os.getpid())
        return round(proc.memory_info().rss / (1024 * 1024), 2)
    except Exception:
        pass
    target = "self" if pid is None else str(pid)
    status_path = Path(f"/proc/{target}/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return round(int(parts[1]) / 1024.0, 2)
    if pid is None:
        # On Linux ru_maxrss is in KiB.
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    return None


class MemoryTracker:
    """Track CPU RSS (self or server PID) and CUDA peak VRAM across a benchmark run."""

    def __init__(self, *, pid: int | None = None):
        self.pid = pid
        self.start_rss_mb: float | None = None
        self.peak_rss_mb: float | None = None
        self._cuda_available = False

    def start(self) -> None:
        gc.collect()
        self.start_rss_mb = _read_rss_mb(self.pid)
        self.peak_rss_mb = self.start_rss_mb
        try:
            import torch

            if torch.cuda.is_available():
                self._cuda_available = True
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            self._cuda_available = False

    def sample(self) -> None:
        current = _read_rss_mb(self.pid)
        if current is not None and (self.peak_rss_mb is None or current > self.peak_rss_mb):
            self.peak_rss_mb = current

    def snapshot(self) -> dict:
        self.sample()
        gpu_peak_alloc_mb = None
        gpu_peak_reserved_mb = None
        if self._cuda_available:
            import torch

            gpu_peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            gpu_peak_reserved_mb = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2)
        return {
            "cpu_rss_start_mb": self.start_rss_mb,
            "cpu_rss_peak_mb": self.peak_rss_mb,
            "cpu_rss_delta_mb": (
                round(self.peak_rss_mb - self.start_rss_mb, 2)
                if self.peak_rss_mb is not None and self.start_rss_mb is not None
                else None
            ),
            "gpu_vram_peak_allocated_mb": gpu_peak_alloc_mb,
            "gpu_vram_peak_reserved_mb": gpu_peak_reserved_mb,
        }


def compute_accuracy_drop(summary: Mapping, reference_summary: Mapping | None) -> dict | None:
    """Compute signed percentage-point deltas relative to a reference variant."""
    if reference_summary is None:
        return None

    def _delta_pp(key: str) -> float | None:
        cur = summary.get(key)
        ref = reference_summary.get(key)
        if cur is None or ref is None:
            return None
        return round((cur - ref) * 100.0, 2)

    return {
        "exact_match_delta_pp": _delta_pp("overall_exact_match_rate"),
        "db_hit_delta_pp": _delta_pp("overall_db_hit_rate"),
        "refusal_precision_delta_pp": _delta_pp("refusal_precision"),
        "refusal_recall_delta_pp": _delta_pp("refusal_recall"),
    }


def collect_system_metadata() -> dict:
    """Collect CPU, RAM, Python, and optional CUDA device metadata for reports."""
    meta: dict = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch

        meta["torch"] = torch.__version__
        meta["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            meta["cuda_devices"] = [
                {
                    "name": torch.cuda.get_device_name(i),
                    "capability": list(torch.cuda.get_device_capability(i)),
                    "total_memory_mb": round(
                        torch.cuda.get_device_properties(i).total_memory / (1024 * 1024), 1
                    ),
                }
                for i in range(torch.cuda.device_count())
            ]
    except ImportError:
        meta["torch"] = None
    return meta


def benchmark_runner(
    name: str,
    examples: Sequence[dict],
    generate_with_metrics: Callable[[str], dict],
    registry: Mapping[str, Callable],
    *,
    warmup: int = 2,
    backend: str = "transformers",
    precision: str = "fp32",
    constrained: bool = False,
    artifact_size_mb: float | None = None,
    server_pid: int | None = None,
) -> tuple[dict, list[dict]]:
    """Run warmup + timed evaluation over ``examples`` and return (summary_record, rows)."""
    tracker = MemoryTracker(pid=server_pid)
    tracker.start()

    for example in examples[: max(0, warmup)]:
        generate_with_metrics(example["question"])
        tracker.sample()

    scored_rows: list[dict] = []
    latency_records: list[dict] = []
    for example in examples:
        gen = generate_with_metrics(example["question"])
        tracker.sample()
        scored = _score(example, gen["raw_output"], registry)
        scored["metrics"] = {
            k: gen[k]
            for k in (
                "prompt_tokens",
                "generated_tokens",
                "ttft_ms",
                "total_latency_ms",
                "decode_latency_ms",
                "tokens_per_sec",
                "decode_tokens_per_sec",
            )
            if k in gen
        }
        scored_rows.append(scored)
        latency_records.append(gen)

    accuracy = summarize(scored_rows)
    errors = decompose_errors(scored_rows, valid_tools=set(registry))
    latency = summarize_latency_metrics(latency_records)
    memory = tracker.snapshot()

    record = {
        "name": name,
        "backend": backend,
        "precision": precision,
        "constrained": constrained,
        "artifact_size_mb": artifact_size_mb,
        "accuracy": accuracy,
        "errors": errors,
        "latency": latency,
        "memory": memory,
    }
    return record, scored_rows


def stream_openai_completion(
    base_url: str,
    prompt: str,
    *,
    model: str = "default",
    max_tokens: int = 128,
    stop: Sequence[str] = ("<start_function_response>", "<end_of_turn>", "<eos>"),
    server_type: str = "llama_cpp",
    grammar: str | None = None,
    api_key: str | None = None,
    timeout: float = 120.0,
) -> dict:
    """Send a streaming ``/v1/completions`` request and measure exact TTFT and tok/s.

    Works with ``llama-server`` (llama.cpp), ``vllm serve`` (XGrammar / XGrammar-2),
    and ``sglang.launch_server`` (XGrammar) via OpenAI-compatible SSE streaming.
    """
    endpoint = base_url.rstrip("/") + "/v1/completions"
    payload: dict = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stop": list(stop),
    }
    if grammar:
        if server_type == "llama_cpp":
            payload["grammar"] = grammar
        elif server_type == "vllm":
            payload["structured_outputs"] = {"grammar": grammar}
        elif server_type == "sglang":
            payload["ebnf"] = grammar
        else:
            raise ValueError(f"Unsupported server_type for grammar: {server_type!r}")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    chunks: list[str] = []
    chunk_count = 0
    usage: dict = {}
    start = time.perf_counter()
    first_token_time: float | None = None

    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[len("data:") :].strip()
            if data_str == "[DONE]":
                break
            event = json.loads(data_str)
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            choices = event.get("choices") or []
            if choices:
                text_delta = choices[0].get("text")
                if text_delta:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    chunks.append(text_delta)
                    chunk_count += 1

    end = time.perf_counter()
    first_token = first_token_time or end
    raw_output = "".join(chunks)
    gen_tokens = int(usage.get("completion_tokens") or chunk_count)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    ttft_s = max(0.0, first_token - start)
    total_s = max(1e-9, end - start)
    decode_s = max(0.0, end - first_token)
    decode_tokens = max(0, gen_tokens - 1)

    return {
        "raw_output": raw_output,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": gen_tokens,
        "ttft_ms": round(ttft_s * 1000.0, 3),
        "total_latency_ms": round(total_s * 1000.0, 3),
        "decode_latency_ms": round(decode_s * 1000.0, 3),
        "tokens_per_sec": round(gen_tokens / total_s, 3) if gen_tokens else 0.0,
        "decode_tokens_per_sec": (
            round(decode_tokens / decode_s, 3) if decode_tokens and decode_s > 0 else 0.0
        ),
    }


def _fmt_pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.2f}%"


def _fmt_num(value: float | None, suffix: str = "") -> str:
    return "-" if value is None else f"{value:.2f}{suffix}"


def _fmt_delta(value: float | None) -> str:
    return "-" if value is None else f"{value:+.2f} pp"


def format_mitigation_report(report: Mapping) -> str:
    """Format a mitigation-lever comparison JSON dict into readable Markdown tables."""
    lines: list[str] = [
        "# Mitigation Levers Comparison (Base vs LoRA vs Full SFT × Constrained Decoding)",
        "",
    ]
    for dataset_name, variants in report.get("datasets", {}).items():
        lines.append(f"## Dataset: `{dataset_name}`")
        lines.append("")
        lines.append(
            "| Variant | EM | DB Hit | Empty Res | Refusal P | Refusal R | "
            "Parse Err | Schema/Syntax Err | Semantic Err | Tool Acc |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for entry in variants:
            acc = entry["accuracy"]
            err = entry["errors"]["rates"]
            lines.append(
                f"| `{entry['name']}` "
                f"| {_fmt_pct(acc['overall_exact_match_rate'])} "
                f"| {_fmt_pct(acc['overall_db_hit_rate'])} "
                f"| {_fmt_pct(acc['overall_empty_result_rate'])} "
                f"| {_fmt_pct(acc['refusal_precision'])} "
                f"| {_fmt_pct(acc['refusal_recall'])} "
                f"| {_fmt_pct(err['parse_error_rate'])} "
                f"| {_fmt_pct(err['schema_or_syntax_error_rate'])} "
                f"| {_fmt_pct(err['semantic_error_rate'])} "
                f"| {_fmt_pct(err['in_scope_tool_selection_accuracy'])} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def format_serving_report(report: Mapping) -> str:
    """Format a quantization & serving benchmark JSON dict into a Markdown table."""
    lines: list[str] = [
        "# Quantization & Serving Benchmark Report",
        "",
        f"Dataset: `{report.get('dataset', 'unknown')}` "
        f"({report.get('example_count', 0)} examples, reference: `{report.get('reference_variant', '-')}`)",
        "",
        "| Variant | Backend | Precision | Size (MB) | TTFT p50 (ms) | TTFT p95 (ms) | "
        "Decode tok/s | Peak RAM (MB) | Peak VRAM (MB) | EM | Δ EM | DB Hit | Parse Err |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in report.get("variants", []):
        acc = entry["accuracy"]
        err = entry["errors"]["rates"]
        lat = entry["latency"]
        mem = entry["memory"]
        drop = entry.get("drop_vs_reference") or {}
        lines.append(
            f"| `{entry['name']}` "
            f"| {entry['backend']} "
            f"| {entry['precision']} "
            f"| {_fmt_num(entry.get('artifact_size_mb'))} "
            f"| {_fmt_num(lat['ttft_ms']['p50'])} "
            f"| {_fmt_num(lat['ttft_ms']['p95'])} "
            f"| {_fmt_num(lat['decode_tokens_per_sec']['p50'])} "
            f"| {_fmt_num(mem['cpu_rss_peak_mb'])} "
            f"| {_fmt_num(mem['gpu_vram_peak_allocated_mb'])} "
            f"| {_fmt_pct(acc['overall_exact_match_rate'])} "
            f"| {_fmt_delta(drop.get('exact_match_delta_pp'))} "
            f"| {_fmt_pct(acc['overall_db_hit_rate'])} "
            f"| {_fmt_pct(err['parse_error_rate'])} |"
        )
    lines.append("")
    return "\n".join(lines)

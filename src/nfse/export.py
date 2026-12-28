"""LoRA weight merging and GGUF export/quantization helpers (llama.cpp)."""

from collections.abc import Sequence
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .inference import PT_BR_PROMPT, FunctionGemma
from .peft_compat import skip_torchao_dispatch
from .tools import LookupTools

DEFAULT_GGUF_QUANTIZATIONS: tuple[str, ...] = ("f16", "q8_0", "q6_k", "q5_k_m", "q4_k_m")
DEFAULT_VERIFY_QUESTIONS: tuple[str, ...] = (
    "Qual a situação de Franca em SP?",
    "Consulte o código IBGE 3550308 na NFS-e.",
    "Quais são os 5 estados com maior taxa de adesão ao emissor nacional?",
    "Qual a alíquota padrão de ISS para serviços de TI no Brasil?",
)


def _dir_size_mb(path: Path) -> float:
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 2)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def merge_lora_adapter(
    model_path: str | Path,
    adapter_path: str | Path,
    output_dir: str | Path,
    *,
    dtype: str = "fp32",
    verify: bool = False,
    lookup: LookupTools | None = None,
    verify_questions: Sequence[str] = DEFAULT_VERIFY_QUESTIONS,
) -> dict:
    """Merge a LoRA adapter into base weights and save a standalone HF checkpoint.

    Preserves the adapter's patched tokenizer and ``chat_template.jinja``, copies
    ``training_summary.json`` if present, and writes ``merge_manifest.json``.
    When ``verify=True``, checks greedy generation parity between the unmerged
    ``PeftModel`` and the reloaded merged checkpoint.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import get_json_schema

    model_path = Path(model_path)
    adapter_path = Path(adapter_path)
    output_dir = Path(output_dir)

    if not model_path.is_dir():
        raise FileNotFoundError(f"Base model not found at {model_path}")
    if not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"LoRA adapter not found at {adapter_path}")

    dtype_map = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }
    if dtype not in dtype_map:
        raise ValueError(f"Unsupported merge dtype {dtype!r}; choose from {tuple(dtype_map)}")
    torch_dtype = dtype_map[dtype]

    tokenizer = AutoTokenizer.from_pretrained(adapter_path, fix_mistral_regex=False)
    base_model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
    with skip_torchao_dispatch():
        peft_model = PeftModel.from_pretrained(base_model, adapter_path)
    peft_model.eval()

    unmerged_outputs: list[str] | None = None
    if verify:
        if lookup is None:
            raise ValueError("lookup is required when verify=True")
        tools = [get_json_schema(tool) for tool in lookup.registry.values()]
        unmerged_runner = FunctionGemma(tokenizer, peft_model, tools, prompt=PT_BR_PROMPT)
        unmerged_outputs = unmerged_runner.generate_tool_calls(list(verify_questions))

    merged_model = peft_model.merge_and_unload()
    if torch_dtype != torch.float32:
        merged_model = merged_model.to(dtype=torch_dtype)

    output_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    training_summary_src = adapter_path / "training_summary.json"
    if training_summary_src.is_file():
        shutil.copy2(training_summary_src, output_dir / "training_summary.json")

    parity_matches = 0
    mismatches: list[dict] = []
    if verify and unmerged_outputs is not None:
        reloaded_runner = FunctionGemma.from_pretrained(
            output_dir, lookup, prompt=PT_BR_PROMPT, precision=dtype,
        )
        merged_outputs = reloaded_runner.generate_tool_calls(list(verify_questions))
        for q, before, after in zip(verify_questions, unmerged_outputs, merged_outputs, strict=True):
            if before == after:
                parity_matches += 1
            else:
                mismatches.append({"question": q, "unmerged": before, "merged": after})

    manifest = {
        "base_model_path": str(model_path.resolve()),
        "adapter_path": str(adapter_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "dtype": dtype,
        "size_mb": _dir_size_mb(output_dir),
        "verified": bool(verify),
        "parity_matches": parity_matches if verify else None,
        "parity_total": len(verify_questions) if verify else None,
        "mismatches": mismatches if verify else None,
    }
    (output_dir / "merge_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def find_llama_cpp_tools(llama_cpp_dir: str | Path | None = None) -> dict[str, Path | None]:
    """Locate ``convert_hf_to_gguf.py`` and llama.cpp binaries if installed."""
    roots: list[Path] = []
    if llama_cpp_dir is not None:
        roots.append(Path(llama_cpp_dir).expanduser())
    if os.environ.get("LLAMA_CPP_DIR"):
        roots.append(Path(os.environ["LLAMA_CPP_DIR"]).expanduser())

    def _find_binary(name: str) -> Path | None:
        for root in roots:
            for candidate in (root / name, root / "build" / "bin" / name, root / "bin" / name):
                if candidate.is_file():
                    return candidate
        found = shutil.which(name)
        return Path(found) if found else None

    convert_script: Path | None = None
    for root in roots:
        candidate = root / "convert_hf_to_gguf.py"
        if candidate.is_file():
            convert_script = candidate
            break
    if convert_script is None:
        found = shutil.which("convert_hf_to_gguf.py")
        if found:
            convert_script = Path(found)

    return {
        "convert_hf_to_gguf": convert_script,
        "llama_quantize": _find_binary("llama-quantize"),
        "llama_cli": _find_binary("llama-cli"),
        "llama_server": _find_binary("llama-server"),
    }


def export_to_gguf(
    merged_dir: str | Path,
    output_dir: str | Path,
    *,
    quantizations: Sequence[str] = DEFAULT_GGUF_QUANTIZATIONS,
    base_outtype: str = "f16",
    model_prefix: str = "nfse-functiongemma",
    llama_cpp_dir: str | Path | None = None,
    dry_run: bool = False,
) -> dict:
    """Convert a merged HF checkpoint to GGUF and quantize across precisions via llama.cpp.

    When ``dry_run=True``, writes the manifest and planned commands without invoking
    external binaries. When ``dry_run=False`` and required llama.cpp tools are absent,
    raises ``FileNotFoundError`` with exact setup instructions.
    """
    merged_dir = Path(merged_dir)
    output_dir = Path(output_dir)
    if not merged_dir.is_dir():
        raise FileNotFoundError(f"Merged checkpoint directory not found at {merged_dir}")

    tools = find_llama_cpp_tools(llama_cpp_dir)
    convert_cmd_bin = str(tools["convert_hf_to_gguf"] or "convert_hf_to_gguf.py")
    quantize_cmd_bin = str(tools["llama_quantize"] or "llama-quantize")

    base_outtype_norm = base_outtype.lower()
    base_gguf = output_dir / f"{model_prefix}-{base_outtype_norm}.gguf"

    commands: list[list[str]] = [
        [
            sys.executable,
            convert_cmd_bin,
            str(merged_dir),
            "--outfile",
            str(base_gguf),
            "--outtype",
            base_outtype_norm,
        ]
    ]
    artifact_targets: list[tuple[str, Path, list[str] | None]] = [
        (base_outtype_norm, base_gguf, None)
    ]
    for q in quantizations:
        q_norm = q.lower()
        if q_norm == base_outtype_norm:
            continue
        target_path = output_dir / f"{model_prefix}-{q_norm}.gguf"
        q_cmd = [quantize_cmd_bin, str(base_gguf), str(target_path), q.upper()]
        commands.append(q_cmd)
        artifact_targets.append((q_norm, target_path, q_cmd))

    needs_quantize = any(cmd is not None for _, _, cmd in artifact_targets)
    if not dry_run:
        missing = []
        if tools["convert_hf_to_gguf"] is None:
            missing.append("convert_hf_to_gguf.py")
        if needs_quantize and tools["llama_quantize"] is None:
            missing.append("llama-quantize")
        if missing:
            raise FileNotFoundError(
                f"Missing llama.cpp tools: {', '.join(missing)}. "
                "Install/build llama.cpp and pass --llama-cpp-dir or set LLAMA_CPP_DIR, "
                "or pass --dry-run to inspect the exact conversion commands."
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    if not dry_run:
        for cmd in commands:
            subprocess.run(cmd, check=True)

    merged_size_mb = _dir_size_mb(merged_dir)
    artifacts = []
    for precision, path, _ in artifact_targets:
        size_mb = _dir_size_mb(path) if path.is_file() else None
        compression = (
            round(merged_size_mb / size_mb, 2) if (size_mb and size_mb > 0 and merged_size_mb > 0) else None
        )
        artifacts.append({
            "precision": precision,
            "path": str(path),
            "exists": path.is_file(),
            "size_mb": size_mb,
            "compression_vs_merged": compression,
        })

    manifest = {
        "merged_dir": str(merged_dir.resolve()),
        "merged_size_mb": merged_size_mb,
        "output_dir": str(output_dir.resolve()),
        "base_outtype": base_outtype_norm,
        "executed": not dry_run,
        "commands": [" ".join(cmd) for cmd in commands],
        "artifacts": artifacts,
    }
    (output_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest

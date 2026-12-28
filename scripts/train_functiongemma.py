#!/usr/bin/env python3
"""LoRA and full-SFT fine-tuning for FunctionGemma on the NFS-e tool-call JSONL files.

Example (Kaggle GPU — LoRA):
  python scripts/train_functiongemma.py \
    --model-path /kaggle/input/functiongemma/transformers/default/1 \
    --csv-path /kaggle/input/nfs-e-emissor-nacional-nos-5-570-municpios/...csv \
    --train train_candidates.jsonl --validation validation.jsonl \
    --training-mode lora \
    --output-dir /kaggle/working/nfse-functiongemma-lora

Example (Kaggle GPU — Full SFT at 270M scale):
  python scripts/train_functiongemma.py \
    --model-path /kaggle/input/functiongemma/transformers/default/1 \
    --csv-path /kaggle/input/nfs-e-emissor-nacional-nos-5-570-municpios/...csv \
    --train train_candidates.jsonl --validation validation.jsonl \
    --training-mode full \
    --output-dir /kaggle/working/nfse-functiongemma-full-sft
"""

import argparse
import json
import os
from pathlib import Path
import re
import sys

import torch
from torch.utils.data import Dataset

# This entry point runs in a separate Kaggle subprocess, so it cannot inherit the
# notebook's sys.path. Support local src/ and the attached code-only ZIP layout.
SCRIPT_DIR = Path(__file__).resolve().parent
for root in (SCRIPT_DIR, SCRIPT_DIR.parent):
    if (root / "src/nfse/__init__.py").is_file():
        sys.path.insert(0, str(root / "src"))
        break
    if (root / "nfse-code.zip").is_file():
        sys.path.insert(0, f"{root / 'nfse-code.zip'}/src")
        break

from nfse.inference import PT_BR_PROMPT
from nfse.parsing import parse_tool_call
from nfse.peft_compat import skip_torchao_dispatch
from nfse.resources import load_data
from nfse.tools import LookupTools

# Google's FunctionGemma 270M v1 chat_template.jinja emits `}<end_function_call>`
# both inside `{%- if 'arguments' in function -%}` and again immediately after
# `{%- endif -%}`. Remove the redundant inner closer while preserving the outer one.
_DUPLICATE_CALL_CLOSER_RE = re.compile(
    r"([ \t]*\{\{-\s*'\}<end_function_call>'\s*-\}\}\r?\n)"
    r"([ \t]*\{%-?\s*endif\s*-?%\}\r?\n)"
    r"([ \t]*\{\{-\s*'\}<end_function_call>'\s*-\}\})"
)


def patch_functiongemma_chat_template(tokenizer) -> bool:
    """Fix the upstream duplicate `}<end_function_call>` in FunctionGemma's chat template."""
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str):
        return False
    fixed, count = _DUPLICATE_CALL_CLOSER_RE.subn(r"\2\3", template, count=1)
    if count:
        tokenizer.chat_template = fixed
        return True
    return False


DEFAULT_REFUSAL_RESPONSE = (
    "Não há uma ferramenta disponível para responder a essa pergunta. "
    "Posso apenas consultar a adesão de municípios e estados ao emissor nacional da NFS-e."
)

_FORBIDDEN_REFUSAL_TOKENS = (
    "<start_function_call>",
    "<end_function_call>",
    "<start_function_response>",
    "<end_of_turn>",
)


def _resolve_refusal_response(row: dict, location: str) -> str:
    """Return a validated plain-text Portuguese refusal response for expected=None rows."""
    response = row.get("response")
    if response is None:
        return DEFAULT_REFUSAL_RESPONSE
    if not isinstance(response, str) or not response.strip():
        raise ValueError(f"{location}: expected non-empty string response when expected is None")
    text = response.strip()
    if any(token in text for token in _FORBIDDEN_REFUSAL_TOKENS):
        raise ValueError(f"{location}: refusal response must be plain text without control tokens")
    try:
        parsed = parse_tool_call(text)
    except ValueError as error:
        raise ValueError(f"{location}: refusal response looks like a malformed tool call") from error
    if parsed is not None:
        raise ValueError(f"{location}: refusal response must not contain a tool call")
    return text


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError(f"No examples found in {path}")
    for index, row in enumerate(rows, 1):
        if not all(key in row for key in ("question", "expected")):
            raise ValueError(f"{path}:{index}: expected question and expected fields")
        expected = row["expected"]
        if expected is None:
            _resolve_refusal_response(row, f"{path}:{index}")
        elif not isinstance(expected, dict) or set(expected) != {"function", "arguments"}:
            raise ValueError(f"{path}:{index}: invalid expected tool-call shape")
    return rows


class ToolCallDataset(Dataset):
    def __init__(self, rows, tokenizer, tools, max_length: int):
        patch_functiongemma_chat_template(tokenizer)
        self.items = []
        for index, row in enumerate(rows, 1):
            expected = row["expected"]
            if expected is None:
                refusal = _resolve_refusal_response(row, f"Example {index}")
                assistant_message = {"role": "assistant", "content": refusal}
            elif isinstance(expected, dict) and set(expected) == {"function", "arguments"}:
                refusal = None
                assistant_message = {
                    "role": "assistant",
                    "tool_calls": [{
                        "type": "function",
                        "function": {
                            "name": expected["function"],
                            "arguments": expected["arguments"],
                        },
                    }],
                }
            else:
                raise ValueError(f"Example {index}: invalid expected tool-call shape")

            messages = [
                {"role": "developer", "content": PT_BR_PROMPT},
                {"role": "user", "content": row["question"]},
                assistant_message,
            ]
            # Render the conversation as in Google's FunctionGemma SFT guide.
            # Keep the separately encoded generation prompt identical to inference,
            # and split in text rather than comparing version-dependent template outputs.
            prompt = tokenizer.apply_chat_template(
                messages[:2], tools=tools, add_generation_prompt=True, tokenize=False,
            )
            full_text = tokenizer.apply_chat_template(
                messages, tools=tools, add_generation_prompt=False, tokenize=False,
            )
            target = full_text.removeprefix(prompt)
            if expected is None:
                try:
                    parsed = parse_tool_call(target)
                except ValueError as error:
                    raise ValueError(
                        f"Example {index}: unexpected rendered refusal target {target!r}. "
                        "Check the FunctionGemma chat template."
                    ) from error
                if (
                    target == full_text
                    or target != f"{refusal}<end_of_turn>\n"
                    or parsed is not None
                ):
                    raise ValueError(
                        f"Example {index}: unexpected rendered refusal target {target!r}. "
                        "Check the FunctionGemma chat template."
                    )
            else:
                if (
                    target == full_text
                    or not target.startswith("<start_function_call>")
                    or not target.endswith("}<end_function_call><start_function_response>")
                    or target.count("<end_function_call>") != 1
                    or parse_tool_call(target) != expected
                ):
                    raise ValueError(
                        f"Example {index}: unexpected rendered tool-call target {target!r}. "
                        "Check the FunctionGemma chat template."
                    )
            # The template emits its own BOS and ends the prompt with
            # `<start_of_turn>model\n`, so encoding prompt and target separately
            # preserves the exact turn boundary for both tool calls and refusals.
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
            full_ids = prompt_ids + target_ids
            if len(full_ids) > max_length:
                raise ValueError(f"Example {index} is longer than --max-length={max_length}")
            labels = [-100] * len(prompt_ids) + target_ids
            self.items.append({"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class ToolCallCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        size = max(len(item["input_ids"]) for item in features)
        ids, masks, labels = [], [], []
        for item in features:
            pad = size - len(item["input_ids"])
            ids.append(item["input_ids"] + [self.pad_token_id] * pad)
            masks.append(item["attention_mask"] + [0] * pad)
            labels.append(item["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


DEFAULT_LORA_LR = 2e-4
DEFAULT_FULL_SFT_LR = 5e-5


def count_parameters(model) -> tuple[int, int]:
    """Return (trainable_parameters, total_parameters)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--csv-path", required=True, type=Path)
    parser.add_argument("--train", type=Path, default=Path("train_candidates.jsonl"))
    parser.add_argument("--validation", type=Path, default=Path("validation.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/functiongemma-lora"))
    parser.add_argument(
        "--training-mode", choices=("lora", "full"), default="lora",
        help="Train a LoRA adapter ('lora') or update all 270M parameters ('full').",
    )
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument(
        "--learning-rate", type=float, default=None,
        help=f"Defaults to {DEFAULT_LORA_LR:g} for LoRA and {DEFAULT_FULL_SFT_LR:g} for full SFT.",
    )
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--optim", type=str, default="adamw_torch")
    parser.add_argument("--batch-size", type=int, default=1, help="Microbatch size per device.")
    parser.add_argument("--gradient-accumulation-steps", type=int,
                        help="Defaults to an effective batch of about 16 examples across all ranks.")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="Run one tiny CPU/GPU training step to test the training loop; not a real experiment.",
    )
    args = parser.parse_args()

    learning_rate = (
        args.learning_rate
        if args.learning_rate is not None
        else (DEFAULT_LORA_LR if args.training_mode == "lora" else DEFAULT_FULL_SFT_LR)
    )

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = int(os.environ.get("RANK", "0")) == 0
    cuda_devices = torch.cuda.device_count()

    if not cuda_devices and not args.smoke_test:
        raise RuntimeError("Training requires a CUDA GPU; use --smoke-test only for a tiny local code check.")

    if cuda_devices > 1 and world_size == 1:
        parser.error("Use torchrun for multiple GPUs, or expose one with CUDA_VISIBLE_DEVICES=0.")

    if args.batch_size < 1 or (args.gradient_accumulation_steps is not None and args.gradient_accumulation_steps < 1):
        parser.error("Batch size and gradient accumulation must be positive.")

    microbatch = args.batch_size * world_size
    accumulation = args.gradient_accumulation_steps or max(1, (16 + microbatch - 1) // microbatch)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if cuda_devices and world_size > 1:
        torch.cuda.set_device(local_rank)

    gpu_major = torch.cuda.get_device_capability()[0] if cuda_devices else 0

    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed
    from transformers.utils import get_json_schema

    set_seed(args.seed)
    lookup = LookupTools(load_data(args.csv_path))
    tools = [get_json_schema(fn) for fn in lookup.registry.values()]
    # Transformers' Mistral regex patch is incompatible with this Gemma tokenizer;
    # keep the tokenizer.json pre-tokenizer rather than applying that patch.
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, fix_mistral_regex=False)
    patched_template = patch_functiongemma_chat_template(tokenizer)
    if is_main:
        print(f"Transformers {transformers.__version__}; tokenizer: {type(tokenizer).__name__}", flush=True)
        if patched_template:
            print("Patched duplicate }<end_function_call> in FunctionGemma chat template.", flush=True)
        print(f"Training mode: {args.training_mode}; learning rate: {learning_rate}; "
              f"Processes: {world_size}; visible CUDA devices: {cuda_devices}; "
              f"microbatch per device: {args.batch_size}; gradient accumulation: {accumulation}; "
              f"effective batch: {microbatch * accumulation}", flush=True)
    train_rows = read_jsonl(args.train)
    validation_rows = read_jsonl(args.validation)
    if args.smoke_test:
        # Exercise one full optimizer update with the configured microbatches.
        train_rows = train_rows[:microbatch * accumulation]
        validation_rows = validation_rows[:max(2, microbatch)]
    train_data = ToolCallDataset(train_rows, tokenizer, tools, args.max_length)
    validation_data = ToolCallDataset(validation_rows, tokenizer, tools, args.max_length)
    if is_main:
        print(f"Training examples: {len(train_data)}; validation examples: {len(validation_data)}", flush=True)

    # Let Trainer/Accelerate place the model and select AMP precision. In
    # particular, don't load BF16 checkpoint weights directly on a Kaggle T4.
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.float32)
    model.config.use_cache = False
    if args.training_mode == "lora":
        from peft import LoraConfig, get_peft_model

        with skip_torchao_dispatch():
            model = get_peft_model(model, LoraConfig(
                r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                bias="none", task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ))
    else:
        for param in model.parameters():
            param.requires_grad = True

    trainable_params, total_params = count_parameters(model)
    if is_main:
        pct = 100.0 * trainable_params / total_params if total_params else 0.0
        print(
            f"trainable params: {trainable_params:,} || all params: {total_params:,} || "
            f"trainable%: {pct:.4f}",
            flush=True,
        )

    training_args = TrainingArguments(
        output_dir=str(args.output_dir), num_train_epochs=args.epochs,
        learning_rate=learning_rate, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=accumulation,
        optim=args.optim,
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=1 if args.smoke_test else 25, logging_first_step=True,
        save_total_limit=2, report_to="none", prediction_loss_only=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False, use_cpu=not cuda_devices, seed=args.seed,
        max_steps=1 if args.smoke_test else -1,
        # Gemma 3 / FunctionGemma overflows in FP16 on Turing/T4 GPUs; train in
        # FP32 on T4 (270M fits easily) and use native BF16 on Ampere+ GPUs.
        fp16=False,
        bf16=gpu_major >= 8,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_data,
        eval_dataset=validation_data,
        data_collator=ToolCallCollator(tokenizer.pad_token_id),
    )
    if trainer.args.world_size != world_size:
        raise RuntimeError(f"Trainer detected {trainer.args.world_size} processes, expected {world_size}.")
    train_result = trainer.train()
    trainer.save_model(args.output_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output_dir)
        summary = {
            "training_mode": args.training_mode,
            "trainable_parameters": trainable_params,
            "total_parameters": total_params,
            "epochs": args.epochs,
            "learning_rate": learning_rate,
            "optim": args.optim,
            "lora_config": (
                {"r": args.lora_r, "lora_alpha": args.lora_alpha, "lora_dropout": args.lora_dropout}
                if args.training_mode == "lora"
                else None
            ),
            "batch_size_per_device": args.batch_size,
            "gradient_accumulation_steps": accumulation,
            "effective_batch_size": microbatch * accumulation,
            "world_size": world_size,
            "max_length": args.max_length,
            "seed": args.seed,
            "smoke_test": args.smoke_test,
            "fp16": training_args.fp16,
            "bf16": training_args.bf16,
            "train_examples": len(train_data),
            "validation_examples": len(validation_data),
            "global_step": trainer.state.global_step,
            "best_metric": trainer.state.best_metric,
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "train_metrics": train_result.metrics,
            "log_history": trainer.state.log_history,
        }
        summary_path = args.output_dir / "training_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Best checkpoint saved under {args.output_dir}")
        print(f"Training summary saved to {summary_path}")


if __name__ == "__main__":
    main()

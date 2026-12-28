"""FunctionGemma loading and generation; heavy dependencies are imported lazily."""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
import time

from .peft_compat import skip_torchao_dispatch
from .tools import LookupTools

DEVELOPER_PROMPT = (
    "You are an NFS-e function-calling assistant for Brazilian municipalities. "
    "Select the single tool that matches the question scope (city+UF, 7-digit IBGE code, "
    "city without UF, state stats, region/national stats, filtered city list, state ranking, "
    "or state capitals), or decline in plain text if out of scope."
)


PT_BR_PROMPT = (
    "Você é um assistente brasileiro para consultas sobre a adesão à NFS-e nacional "
    "(municípios, códigos IBGE, estados, regiões, rankings e capitais). "
    "Quando a pergunta estiver no escopo das ferramentas disponíveis, responda apenas com "
    "a chamada de ferramenta adequada, sem inventar dados. "
    "Quando a pergunta estiver fora do escopo, responda brevemente em português sem chamar nenhuma função."
)

SUPPORTED_PRECISIONS = ("auto", "fp32", "bf16", "fp16", "int8_dynamic", "bnb_8bit", "bnb_4bit")


def _select_inference_dtype(torch_module):
    """Use BF16 on Ampere+ CUDA GPUs and FP32 elsewhere; Gemma 3 overflows in FP16."""
    if torch_module.cuda.is_available() and torch_module.cuda.get_device_capability()[0] >= 8:
        return torch_module.bfloat16
    return torch_module.float32


def _resolve_load_config(precision: str, torch_module) -> tuple[object, dict]:
    """Return (dtype, extra_from_pretrained_kwargs) for a requested precision mode."""
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(f"Unsupported precision {precision!r}; choose from {SUPPORTED_PRECISIONS}")
    if precision == "auto":
        return _select_inference_dtype(torch_module), {}
    if precision == "fp32":
        return torch_module.float32, {}
    if precision == "bf16":
        return torch_module.bfloat16, {}
    if precision == "fp16":
        return torch_module.float16, {}
    if precision == "int8_dynamic":
        return torch_module.float32, {}

    from transformers import BitsAndBytesConfig

    if precision == "bnb_8bit":
        return _select_inference_dtype(torch_module), {
            "quantization_config": BitsAndBytesConfig(load_in_8bit=True),
        }
    compute_dtype = _select_inference_dtype(torch_module)
    return compute_dtype, {
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        ),
    }


def _configure_left_padding(processor) -> None:
    """Configure decoder-only left padding directly on the underlying tokenizer."""
    tokenizer = getattr(processor, "tokenizer", processor)
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"


def _pad_token_id(processor):
    tokenizer = getattr(processor, "tokenizer", processor)
    return getattr(tokenizer, "pad_token_id", getattr(processor, "pad_token_id", None))


def _is_finetuned_checkpoint(model_path: Path) -> bool:
    """Detect full-SFT or merged LoRA checkpoints saved by this repository."""
    return (
        (model_path / "training_summary.json").is_file()
        or (model_path / "merge_manifest.json").is_file()
    )


class _TTFTStreamer:
    """Minimal Transformers-compatible streamer that timestamps the first generated token."""

    def __init__(self, start_time: float):
        self.start_time = start_time
        self.first_token_time: float | None = None
        self._saw_prompt = False

    def put(self, value) -> None:
        # Transformers calls streamer.put(input_ids) once before decoding, then once per token.
        if not self._saw_prompt:
            self._saw_prompt = True
            return
        if self.first_token_time is None:
            self.first_token_time = time.perf_counter()

    def end(self) -> None:
        if self.first_token_time is None:
            self.first_token_time = time.perf_counter()


class FunctionGemma:
    def __init__(
        self,
        processor,
        model,
        tools: list[dict],
        prompt: str = DEVELOPER_PROMPT,
        *,
        logits_processor=None,
    ):
        _configure_left_padding(processor)
        self.processor = processor
        self.model = model
        self.tools = tools
        self.prompt = prompt
        self.logits_processor = logits_processor

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        lookup: LookupTools,
        *,
        adapter_path: str | Path | None = None,
        prompt: str | None = None,
        precision: str = "auto",
        logits_processor=None,
    ):
        model_path = Path(model_path)
        if not model_path.is_dir():
            raise FileNotFoundError(
                f"Checkpoint not found at {model_path}. Set FUNCTIONGEMMA_MODEL_PATH to the local checkpoint."
            )
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer
        from transformers.utils import get_json_schema

        use_cuda = torch.cuda.is_available()
        # Gemma 3 / FunctionGemma activations overflow in FP16 on Turing (T4) GPUs,
        # producing NaN logits and empty/<pad> outputs; use FP32 on T4 and BF16 on Ampere+.
        dtype, extra_load_kwargs = _resolve_load_config(precision, torch)
        device_map = {"": 0} if (use_cuda and precision != "int8_dynamic") else None

        # FunctionGemma uses the Gemma tokenizer; Transformers' Mistral regex
        # compatibility patch is not appropriate for its tokenizer.json.
        if adapter_path is None:
            is_finetuned = _is_finetuned_checkpoint(model_path)
            if is_finetuned:
                processor = AutoTokenizer.from_pretrained(model_path, fix_mistral_regex=False)
            else:
                processor = AutoProcessor.from_pretrained(model_path, fix_mistral_regex=False)
            model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=dtype, device_map=device_map, **extra_load_kwargs,
            )
            default_prompt = PT_BR_PROMPT if is_finetuned else DEVELOPER_PROMPT
        else:
            adapter_path = Path(adapter_path)
            if not (adapter_path / "adapter_config.json").is_file():
                raise FileNotFoundError(f"LoRA adapter not found at {adapter_path}.")
            from peft import PeftModel

            processor = AutoTokenizer.from_pretrained(adapter_path, fix_mistral_regex=False)
            model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=dtype, device_map=device_map, **extra_load_kwargs,
            )
            with skip_torchao_dispatch():
                model = PeftModel.from_pretrained(model, adapter_path)
            default_prompt = PT_BR_PROMPT

        if precision == "int8_dynamic":
            model = torch.ao.quantization.quantize_dynamic(
                model.to("cpu"), {torch.nn.Linear}, dtype=torch.qint8,
            )

        _configure_left_padding(processor)
        model.eval()
        tools = [get_json_schema(tool) for tool in lookup.registry.values()]
        return cls(
            processor,
            model,
            tools,
            prompt=default_prompt if prompt is None else prompt,
            logits_processor=logits_processor,
        )

    def _prepare_logits_processor(self, processor_override, prompt_len: int):
        active = self.logits_processor if processor_override is None else processor_override
        if active is None:
            return None
        from transformers import LogitsProcessorList

        if hasattr(active, "reset"):
            active.reset(prompt_length=prompt_len)
        if isinstance(active, LogitsProcessorList):
            for item in active:
                if hasattr(item, "reset"):
                    item.reset(prompt_length=prompt_len)
            return active
        if isinstance(active, (list, tuple)):
            for item in active:
                if hasattr(item, "reset"):
                    item.reset(prompt_length=prompt_len)
            return LogitsProcessorList(list(active))
        return LogitsProcessorList([active])

    def generate_tool_call(self, question: str, *, logits_processor=None) -> str:
        return self.generate_tool_calls([question], logits_processor=logits_processor)[0]

    def generate_tool_calls(
        self,
        questions: Sequence[str],
        *,
        logits_processor=None,
        max_new_tokens: int = 128,
    ) -> list[str]:
        """Generate one continuation per question, in the original order.

        Groups prompts by exact unpadded token length before calling ``generate`` so
        no left-padding tokens are passed into Gemma 3's sliding-window attention,
        and disables KV caching when a prompt reaches ``sliding_window``.
        """
        if not questions:
            return []

        import torch

        _configure_left_padding(self.processor)
        conversations = [
            [
                {"role": "developer", "content": self.prompt},
                {"role": "user", "content": question},
            ]
            for question in questions
        ]
        encoded = self.processor.apply_chat_template(
            conversations,
            tools=self.tools,
            add_generation_prompt=True,
            tokenize=True,
            padding=False,
            return_dict=True,
        )
        all_input_ids = encoded["input_ids"]
        if all_input_ids and isinstance(all_input_ids[0], int):
            all_input_ids = [all_input_ids]

        groups: dict[int, list[int]] = defaultdict(list)
        for index, token_ids in enumerate(all_input_ids):
            groups[len(token_ids)].append(index)

        pad_token_id = _pad_token_id(self.processor)
        sliding_window = getattr(getattr(self.model, "config", None), "sliding_window", None)
        outputs = [""] * len(questions)

        with torch.inference_mode():
            for prompt_len, indices in groups.items():
                input_ids = torch.tensor(
                    [all_input_ids[i] for i in indices],
                    dtype=torch.long,
                    device=self.model.device,
                )
                attention_mask = torch.ones_like(input_ids)
                generate_kwargs = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "max_new_tokens": max_new_tokens,
                    "do_sample": False,
                    "top_k": None,
                    "top_p": None,
                }
                if pad_token_id is not None:
                    generate_kwargs["pad_token_id"] = pad_token_id
                if sliding_window and prompt_len >= sliding_window:
                    generate_kwargs["use_cache"] = False
                prepared_lp = self._prepare_logits_processor(logits_processor, prompt_len)
                if prepared_lp is not None:
                    generate_kwargs["logits_processor"] = prepared_lp
                output_ids = self.model.generate(**generate_kwargs)
                continuations = output_ids[:, prompt_len:].tolist()
                if pad_token_id is not None:
                    for ids in continuations:
                        while ids and ids[-1] == pad_token_id:
                            ids.pop()
                decoded = self.processor.batch_decode(continuations, skip_special_tokens=False)
                for index, text in zip(indices, decoded):
                    outputs[index] = text
        return outputs

    def generate_with_metrics(
        self,
        question: str,
        *,
        logits_processor=None,
        max_new_tokens: int = 128,
    ) -> dict:
        """Generate a single response while recording TTFT, total latency, and token counts."""
        import torch

        _configure_left_padding(self.processor)
        conversation = [
            {"role": "developer", "content": self.prompt},
            {"role": "user", "content": question},
        ]
        encoded = self.processor.apply_chat_template(
            [conversation],
            tools=self.tools,
            add_generation_prompt=True,
            tokenize=True,
            padding=False,
            return_dict=True,
        )
        prompt_ids = encoded["input_ids"]
        if prompt_ids and isinstance(prompt_ids[0], list):
            prompt_ids = prompt_ids[0]
        prompt_len = len(prompt_ids)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.model.device)
        attention_mask = torch.ones_like(input_ids)
        pad_token_id = _pad_token_id(self.processor)
        sliding_window = getattr(getattr(self.model, "config", None), "sliding_window", None)

        use_cuda = torch.cuda.is_available() and getattr(self.model.device, "type", "") == "cuda"
        if use_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        streamer = _TTFTStreamer(start)

        generate_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "top_k": None,
            "top_p": None,
            "streamer": streamer,
        }
        if pad_token_id is not None:
            generate_kwargs["pad_token_id"] = pad_token_id
        if sliding_window and prompt_len >= sliding_window:
            generate_kwargs["use_cache"] = False
        prepared_lp = self._prepare_logits_processor(logits_processor, prompt_len)
        if prepared_lp is not None:
            generate_kwargs["logits_processor"] = prepared_lp

        with torch.inference_mode():
            output_ids = self.model.generate(**generate_kwargs)
        if use_cuda:
            torch.cuda.synchronize()
        end = time.perf_counter()

        continuation = output_ids[0, prompt_len:].tolist()
        if pad_token_id is not None:
            while continuation and continuation[-1] == pad_token_id:
                continuation.pop()
        text = self.processor.batch_decode([continuation], skip_special_tokens=False)[0]

        first_token = streamer.first_token_time or end
        ttft_s = max(0.0, first_token - start)
        total_s = max(1e-9, end - start)
        decode_s = max(0.0, end - first_token)
        gen_tokens = len(continuation)
        decode_tokens = max(0, gen_tokens - 1)
        return {
            "raw_output": text,
            "prompt_tokens": prompt_len,
            "generated_tokens": gen_tokens,
            "ttft_ms": round(ttft_s * 1000.0, 3),
            "total_latency_ms": round(total_s * 1000.0, 3),
            "decode_latency_ms": round(decode_s * 1000.0, 3),
            "tokens_per_sec": round(gen_tokens / total_s, 3) if gen_tokens else 0.0,
            "decode_tokens_per_sec": (
                round(decode_tokens / decode_s, 3) if decode_tokens and decode_s > 0 else 0.0
            ),
        }

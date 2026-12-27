"""FunctionGemma loading and generation; heavy dependencies are imported lazily."""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from .peft_compat import skip_torchao_dispatch
from .tools import LookupTools

DEVELOPER_PROMPT = (
    "You are an NFS-e function-calling assistant. Choose the tool that matches the "
    "scope of the question. If the user asks about one named city or municipality, "
    "ALWAYS call get_municipality_info with its name and two-letter state abbreviation; "
    "do not call get_state_statistics for a single-city question. Use get_state_statistics "
    "ONLY for state-wide totals, counts, or adoption percentages. Use list_municipalities "
    "ONLY when asked to list cities in a state filtered by issuer status. For example, "
    "'Franca, SP uses the national NFS-e issuer?' is a single-city lookup: call "
    "get_municipality_info with municipio='Franca' and uf='SP'."
)


PT_BR_PROMPT = (
    "Você é um assistente brasileiro que seleciona ferramentas para consultas sobre a NFS-e. "
    "Responda usando somente a chamada de ferramenta apropriada, sem inventar dados. "
    "Para uma cidade específica, use get_municipality_info com o município e a UF. "
    "Para totais ou percentuais de um estado, use get_state_statistics. "
    "Para pedir uma lista de cidades filtrada pela adesão, use list_municipalities; "
    "emissor_nacional deve ser 'sim' ou 'nao'. Interprete perguntas em português do Brasil."
)


def _select_inference_dtype(torch_module):
    """Use BF16 on Ampere+ CUDA GPUs and FP32 elsewhere; Gemma 3 overflows in FP16."""
    if torch_module.cuda.is_available() and torch_module.cuda.get_device_capability()[0] >= 8:
        return torch_module.bfloat16
    return torch_module.float32


def _configure_left_padding(processor) -> None:
    """Configure decoder-only left padding directly on the underlying tokenizer."""
    tokenizer = getattr(processor, "tokenizer", processor)
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"


def _pad_token_id(processor):
    tokenizer = getattr(processor, "tokenizer", processor)
    return getattr(tokenizer, "pad_token_id", getattr(processor, "pad_token_id", None))


class FunctionGemma:
    def __init__(self, processor, model, tools: list[dict], prompt: str = DEVELOPER_PROMPT):
        _configure_left_padding(processor)
        self.processor = processor
        self.model = model
        self.tools = tools
        self.prompt = prompt

    @classmethod
    def from_pretrained(
        cls, model_path: str | Path, lookup: LookupTools, *, adapter_path: str | Path | None = None,
    ):
        model_path = Path(model_path)
        if not model_path.is_dir():
            raise FileNotFoundError(
                f"Checkpoint not found at {model_path}. Set FUNCTIONGEMMA_MODEL_PATH to the local checkpoint."
            )
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor
        from transformers.utils import get_json_schema

        use_cuda = torch.cuda.is_available()
        # Gemma 3 / FunctionGemma activations overflow in FP16 on Turing (T4) GPUs,
        # producing NaN logits and empty/<pad> outputs; use FP32 on T4 and BF16 on Ampere+.
        dtype = _select_inference_dtype(torch)
        device_map = {"": 0} if use_cuda else None

        # FunctionGemma uses the Gemma tokenizer; Transformers' Mistral regex
        # compatibility patch is not appropriate for its tokenizer.json.
        if adapter_path is None:
            processor = AutoProcessor.from_pretrained(model_path, fix_mistral_regex=False)
            model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=dtype, device_map=device_map,
            )
            prompt = DEVELOPER_PROMPT
        else:
            adapter_path = Path(adapter_path)
            if not (adapter_path / "adapter_config.json").is_file():
                raise FileNotFoundError(f"LoRA adapter not found at {adapter_path}.")
            from peft import PeftModel
            from transformers import AutoTokenizer

            processor = AutoTokenizer.from_pretrained(adapter_path, fix_mistral_regex=False)
            model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=dtype, device_map=device_map,
            )
            with skip_torchao_dispatch():
                model = PeftModel.from_pretrained(model, adapter_path)
            prompt = PT_BR_PROMPT
        _configure_left_padding(processor)
        model.eval()
        tools = [get_json_schema(tool) for tool in lookup.registry.values()]
        return cls(processor, model, tools, prompt=prompt)

    def generate_tool_call(self, question: str) -> str:
        return self.generate_tool_calls([question])[0]

    def generate_tool_calls(self, questions: Sequence[str]) -> list[str]:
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
                    "max_new_tokens": 128,
                    "do_sample": False,
                    "top_k": None,
                    "top_p": None,
                }
                if pad_token_id is not None:
                    generate_kwargs["pad_token_id"] = pad_token_id
                if sliding_window and prompt_len >= sliding_window:
                    generate_kwargs["use_cache"] = False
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

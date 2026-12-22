"""FunctionGemma loading and generation; heavy dependencies are imported lazily."""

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


class FunctionGemma:
    def __init__(self, processor, model, tools: list[dict], prompt: str = DEVELOPER_PROMPT):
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
        from transformers import AutoModelForCausalLM, AutoProcessor
        from transformers.utils import get_json_schema

        # FunctionGemma uses the Gemma tokenizer; Transformers' Mistral regex
        # compatibility patch is not appropriate for its tokenizer.json.
        if adapter_path is None:
            processor = AutoProcessor.from_pretrained(model_path, fix_mistral_regex=False)
            model = AutoModelForCausalLM.from_pretrained(model_path, dtype="auto", device_map="auto")
            prompt = DEVELOPER_PROMPT
        else:
            adapter_path = Path(adapter_path)
            if not (adapter_path / "adapter_config.json").is_file():
                raise FileNotFoundError(f"LoRA adapter not found at {adapter_path}.")
            import torch
            from peft import PeftModel
            from transformers import AutoTokenizer

            processor = AutoTokenizer.from_pretrained(adapter_path, fix_mistral_regex=False)
            # FunctionGemma fits on a single T4, which supports FP16 but not native BF16.
            use_cuda = torch.cuda.is_available()
            model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=torch.float16 if use_cuda else torch.float32,
                device_map={"": 0} if use_cuda else None,
            )
            with skip_torchao_dispatch():
                model = PeftModel.from_pretrained(model, adapter_path)
            prompt = PT_BR_PROMPT
        model.eval()
        tools = [get_json_schema(tool) for tool in lookup.registry.values()]
        return cls(processor, model, tools, prompt=prompt)

    def generate_tool_call(self, question: str) -> str:
        return self.generate_tool_calls([question])[0]

    def generate_tool_calls(self, questions: Sequence[str]) -> list[str]:
        """Generate one continuation per question, in the original order."""
        if not questions:
            return []

        import torch

        conversations = [
            [
                {"role": "developer", "content": self.prompt},
                {"role": "user", "content": question},
            ]
            for question in questions
        ]
        inputs = self.processor.apply_chat_template(
            conversations,
            tools=self.tools,
            add_generation_prompt=True,
            tokenize=True,
            padding=True,
            tokenizer_kwargs={"padding_side": "left"},
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=128, do_sample=False, top_k=None, top_p=None,
            )
        # Generation begins after the full padded prompt width, not after each
        # row's unpadded token count. Drop extra padding after shorter replies.
        continuations = output_ids[:, inputs["input_ids"].shape[-1]:].tolist()
        for ids in continuations:
            while ids and ids[-1] == self.processor.pad_token_id:
                ids.pop()
        return self.processor.batch_decode(continuations, skip_special_tokens=False)

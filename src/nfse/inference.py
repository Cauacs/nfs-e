"""FunctionGemma loading and generation; heavy dependencies are imported lazily."""

from pathlib import Path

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


class FunctionGemma:
    def __init__(self, processor, model, tools: list[dict], prompt: str = DEVELOPER_PROMPT):
        self.processor = processor
        self.model = model
        self.tools = tools
        self.prompt = prompt

    @classmethod
    def from_pretrained(cls, model_path: str | Path, lookup: LookupTools):
        model_path = Path(model_path)
        if not model_path.is_dir():
            raise FileNotFoundError(
                f"Checkpoint not found at {model_path}. Set FUNCTIONGEMMA_MODEL_PATH to the local checkpoint."
            )
        from transformers import AutoModelForCausalLM, AutoProcessor
        from transformers.utils import get_json_schema

        processor = AutoProcessor.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype="auto", device_map="auto")
        model.eval()
        tools = [get_json_schema(tool) for tool in lookup.registry.values()]
        return cls(processor, model, tools)

    def generate_tool_call(self, question: str) -> str:
        import torch

        messages = [
            {"role": "developer", "content": self.prompt},
            {"role": "user", "content": question},
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tools=self.tools,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=128, do_sample=False, top_k=None, top_p=None,
            )
        continuation = output_ids[0, inputs["input_ids"].shape[-1]:]
        return self.processor.decode(continuation, skip_special_tokens=False)

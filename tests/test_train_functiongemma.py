"""Regression tests using the local FunctionGemma tokenizer (no model weights loaded)."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "resources/functiongemma-270m-it"


class NotebookLauncherTests(unittest.TestCase):
    def test_dual_t4_uses_ddp_and_fallback_exposes_one_gpu(self):
        notebook = json.loads((ROOT / "nfs-e-gemmafunction-finetunning.ipynb").read_text())
        sources = ["".join(cell["source"]) for cell in notebook["cells"]]
        config = next(source for source in sources if source.startswith("# Notebook configuration"))
        cell = next(source for source in sources if "torch.distributed.run" in source)
        launcher = cell[cell.index("if RUN_FINE_TUNING:"):]
        for count, use_two_gpus, expected_ddp in ((2, True, True), (1, True, False), (2, False, False)):
            with self.subTest(count=count, use_two_gpus=use_two_gpus):
                fake_torch = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: count))
                context = dict(sys=sys, Path=Path, TRAIN_SCRIPT=Path("trainer.py"),
                               MODEL_PATH=Path("model"), CSV_PATH=Path("data.csv"))
                with patch.dict(sys.modules, {"torch": fake_torch}), \
                     patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "3,5"}), \
                     patch("subprocess.run") as run:
                    exec(config, context)
                    context["USE_TWO_GPUS"] = use_two_gpus
                    exec(launcher, context)
                command = run.call_args.args[0]
                self.assertEqual("torch.distributed.run" in command, expected_ddp)
                self.assertEqual("--nproc-per-node=2" in command, expected_ddp)
                self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"],
                                 "3,5" if expected_ddp else "3")

    def test_notebook_defaults_prepare_full_kaggle_run(self):
        notebook = json.loads((ROOT / "nfs-e-gemmafunction-finetunning.ipynb").read_text())
        sources = ["".join(cell["source"]) for cell in notebook["cells"]]
        config = next(source for source in sources if source.startswith("# Notebook configuration"))
        context = dict(Path=Path)
        exec(config, context)
        self.assertTrue(context["RUN_FINE_TUNING"])
        self.assertTrue(context["RUN_ADAPTER_EVALUATION"])
        self.assertTrue(context["COMPARE_MATCHED_BASE"])
        self.assertTrue(context["RUN_CHALLENGE_EVALUATION"])
        self.assertFalse(context["SMOKE_TEST"])
        self.assertEqual(context["TRAIN_EPOCHS"], 2)
        self.assertEqual(context["ADAPTER_PATH"], context["TRAIN_OUTPUT_DIR"])
        self.assertEqual(context["RESULTS_ARCHIVE_PATH"].name, "nfse-evaluation-results.zip")
        metadata = json.loads((ROOT / "kernel-metadata.json").read_text())
        self.assertEqual(metadata["machine_shape"], "NvidiaTeslaT4")


@unittest.skipUnless(
    (CHECKPOINT / "tokenizer.json").is_file()
    and importlib.util.find_spec("transformers")
    and importlib.util.find_spec("torch"),
    "requires torch, Transformers, and the local FunctionGemma tokenizer",
)
class ToolCallDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        from transformers.utils import get_json_schema

        spec = importlib.util.spec_from_file_location(
            "train_functiongemma", ROOT / "scripts/train_functiongemma.py"
        )
        cls.train = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.train)
        cls.tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, fix_mistral_regex=False)
        cls.tools = [get_json_schema(fn) for fn in cls.train.LookupTools(None).registry.values()]
        cls.rows = [{
            "question": "São Paulo, SP emite NFS-e?",
            "expected": {
                "function": "get_municipality_info",
                "arguments": {"municipio": "São Paulo", "uf": "SP"},
            },
        }]

    def test_masks_exact_inference_prompt_and_preserves_call(self):
        tokenizer = self.tokenizer
        item = self.train.ToolCallDataset(self.rows, tokenizer, self.tools, 1024)[0]
        prompt = [
            {"role": "developer", "content": self.train.PT_BR_PROMPT},
            {"role": "user", "content": self.rows[0]["question"]},
        ]
        prompt_ids = tokenizer.apply_chat_template(
            prompt, tools=self.tools, add_generation_prompt=True, return_dict=True,
        )["input_ids"]
        boundary = len(prompt_ids)
        target_ids = item["input_ids"][boundary:]
        self.assertEqual(item["input_ids"][:boundary], prompt_ids)
        self.assertEqual(item["labels"], [-100] * boundary + target_ids)
        full_messages = prompt + [{"role": "assistant", "tool_calls": [{
            "type": "function",
            "function": {"name": "get_municipality_info", "arguments": {"municipio": "São Paulo", "uf": "SP"}},
        }]}]
        self.assertEqual(item["input_ids"], tokenizer.apply_chat_template(
            full_messages, tools=self.tools, return_dict=True,
        )["input_ids"])
        self.assertEqual(tokenizer.decode(target_ids),
                         "<start_function_call>call:get_municipality_info"
                         "{municipio:<escape>São Paulo<escape>,uf:<escape>SP<escape>}"
                         "<end_function_call><start_function_response>")

    def test_rejects_overlength_example_instead_of_truncating_call(self):
        with self.assertRaisesRegex(ValueError, r"Example 1 is longer than --max-length=8"):
            self.train.ToolCallDataset(self.rows, self.tokenizer, self.tools, 8)

    def test_patch_chat_template_is_idempotent_and_persists_on_save(self):
        from transformers import AutoTokenizer

        fresh = AutoTokenizer.from_pretrained(CHECKPOINT, fix_mistral_regex=False)
        self.assertTrue(self.train.patch_functiongemma_chat_template(fresh))
        self.assertFalse(self.train.patch_functiongemma_chat_template(fresh))

        with tempfile.TemporaryDirectory() as tmpdir:
            fresh.save_pretrained(tmpdir)
            reloaded = AutoTokenizer.from_pretrained(tmpdir, fix_mistral_regex=False)

        self.assertFalse(self.train.patch_functiongemma_chat_template(reloaded))
        for args, expected_args in (({"municipio": "São Paulo", "uf": "SP"},
                                     "municipio:<escape>São Paulo<escape>,uf:<escape>SP<escape>"),
                                    (None, "")):
            function = {"name": "get_municipality_info"}
            if args is not None:
                function["arguments"] = args
            messages = [
                {"role": "developer", "content": self.train.PT_BR_PROMPT},
                {"role": "user", "content": "São Paulo, SP emite NFS-e?"},
                {"role": "assistant", "tool_calls": [{"type": "function", "function": function}]},
            ]
            prompt = reloaded.apply_chat_template(
                messages[:2], tools=self.tools, add_generation_prompt=True, tokenize=False,
            )
            full_text = reloaded.apply_chat_template(
                messages, tools=self.tools, add_generation_prompt=False, tokenize=False,
            )
            self.assertEqual(
                full_text.removeprefix(prompt),
                f"<start_function_call>call:get_municipality_info{{{expected_args}}}"
                "<end_function_call><start_function_response>",
            )

    def test_rejects_duplicated_closing_tag_if_unpatched(self):
        class BrokenTokenizer:
            chat_template = None

            def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, tokenize=False):
                if add_generation_prompt:
                    return "<bos><start_of_turn>model\n"
                return (
                    "<bos><start_of_turn>model\n"
                    "<start_function_call>call:get_municipality_info"
                    "{municipio:<escape>São Paulo<escape>,uf:<escape>SP<escape>}"
                    "}<end_function_call>}<end_function_call><start_function_response>"
                )

        with self.assertRaisesRegex(ValueError, r"unexpected rendered tool-call target"):
            self.train.ToolCallDataset(self.rows, BrokenTokenizer(), self.tools, 1024)

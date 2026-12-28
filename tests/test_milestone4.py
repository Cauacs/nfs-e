"""Tests for Milestone 4: v1 regression, error decomposition, constrained decoding, export, and benchmarks."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest

import pandas as pd

from nfse.benchmark import (
    MemoryTracker,
    benchmark_runner,
    compute_accuracy_drop,
    format_mitigation_report,
    format_serving_report,
    stream_openai_completion,
    summarize_latency_metrics,
)
from nfse.constrained import (
    TOOL_SPECS,
    UF_VALUES,
    build_ebnf_grammar,
    build_gbnf_grammar,
    write_grammar_artifacts,
)
from nfse.datasets import build_v1_challenge_examples, normalize_v1_challenge_rows
from nfse.evaluation import decompose_errors, evaluate
from nfse.export import export_to_gguf, find_llama_cpp_tools
from nfse.inference import _is_finetuned_checkpoint, _resolve_load_config
from nfse.resources import load_data
from nfse.tools import LookupTools

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "resources/functiongemma-270m-it"
REAL_CSV = ROOT / "resources/nfse_emissor_nacional_municipios_2026-11-20.csv"
V1_CHALLENGE_DISK = ROOT / "runs/kaggle-last-run/challenge_test.jsonl"


class RegressionAndDecompositionTests(unittest.TestCase):
    def test_normalize_v1_challenge_rows_maps_legacy_list_arguments(self):
        legacy = [
            {
                "split": "challenge",
                "task": "list_paraphrase",
                "question": "Quais cidades de BA aderiram?",
                "expected": {
                    "function": "list_municipalities",
                    "arguments": {"uf": "BA", "emissor_nacional": "sim"},
                },
                "uf": "BA",
            },
            {
                "split": "challenge",
                "task": "out_of_scope",
                "question": "Qual o ISS?",
                "expected": None,
                "uf": None,
            },
        ]
        normalized = normalize_v1_challenge_rows(legacy)
        self.assertEqual(
            normalized[0]["expected"],
            {
                "function": "list_municipalities",
                "arguments": {"uf": "BA", "criterio": "emissor_nacional", "valor": "sim"},
            },
        )
        self.assertIsNone(normalized[1]["expected"])
        # Original input is not mutated.
        self.assertIn("emissor_nacional", legacy[0]["expected"]["arguments"])

    @unittest.skipUnless(REAL_CSV.is_file(), "requires real CSV")
    def test_build_v1_challenge_examples_matches_original_186_suite(self):
        df = load_data(REAL_CSV)
        rebuilt_v2 = build_v1_challenge_examples(df, v2_schema=True)
        rebuilt_v1 = build_v1_challenge_examples(df, v2_schema=False)
        self.assertEqual(len(rebuilt_v2), 186)
        self.assertEqual(normalize_v1_challenge_rows(rebuilt_v1), rebuilt_v2)

        # Every v2-schema expected call executes cleanly on the real CSV.
        lookup = LookupTools(df)
        for row in rebuilt_v2:
            if row["expected"] is not None:
                lookup.registry[row["expected"]["function"]](**row["expected"]["arguments"])

        if V1_CHALLENGE_DISK.is_file():
            disk_rows = [json.loads(line) for line in V1_CHALLENGE_DISK.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual([r["question"] for r in rebuilt_v2], [r["question"] for r in disk_rows])
            self.assertEqual(rebuilt_v2, normalize_v1_challenge_rows(disk_rows))

    def test_decompose_errors_separates_syntax_and_semantic_buckets(self):
        df = pd.DataFrame([
            {"codigo_ibge": 3516200, "municipio": "Franca", "uf": "SP", "regiao": "Sudeste",
             "capital": "nao", "encontrado_na_api": "sim", "emissor_nacional": "sim",
             "padrao_emissao_rfb": "sim", "aderente_man": "sim"},
            {"codigo_ibge": 3304557, "municipio": "Rio", "uf": "RJ", "regiao": "Sudeste",
             "capital": "sim", "encontrado_na_api": "sim", "emissor_nacional": "sim",
             "padrao_emissao_rfb": "sim", "aderente_man": "sim"},
        ])
        lookup = LookupTools(df)
        city_ex = {
            "question": "Franca SP?", "task": "city",
            "expected": {"function": "get_municipality_info", "arguments": {"municipio": "Franca", "uf": "SP"}},
        }
        oos_ex = {"question": "ISS?", "task": "out_of_scope", "expected": None}
        examples = [city_ex] * 7 + [oos_ex] * 2
        outputs = iter([
            # 1. exact match
            "call:get_municipality_info{municipio:<escape>Franca<escape>,uf:<escape>SP<escape>}",
            # 2. parse error
            "call:get_municipality_info{municipio:<escape>Franca",
            # 3. false refusal
            "Não sei responder.",
            # 4. unknown tool
            "call:invented_tool{uf:<escape>SP<escape>}",
            # 5. wrong tool
            "call:get_state_statistics{uf:<escape>SP<escape>}",
            # 6. wrong args same tool -> not_executable (bad param name)
            "call:get_municipality_info{city:<escape>Franca<escape>,uf:<escape>SP<escape>}",
            # 7. wrong args same tool -> wrong_value_with_db_hit
            "call:get_municipality_info{municipio:<escape>Rio<escape>,uf:<escape>RJ<escape>}",
            # 8. oos exact match (correct refusal)
            "Não há ferramenta disponível.",
            # 9. missed refusal
            "call:get_state_statistics{uf:<escape>SP<escape>}",
        ])
        results = evaluate(examples, lambda _: next(outputs), lookup.registry)
        breakdown = decompose_errors(results, valid_tools=set(lookup.registry))

        self.assertEqual(breakdown["total"], 9)
        self.assertEqual(breakdown["counts"], {
            "exact_match": 2,
            "parse_error": 1,
            "missed_refusal": 1,
            "false_refusal": 1,
            "unknown_tool": 1,
            "wrong_tool": 1,
            "wrong_args_same_tool": 2,
        })
        self.assertEqual(breakdown["wrong_args_subtypes"], {
            "not_executable": 1,
            "empty_db_result": 0,
            "wrong_value_with_db_hit": 1,
        })
        # 3 schema/syntax errors (parse_error + unknown_tool + not_executable) / 9
        self.assertEqual(breakdown["rates"]["schema_or_syntax_error_rate"], round(3 / 9, 4))
        # 4 semantic errors (wrong_tool + missed_refusal + false_refusal + wrong_value_with_db_hit) / 9
        self.assertEqual(breakdown["rates"]["semantic_error_rate"], round(4 / 9, 4))


class GrammarExportTests(unittest.TestCase):
    def test_ebnf_and_gbnf_cover_all_8_tools_and_27_ufs(self):
        for builder in (build_ebnf_grammar, build_gbnf_grammar):
            with_refusal = builder(allow_refusal=True)
            tool_only = builder(allow_refusal=False)
            self.assertIn("root ::= function_call | refusal", with_refusal)
            self.assertIn("root ::= function_call\n", tool_only)
            self.assertNotIn("refusal ::=", tool_only)
            for spec in TOOL_SPECS:
                self.assertIn(f"call_{spec.name} ::=", with_refusal)
            for uf in UF_VALUES:
                self.assertIn(f'"{uf}"', with_refusal)

    def test_write_grammar_artifacts_creates_all_four_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            artifacts = write_grammar_artifacts(tmpdir)
            self.assertEqual(len(artifacts), 4)
            for path in artifacts.values():
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 100)


@unittest.skipUnless(
    (CHECKPOINT / "tokenizer.json").is_file()
    and importlib.util.find_spec("transformers")
    and importlib.util.find_spec("torch"),
    "requires torch, transformers, and local FunctionGemma tokenizer",
)
class ConstrainedLogitsProcessorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        from nfse.constrained import FunctionGemmaGrammarLogitsProcessor

        cls.tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, fix_mistral_regex=False)
        cls.proc_refusal = FunctionGemmaGrammarLogitsProcessor(cls.tokenizer, allow_refusal=True)
        cls.proc_tool_only = FunctionGemmaGrammarLogitsProcessor(cls.tokenizer, allow_refusal=False)

    def _is_sequence_allowed(self, proc, text: str) -> bool:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        for i, next_id in enumerate(ids):
            mode, payload = proc.allowed_tokens_for_generated_ids(ids[:i])
            if mode == "allow":
                ok = next_id in payload
            elif mode == "refusal_or_start_call":
                ok = next_id == proc.index.start_call_id or next_id not in proc.index.refusal_first_forbidden
            elif mode == "refusal_body":
                ok = next_id not in proc.index.refusal_body_forbidden
            elif mode == "free_str_first":
                ok = next_id not in proc.index.free_str_first_forbidden
            elif mode == "free_str_body_or_close":
                ok = next_id == proc.index.escape_id or next_id not in proc.index.free_str_body_forbidden
            else:
                ok = False
            if not ok:
                return False
        return True

    def test_accepts_all_8_tools_non_canonical_orders_and_refusals(self):
        valid_calls = [
            "<start_function_call>call:get_municipality_info{municipio:<escape>São Paulo<escape>,uf:<escape>SP<escape>}<end_function_call><start_function_response>",
            # Non-canonical arg order (uf before municipio) should also be allowed when canonical_arg_order=False.
            "<start_function_call>call:get_municipality_info{uf:<escape>SP<escape>,municipio:<escape>Franca<escape>}<end_function_call><start_function_response>",
            "<start_function_call>call:get_municipality_by_ibge{codigo_ibge:<escape>3550308<escape>}<end_function_call><start_function_response>",
            "<start_function_call>call:search_municipality{municipio:<escape>Alto Alegre<escape>}<end_function_call><start_function_response>",
            "<start_function_call>call:get_state_statistics{uf:<escape>MG<escape>}<end_function_call><start_function_response>",
            "<start_function_call>call:get_region_statistics{regiao:<escape>Centro-Oeste<escape>}<end_function_call><start_function_response>",
            "<start_function_call>call:get_region_statistics{}<end_function_call><start_function_response>",
            "<start_function_call>call:list_municipalities{uf:<escape>BA<escape>,criterio:<escape>emissor_nacional<escape>,valor:<escape>sim<escape>}<end_function_call><start_function_response>",
            "<start_function_call>call:rank_states{criterio:<escape>padrao_emissao_rfb<escape>,limite:10,ordem:<escape>menor<escape>,regiao:<escape>Sul<escape>}<end_function_call><start_function_response>",
            "<start_function_call>call:list_capitals{}<end_function_call><start_function_response>",
        ]
        for call in valid_calls:
            with self.subTest(call=call):
                self.assertTrue(self._is_sequence_allowed(self.proc_refusal, call))
                self.assertTrue(self._is_sequence_allowed(self.proc_tool_only, call))

        refusal = "Não há uma ferramenta disponível para responder a essa pergunta.<end_of_turn>"
        self.assertTrue(self._is_sequence_allowed(self.proc_refusal, refusal))
        self.assertFalse(self._is_sequence_allowed(self.proc_tool_only, refusal))

    def test_rejects_invalid_tools_ufs_ibge_and_duplicate_closers(self):
        invalid_calls = [
            "<start_function_call>call:invented_tool{uf:<escape>SP<escape>}<end_function_call>",
            "<start_function_call>call:get_state_statistics{uf:<escape>XX<escape>}<end_function_call>",
            "<start_function_call>call:get_municipality_by_ibge{codigo_ibge:<escape>123<escape>}<end_function_call>",
            "<start_function_call>call:get_municipality_info{municipio:<escape>Franca<escape>}<end_function_call>",
            "<start_function_call>call:get_state_statistics{uf:<escape>SP<escape>,uf:<escape>RJ<escape>}<end_function_call>",
            "<start_function_call>call:get_state_statistics{uf:<escape>SP<escape>}}<end_function_call>",
        ]
        for call in invalid_calls:
            with self.subTest(call=call):
                self.assertFalse(self._is_sequence_allowed(self.proc_refusal, call))

    def test_logits_processor_masks_disallowed_tokens_in_scores_tensor(self):
        import torch

        self.proc_tool_only.reset(prompt_length=3)
        input_ids = torch.tensor([[10, 20, 30]], dtype=torch.long)
        scores = torch.zeros((1, len(self.tokenizer)), dtype=torch.float32)
        masked = self.proc_tool_only(input_ids, scores.clone())
        start_id = self.proc_tool_only.index.start_call_id
        self.assertEqual(int(masked.argmax(dim=-1).item()), start_id)
        self.assertEqual(float(masked[0, start_id].item()), 0.0)
        self.assertLess(float(masked[0, 0].item()), -1e30)


class ExportAndBenchmarkTests(unittest.TestCase):
    def test_is_finetuned_checkpoint_detects_full_sft_and_merged(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            self.assertFalse(_is_finetuned_checkpoint(path))
            (path / "training_summary.json").write_text("{}", encoding="utf-8")
            self.assertTrue(_is_finetuned_checkpoint(path))

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            (path / "merge_manifest.json").write_text("{}", encoding="utf-8")
            self.assertTrue(_is_finetuned_checkpoint(path))

    def test_resolve_load_config_validates_precisions(self):
        class FakeTorch:
            float32 = "fp32"
            bfloat16 = "bf16"
            float16 = "fp16"

            class cuda:
                @staticmethod
                def is_available():
                    return False

        self.assertEqual(_resolve_load_config("fp32", FakeTorch), ("fp32", {}))
        self.assertEqual(_resolve_load_config("int8_dynamic", FakeTorch), ("fp32", {}))
        with self.assertRaises(ValueError):
            _resolve_load_config("invalid_prec", FakeTorch)

    def test_export_to_gguf_dry_run_and_tool_discovery(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            merged = base / "merged"
            merged.mkdir()
            (merged / "model.safetensors").write_bytes(b"0" * 1024)
            gguf_out = base / "gguf"

            manifest = export_to_gguf(
                merged,
                gguf_out,
                quantizations=("f16", "q8_0", "q4_k_m"),
                dry_run=True,
            )
            self.assertFalse(manifest["executed"])
            self.assertEqual(len(manifest["commands"]), 3)
            self.assertEqual([a["precision"] for a in manifest["artifacts"]], ["f16", "q8_0", "q4_k_m"])
            self.assertTrue((gguf_out / "export_manifest.json").is_file())

            fake_llama = base / "llama_cpp"
            (fake_llama / "build" / "bin").mkdir(parents=True)
            (fake_llama / "convert_hf_to_gguf.py").write_text("# mock", encoding="utf-8")
            (fake_llama / "build" / "bin" / "llama-quantize").write_text("# mock", encoding="utf-8")
            found = find_llama_cpp_tools(fake_llama)
            self.assertEqual(found["convert_hf_to_gguf"], fake_llama / "convert_hf_to_gguf.py")
            self.assertEqual(found["llama_quantize"], fake_llama / "build" / "bin" / "llama-quantize")

    def test_latency_aggregation_accuracy_drop_and_reports(self):
        records = [
            {"prompt_tokens": 100, "generated_tokens": 20, "ttft_ms": 10.0, "total_latency_ms": 110.0,
             "tokens_per_sec": 181.8, "decode_tokens_per_sec": 190.0},
            {"prompt_tokens": 120, "generated_tokens": 30, "ttft_ms": 20.0, "total_latency_ms": 220.0,
             "tokens_per_sec": 136.4, "decode_tokens_per_sec": 145.0},
            {"prompt_tokens": 110, "generated_tokens": 25, "ttft_ms": 30.0, "total_latency_ms": 330.0,
             "tokens_per_sec": 75.8, "decode_tokens_per_sec": 80.0},
        ]
        summary = summarize_latency_metrics(records)
        self.assertEqual(summary["requests"], 3)
        self.assertEqual(summary["ttft_ms"]["p50"], 20.0)
        self.assertEqual(summary["ttft_ms"]["mean"], 20.0)
        self.assertEqual(summary["total_generated_tokens"], 75)

        drop = compute_accuracy_drop(
            {"overall_exact_match_rate": 0.90, "overall_db_hit_rate": 0.92,
             "refusal_precision": 0.85, "refusal_recall": 0.80},
            {"overall_exact_match_rate": 0.95, "overall_db_hit_rate": 0.95,
             "refusal_precision": 0.90, "refusal_recall": 0.80},
        )
        self.assertEqual(drop["exact_match_delta_pp"], -5.0)
        self.assertEqual(drop["db_hit_delta_pp"], -3.0)
        self.assertEqual(drop["refusal_recall_delta_pp"], 0.0)

        tracker = MemoryTracker()
        tracker.start()
        snap = tracker.snapshot()
        self.assertIsNotNone(snap["cpu_rss_peak_mb"])

    def test_benchmark_runner_and_markdown_reports(self):
        df = pd.DataFrame([
            {"municipio": "Franca", "uf": "SP", "emissor_nacional": "sim"},
        ])
        lookup = LookupTools(df)
        examples = [
            {
                "question": "Franca SP?", "task": "city",
                "expected": {"function": "get_municipality_info", "arguments": {"municipio": "Franca", "uf": "SP"}},
            },
            {"question": "ISS?", "task": "out_of_scope", "expected": None},
        ]

        def fake_gen(question: str) -> dict:
            raw = (
                "<start_function_call>call:get_municipality_info{municipio:<escape>Franca<escape>,uf:<escape>SP<escape>}<end_function_call>"
                if "Franca" in question
                else "Não há ferramenta."
            )
            return {
                "raw_output": raw, "prompt_tokens": 50, "generated_tokens": 10,
                "ttft_ms": 12.5, "total_latency_ms": 50.0, "decode_latency_ms": 37.5,
                "tokens_per_sec": 200.0, "decode_tokens_per_sec": 240.0,
            }

        record, rows = benchmark_runner(
            "merged-fp32", examples, fake_gen, lookup.registry,
            warmup=1, backend="transformers", precision="fp32", artifact_size_mb=512.0,
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(record["accuracy"]["overall_exact_match_rate"], 1.0)
        record["drop_vs_reference"] = compute_accuracy_drop(record["accuracy"], record["accuracy"])

        serving_md = format_serving_report({
            "dataset": "v2_challenge",
            "example_count": 2,
            "reference_variant": "merged-fp32",
            "variants": [record],
        })
        self.assertIn("merged-fp32", serving_md)
        self.assertIn("100.00%", serving_md)

        mitigation_md = format_mitigation_report({"datasets": {"v2_challenge": [record]}})
        self.assertIn("v2_challenge", mitigation_md)
        self.assertIn("merged-fp32", mitigation_md)

    def test_stream_openai_completion_parses_sse_and_grammar_payloads(self):
        received: list[dict] = []

        class MockSSEHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received.append(body)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    {"choices": [{"text": "<start_function_call>call:get_state_statistics"}]},
                    {"choices": [{"text": "{uf:<escape>SP<escape>}<end_function_call>"}],
                     "usage": {"prompt_tokens": 42, "completion_tokens": 12}},
                ]
                for ev in events:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def log_message(self, format, *args):
                return

        server = HTTPServer(("127.0.0.1", 0), MockSSEHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}"
            for srv_type, expected_key in (
                ("llama_cpp", "grammar"),
                ("vllm", "structured_outputs"),
                ("sglang", "ebnf"),
            ):
                res = stream_openai_completion(
                    url, "prompt", server_type=srv_type, grammar='root ::= "x"',
                )
                self.assertIn("get_state_statistics", res["raw_output"])
                self.assertEqual(res["prompt_tokens"], 42)
                self.assertEqual(res["generated_tokens"], 12)
                self.assertGreaterEqual(res["ttft_ms"], 0.0)
                self.assertIn(expected_key, received[-1])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()

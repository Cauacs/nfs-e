import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from nfse.datasets import build_examples, write_jsonl
from nfse.evaluation import evaluate, evaluate_batched, summarize
from nfse.inference import FunctionGemma, _configure_left_padding, _select_inference_dtype
from nfse.parsing import parse_tool_call
from nfse.resources import load_data, resolve_paths
from nfse.tools import LookupTools


class ParserTests(unittest.TestCase):
    def test_valid_calls(self):
        payload = 'call:get_municipality_info{municipio:<escape>Franca<escape>, uf:<escape>SP<escape>}'
        expected = {"function": "get_municipality_info", "arguments": {"municipio": "Franca", "uf": "SP"}}
        for text in (payload, f'<start_function_call>{payload}<end_function_call>',
                     f'<start_function_call> {payload}<start_function_response>',
                     f'{payload}<end_of_turn>'):
            with self.subTest(text=text):
                self.assertEqual(parse_tool_call(text), expected)
        self.assertIsNone(parse_tool_call('Não há ferramenta.<end_of_turn>'))

    def test_malformed_calls(self):
        for text in ('call:f{', 'call:f{x:bad}', '<start_function_call>broken',
                     'call:f{x:<escape>a<escape>,x:<escape>b<escape>}',
                     'call:f{x:<escape>a<escape>,}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_tool_call(text)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame([
            {"municipio": "Franca", "uf": "SP", "emissor_nacional": "sim"},
            {"municipio": "Campinas", "uf": "SP", "emissor_nacional": "nao"},
            {"municipio": "Outra", "uf": "SP", "emissor_nacional": None},
            {"municipio": "Rio", "uf": "RJ", "emissor_nacional": "sim"},
        ])
        self.lookup = LookupTools(self.df)

    def test_lookups(self):
        self.assertEqual(self.lookup.get_municipality_info(' franca ', ' sp ')[0]['municipio'], 'Franca')
        self.assertEqual(self.lookup.get_municipality_info('missing', 'SP'), [])
        self.assertEqual(self.lookup.list_municipalities('SP', ' SIM '), ['Franca'])
        self.assertEqual(self.lookup.get_state_statistics('SP'), {
            'uf': 'SP', 'total_municipalities': 3, 'adopted': 1,
            'not_adopted': 1, 'unknown': 1, 'adoption_rate': 33.33,
        })
        self.assertIn('error', self.lookup.get_state_statistics('XX'))
        self.assertEqual(set(self.lookup.registry), {
            'get_municipality_info', 'get_state_statistics', 'list_municipalities',
        })

    def test_deterministic_split_and_jsonl(self):
        test, validation, train, manifest = build_examples(self.df)
        self.assertEqual((test, validation, train, manifest), build_examples(self.df))
        self.assertTrue(test)
        partitions = [set(e['uf'] for e in rows) for rows in (test, validation, train)]
        self.assertFalse(partitions[0] & partitions[1])
        self.assertFalse(partitions[0] & partitions[2])
        self.assertFalse(partitions[1] & partitions[2])
        self.assertEqual(len(test) + len(validation) + len(train), 3 * len(self.df) + 4 * 2)
        self.assertEqual(partitions[0], set(manifest['test_states']))
        self.assertEqual(partitions[1], set(manifest['validation_states']))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.jsonl'
            write_jsonl(path, test)
            self.assertEqual([json.loads(line) for line in path.read_text().splitlines()], test)

    def test_empty_dataset(self):
        with self.assertRaises(ValueError):
            build_examples(self.df.iloc[:0])

    def test_evaluation(self):
        example = {'question': 'q', 'task': 'statistics', 'expected': {
            'function': 'get_state_statistics', 'arguments': {'uf': 'SP'},
        }}
        outputs = iter([
            'call:get_state_statistics{uf:<escape>SP<escape>}',
            'call:get_state_statistics{uf:<escape>RJ<escape>}',
            'plain text', 'call:broken{', 'call:unknown{}',
            'call:get_state_statistics{bad:<escape>SP<escape>}',
        ])
        results = evaluate([example] * 6, lambda _: next(outputs), self.lookup.registry)
        self.assertEqual([r['exact_match'] for r in results], [True, False, False, False, False, False])
        self.assertEqual([r['executable'] for r in results], [True, True, False, False, False, False])
        self.assertIsNotNone(results[3]['parse_error'])
        summary = summarize(results)
        self.assertEqual(summary['overall_count'], 6)
        self.assertEqual(summary['overall_exact_match_rate'], 0.1667)
        self.assertEqual(summarize([])['overall_count'], 0)

    def test_batched_evaluation_preserves_order_and_partial_batch(self):
        examples = [{'question': uf, 'task': 'statistics', 'expected': {
            'function': 'get_state_statistics', 'arguments': {'uf': uf},
        }} for uf in ('SP', 'RJ', 'PR')]

        def generate(uf):
            return f'call:get_state_statistics{{uf:<escape>{uf}<escape>}}'

        batches = []

        def generate_batch(questions):
            batches.append(questions)
            return [generate(uf) for uf in questions]

        results = evaluate_batched(iter(examples), generate_batch, self.lookup.registry, batch_size=2)
        self.assertEqual(batches, [['SP', 'RJ'], ['PR']])
        self.assertEqual(results, evaluate(examples, generate, self.lookup.registry))
        with self.assertRaisesRegex(ValueError, 'Expected 2 generations, received 0'):
            evaluate_batched(examples, lambda _: [], self.lookup.registry, batch_size=2)
        with self.assertRaisesRegex(ValueError, 'batch_size must be positive'):
            evaluate_batched(examples, generate_batch, self.lookup.registry, batch_size=0)

    def test_resource_overrides(self):
        with patch.dict('os.environ', {'NFSE_CSV_PATH': '~/data.csv', 'FUNCTIONGEMMA_MODEL_PATH': '~/model'}):
            csv, model = resolve_paths()
            self.assertEqual(csv, Path('~/data.csv').expanduser())
            self.assertEqual(model, Path('~/model').expanduser())
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_data(Path(directory) / 'missing.csv')


class InferenceTests(unittest.TestCase):
    def test_select_inference_dtype_avoids_fp16_on_t4(self):
        for available, capability, expected in (
            (False, (7, 5), 'fp32'),
            (True, (7, 5), 'fp32'),
            (True, (8, 0), 'bf16'),
        ):
            with self.subTest(available=available, capability=capability):
                fake_torch = SimpleNamespace(
                    float32='fp32',
                    bfloat16='bf16',
                    float16='fp16',
                    cuda=SimpleNamespace(
                        is_available=lambda a=available: a,
                        get_device_capability=lambda c=capability: c,
                    ),
                )
                self.assertEqual(_select_inference_dtype(fake_torch), expected)

    def test_configure_left_padding_sets_tokenizer_attribute(self):
        tok = SimpleNamespace(padding_side='right')
        _configure_left_padding(tok)
        self.assertEqual(tok.padding_side, 'left')

        wrapped_tok = SimpleNamespace(padding_side='right')
        processor = SimpleNamespace(tokenizer=wrapped_tok)
        _configure_left_padding(processor)
        self.assertEqual(wrapped_tok.padding_side, 'left')

    def test_generate_tool_calls_uses_left_padding_and_strips_pad_tokens(self):
        class FakeTensor:
            def __init__(self, rows):
                self.rows = rows
                self.shape = (len(rows), len(rows[0]))

            def __getitem__(self, key):
                _, col_slice = key
                return FakeTensor([row[col_slice] for row in self.rows])

            def tolist(self):
                return [list(row) for row in self.rows]

        class FakeBatch(dict):
            def to(self, device):
                self.device = device
                return self

        calls = {}

        class FakeProcessor:
            padding_side = 'right'
            pad_token_id = 0

            def apply_chat_template(self, conversations, **kwargs):
                calls['padding_side'] = self.padding_side
                calls['kwargs'] = kwargs
                return FakeBatch({'input_ids': FakeTensor([[0, 10, 11], [12, 13, 14]])})

            def batch_decode(self, sequences, skip_special_tokens=False):
                calls['decoded'] = sequences
                return [','.join(map(str, seq)) for seq in sequences]

        class FakeModel:
            device = 'cuda:0'

            def generate(self, **kwargs):
                return FakeTensor([[0, 10, 11, 5, 6, 0], [12, 13, 14, 7, 8, 9]])

        fake_torch = SimpleNamespace(inference_mode=lambda: nullcontext())
        runner = FunctionGemma(FakeProcessor(), FakeModel(), tools=[])
        with patch.dict(sys.modules, {'torch': fake_torch}):
            outputs = runner.generate_tool_calls(['q1', 'q2'])

        self.assertEqual(calls['padding_side'], 'left')
        self.assertNotIn('tokenizer_kwargs', calls['kwargs'])
        self.assertTrue(calls['kwargs']['padding'])
        self.assertEqual(calls['decoded'], [[5, 6], [7, 8, 9]])
        self.assertEqual(outputs, ['5,6', '7,8,9'])


if __name__ == '__main__':
    unittest.main()

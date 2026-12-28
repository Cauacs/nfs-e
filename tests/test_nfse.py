import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from nfse.datasets import (
    UF_TO_STATE_NAME,
    build_challenge_examples,
    build_examples,
    template_inventory,
    write_jsonl,
)
from nfse.evaluation import evaluate, evaluate_batched, summarize
from nfse.inference import FunctionGemma, PT_BR_PROMPT, _configure_left_padding, _select_inference_dtype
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
        self.assertEqual(
            parse_tool_call('<start_function_call>call:list_capitals{}<end_function_call>'),
            {"function": "list_capitals", "arguments": {}},
        )
        self.assertEqual(
            parse_tool_call(
                '<start_function_call>call:rank_states{'
                'criterio:<escape>padrao_emissao_rfb<escape>,limite:5,ordem:<escape>menor<escape>'
                '}<end_function_call>'
            ),
            {
                "function": "rank_states",
                "arguments": {"criterio": "padrao_emissao_rfb", "limite": 5, "ordem": "menor"},
            },
        )
        self.assertEqual(
            parse_tool_call('call:f{flag:true, off:false, neg:-2, ratio:1.5, text:<escape>5<escape>}'),
            {"function": "f", "arguments": {"flag": True, "off": False, "neg": -2, "ratio": 1.5, "text": "5"}},
        )

    def test_malformed_calls(self):
        for text in ('call:f{', 'call:f{x:bad}', '<start_function_call>broken',
                     'call:f{x:<escape>a<escape>,x:<escape>b<escape>}',
                     'call:f{x:<escape>a<escape>,}', 'call:f{x:5,}',
                     'call:f{x:trueish}', 'call:f{x:12abc}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_tool_call(text)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame([
            {
                "codigo_ibge": 3516200, "municipio": "Franca", "uf": "SP", "regiao": "Sudeste",
                "capital": "nao", "encontrado_na_api": "sim", "emissor_nacional": "sim",
                "ambiente_nacional": "sim", "padrao_emissao_rfb": "sim", "aderente_man": "nao",
                "permite_aproveitamento_creditos": "sim", "data_consulta": "2026-11-20",
            },
            {
                "codigo_ibge": 3509502, "municipio": "Campinas", "uf": "SP", "regiao": "Sudeste",
                "capital": "nao", "encontrado_na_api": "sim", "emissor_nacional": "nao",
                "ambiente_nacional": "sim", "padrao_emissao_rfb": "sim", "aderente_man": "sim",
                "permite_aproveitamento_creditos": "sim", "data_consulta": "2026-11-20",
            },
            {
                "codigo_ibge": 3550308, "municipio": "São Paulo", "uf": "SP", "regiao": "Sudeste",
                "capital": "sim", "encontrado_na_api": "nao", "emissor_nacional": None,
                "ambiente_nacional": None, "padrao_emissao_rfb": None, "aderente_man": None,
                "permite_aproveitamento_creditos": None, "data_consulta": "2026-11-20",
            },
            {
                "codigo_ibge": 3304557, "municipio": "Rio", "uf": "RJ", "regiao": "Sudeste",
                "capital": "sim", "encontrado_na_api": "sim", "emissor_nacional": "sim",
                "ambiente_nacional": "sim", "padrao_emissao_rfb": "nao", "aderente_man": "sim",
                "permite_aproveitamento_creditos": "sim", "data_consulta": "2026-11-20",
            },
        ])
        self.lookup = LookupTools(self.df)

    def test_lookups(self):
        franca = self.lookup.get_municipality_info(' franca ', ' sp ')
        self.assertEqual(len(franca), 1)
        self.assertEqual(franca[0]['municipio'], 'Franca')
        self.assertEqual(len(franca[0]), 12)
        self.assertEqual(franca[0]['codigo_ibge'], 3516200)
        self.assertEqual(franca[0]['padrao_emissao_rfb'], 'sim')
        self.assertEqual(franca[0]['aderente_man'], 'nao')
        # Missing CSV fields are sanitized to None rather than NaN.
        sp_capital = self.lookup.get_municipality_info('Sao Paulo', 'SP')[0]
        self.assertIsNone(sp_capital['emissor_nacional'])
        self.assertIsNone(sp_capital['padrao_emissao_rfb'])
        self.assertEqual(self.lookup.get_municipality_info('missing', 'SP'), [])

        self.assertEqual(self.lookup.list_municipalities('SP'), ['Franca'])
        self.assertEqual(self.lookup.list_municipalities('SP', 'emissor_nacional', ' SIM '), ['Franca'])
        self.assertEqual(self.lookup.list_municipalities('SP', 'padrao_emissao_rfb', 'sim'), ['Franca', 'Campinas'])
        self.assertEqual(self.lookup.list_municipalities('SP', 'aderente_man', 'sim'), ['Campinas'])
        self.assertEqual(self.lookup.list_municipalities('SP', 'encontrado_na_api', 'nao'), ['São Paulo'])
        self.assertEqual(self.lookup.list_municipalities('SP', 'invalid_col', 'sim'), [])
        self.assertEqual(self.lookup.list_municipalities('SP', 'emissor_nacional', 'maybe'), [])

        self.assertEqual(self.lookup.get_state_statistics('SP'), {
            'uf': 'SP', 'regiao': 'Sudeste', 'total_municipalities': 3,
            'adopted': 1, 'not_adopted': 1, 'unknown': 1, 'adoption_rate': 33.33,
            'padrao_emissao_rfb': {'sim': 2, 'nao': 0, 'unknown': 1, 'rate': 66.67},
            'aderente_man': {'sim': 1, 'nao': 1, 'unknown': 1, 'rate': 33.33},
        })
        self.assertIn('error', self.lookup.get_state_statistics('XX'))
        self.assertEqual(set(self.lookup.registry), {
            'get_municipality_info',
            'get_municipality_by_ibge',
            'search_municipality',
            'get_state_statistics',
            'get_region_statistics',
            'list_municipalities',
            'rank_states',
            'list_capitals',
        })

    def test_v2_ibge_search_region_ranking_and_capitals(self):
        df = pd.DataFrame([
            {
                "codigo_ibge": 4300604, "municipio": "Alvorada", "uf": "RS", "regiao": "Sul",
                "capital": "nao", "encontrado_na_api": "sim", "emissor_nacional": "sim",
                "ambiente_nacional": "sim", "padrao_emissao_rfb": "sim", "aderente_man": "sim",
                "permite_aproveitamento_creditos": "sim", "data_consulta": "2026-11-20",
            },
            {
                "codigo_ibge": 4314902, "municipio": "Porto Alegre", "uf": "RS", "regiao": "Sul",
                "capital": "sim", "encontrado_na_api": "sim", "emissor_nacional": "nao",
                "ambiente_nacional": "sim", "padrao_emissao_rfb": "sim", "aderente_man": "nao",
                "permite_aproveitamento_creditos": "sim", "data_consulta": "2026-11-20",
            },
            {
                "codigo_ibge": 1700707, "municipio": "Alvorada", "uf": "TO", "regiao": "Norte",
                "capital": "nao", "encontrado_na_api": "sim", "emissor_nacional": "nao",
                "ambiente_nacional": "sim", "padrao_emissao_rfb": "nao", "aderente_man": "nao",
                "permite_aproveitamento_creditos": "sim", "data_consulta": "2026-11-20",
            },
            {
                "codigo_ibge": 1721000, "municipio": "Palmas", "uf": "TO", "regiao": "Norte",
                "capital": "sim", "encontrado_na_api": "sim", "emissor_nacional": "nao",
                "ambiente_nacional": "sim", "padrao_emissao_rfb": "nao", "aderente_man": "sim",
                "permite_aproveitamento_creditos": "sim", "data_consulta": "2026-11-20",
            },
            {
                "codigo_ibge": 5300108, "municipio": "Brasília", "uf": "DF", "regiao": "Centro-Oeste",
                "capital": "sim", "encontrado_na_api": "sim", "emissor_nacional": "sim",
                "ambiente_nacional": "sim", "padrao_emissao_rfb": "nao", "aderente_man": "nao",
                "permite_aproveitamento_creditos": "sim", "data_consulta": "2026-11-20",
            },
        ])
        lookup = LookupTools(df)

        # IBGE lookup
        self.assertEqual(lookup.get_municipality_by_ibge(' 5300108 ')[0]['municipio'], 'Brasília')
        self.assertEqual(lookup.get_municipality_by_ibge(4314902)[0]['uf'], 'RS')
        self.assertEqual(lookup.get_municipality_by_ibge('9999999'), [])
        self.assertEqual(lookup.get_municipality_by_ibge(''), [])

        # Multi-state search without UF
        alvoradas = lookup.search_municipality(' alvorada ')
        self.assertEqual([r['uf'] for r in alvoradas], ['RS', 'TO'])
        self.assertEqual(lookup.search_municipality('Brasilia')[0]['uf'], 'DF')
        self.assertEqual(lookup.search_municipality('Inexistente'), [])

        # Regional and national statistics
        sul = lookup.get_region_statistics('sul')
        self.assertEqual(sul['regiao'], 'Sul')
        self.assertEqual(sul['states'], ['RS'])
        self.assertEqual(sul['total_states'], 1)
        self.assertEqual(sul['total_municipalities'], 2)
        self.assertEqual(sul['adoption_rate'], 50.0)
        self.assertEqual(sul['padrao_emissao_rfb']['rate'], 100.0)
        self.assertEqual(lookup.get_region_statistics('centro oeste')['regiao'], 'Centro-Oeste')
        brasil = lookup.get_region_statistics()
        self.assertEqual(brasil, lookup.get_region_statistics('Brasil'))
        self.assertEqual(brasil['total_states'], 3)
        self.assertEqual(brasil['total_municipalities'], 5)
        self.assertEqual(brasil['adopted'], 2)
        self.assertIn('error', lookup.get_region_statistics('Atlantida'))

        # State rankings
        top = lookup.rank_states(criterio='emissor_nacional', ordem='maior', limite=2)
        self.assertEqual([(r['rank'], r['uf'], r['rate']) for r in top], [(1, 'DF', 100.0), (2, 'RS', 50.0)])
        bottom = lookup.rank_states(criterio='emissor_nacional', ordem='menor', limite=2)
        self.assertEqual([(r['rank'], r['uf'], r['rate']) for r in bottom], [(1, 'TO', 0.0), (2, 'RS', 50.0)])
        rfb_top = lookup.rank_states(criterio='padrao_emissao_rfb', ordem='maior', limite=1)
        self.assertEqual(rfb_top[0]['uf'], 'RS')
        self.assertEqual(rfb_top[0]['rate'], 100.0)
        filtered = lookup.rank_states(criterio='emissor_nacional', ordem='maior', limite=5, regiao='Norte')
        self.assertEqual([r['uf'] for r in filtered], ['TO'])
        self.assertEqual(lookup.rank_states(limite=0), [])
        self.assertEqual(lookup.rank_states(criterio='invalid'), [])
        self.assertEqual(lookup.rank_states(ordem='invalid'), [])
        self.assertEqual(lookup.rank_states(regiao='Invalid'), [])

        # Capitals
        all_caps = lookup.list_capitals()
        self.assertEqual([r['uf'] for r in all_caps], ['DF', 'RS', 'TO'])
        self.assertEqual([r['uf'] for r in lookup.list_capitals(regiao='Centro-Oeste')], ['DF'])
        self.assertEqual(
            [r['uf'] for r in lookup.list_capitals(criterio='emissor_nacional', valor='sim')], ['DF']
        )
        self.assertEqual([r['uf'] for r in lookup.list_capitals(criterio='padrao_emissao_rfb')], ['RS'])
        self.assertEqual([r['uf'] for r in lookup.list_capitals(valor='nao')], ['RS', 'TO'])
        self.assertEqual(lookup.list_capitals(regiao='Invalid'), [])
        self.assertEqual(lookup.list_capitals(criterio='invalid'), [])

    def test_v2_tools_on_real_csv(self):
        csv_path = Path(__file__).resolve().parents[1] / 'resources/nfse_emissor_nacional_municipios_2026-11-20.csv'
        if not csv_path.is_file():
            self.skipTest('real CSV not present')
        lookup = LookupTools(load_data(csv_path))
        sp = lookup.get_municipality_by_ibge('3550308')
        self.assertEqual(len(sp), 1)
        self.assertEqual(len(sp[0]), 12)
        self.assertEqual(sp[0]['municipio'], 'São Paulo')
        self.assertEqual(len(lookup.search_municipality('Alto Alegre')), 3)
        brasil = lookup.get_region_statistics('Brasil')
        self.assertEqual(brasil['total_municipalities'], 5570)
        self.assertEqual(brasil['total_states'], 27)
        self.assertEqual(len(lookup.list_capitals()), 27)
        top3 = lookup.rank_states(criterio='emissor_nacional', ordem='maior', limite=3)
        self.assertEqual([r['uf'] for r in top3], ['DF', 'SC', 'MS'])

    def test_municipality_lookup_normalizes_accents_and_whitespace(self):
        df = pd.DataFrame([
            {"municipio": "São José dos Campos", "uf": "SP", "emissor_nacional": "sim"},
            {"municipio": "Ribeirão Preto", "uf": "SP", "emissor_nacional": "nao"},
            {"municipio": "Pará", "uf": "MG", "emissor_nacional": "sim"},
            {"municipio": "Para", "uf": "MG", "emissor_nacional": "nao"},
        ])
        lookup = LookupTools(df)
        for query in ('Sao Jose dos Campos', '  são   josé dos\tcampos ', 'SAO JOSE DOS CAMPOS',
                      'Sa\u0303o Jose\u0301 dos Campos'):  # decomposed (NFD) input
            with self.subTest(query=query):
                rows = lookup.get_municipality_info(query, 'sp')
                self.assertEqual([r['municipio'] for r in rows], ['São José dos Campos'])
        self.assertEqual(lookup.get_municipality_info('Ribeirao  Preto', 'SP')[0]['municipio'],
                         'Ribeirão Preto')
        # An exact (accent-aware) match wins over accent-folded collisions.
        self.assertEqual([r['municipio'] for r in lookup.get_municipality_info('Pará', 'MG')], ['Pará'])
        self.assertEqual([r['municipio'] for r in lookup.get_municipality_info('para', 'MG')], ['Para'])
        self.assertEqual(lookup.get_municipality_info('Sao Jose', 'SP'), [])
        self.assertEqual(lookup.get_municipality_info('Ribeirao Preto', 'MG'), [])

    def test_exact_match_stays_strict_with_lenient_lookup(self):
        lookup = LookupTools(pd.DataFrame([
            {"municipio": "São Paulo", "uf": "SP", "emissor_nacional": "sim"},
        ]))
        example = {'question': 'q', 'task': 'city', 'expected': {
            'function': 'get_municipality_info', 'arguments': {'municipio': 'São Paulo', 'uf': 'SP'}}}
        raw = 'call:get_municipality_info{municipio:<escape>Sao Paulo<escape>, uf:<escape>SP<escape>}'
        [result] = evaluate([example], lambda _: raw, lookup.registry)
        self.assertTrue(result['db_hit'])
        self.assertFalse(result['exact_match'])

    def test_deterministic_split_and_jsonl(self):
        test, validation, train, manifest = build_examples(self.df)
        self.assertEqual((test, validation, train, manifest), build_examples(self.df))
        self.assertTrue(test)
        self.assertEqual(manifest['version'], 'v2')
        self.assertTrue(manifest['template_disjoint'])
        partitions = [{e['uf'] for e in rows if e['uf'] is not None} for rows in (test, validation, train)]
        self.assertFalse(partitions[0] & partitions[1])
        self.assertFalse(partitions[0] & partitions[2])
        self.assertFalse(partitions[1] & partitions[2])
        self.assertEqual(partitions[0], set(manifest['test_states']))
        self.assertEqual(partitions[1], set(manifest['validation_states']))
        self.assertEqual(partitions[2], set(manifest['train_candidate_states']))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.jsonl'
            write_jsonl(path, test)
            self.assertEqual([json.loads(line) for line in path.read_text().splitlines()], test)

    def test_empty_dataset(self):
        with self.assertRaises(ValueError):
            build_examples(self.df.iloc[:0])

    def test_template_inventory_is_strictly_disjoint_across_all_splits(self):
        inventory = template_inventory()
        splits = ('train_candidate', 'validation', 'test', 'challenge')
        self.assertEqual(set(inventory), set(splits))
        for split in splits:
            self.assertTrue(inventory[split], f'expected templates for {split}')
        for idx, left in enumerate(splits):
            for right in splits[idx + 1:]:
                with self.subTest(left=left, right=right):
                    self.assertEqual(inventory[left] & inventory[right], set())

    def test_v2_dataset_balance_delimiters_positions_and_disjointness_on_real_csv(self):
        csv_path = Path(__file__).resolve().parents[1] / 'resources/nfse_emissor_nacional_municipios_2026-11-20.csv'
        if not csv_path.is_file():
            self.skipTest('real CSV not present')
        df = load_data(csv_path)
        lookup = LookupTools(df)
        test, validation, train, manifest = build_examples(df)
        challenge = build_challenge_examples(df)

        # Training size and balanced tool/refusal distribution.
        self.assertGreaterEqual(len(train), 7000)
        self.assertLessEqual(len(train), 7200)
        train_counts = manifest['train_tool_counts']
        self.assertEqual(set(train_counts) - {'out_of_scope'}, set(lookup.registry))
        self.assertLessEqual(train_counts['get_municipality_info'] / len(train), 0.25)
        for tool_name in lookup.registry:
            self.assertGreaterEqual(train_counts[tool_name] / len(train), 0.08, msg=tool_name)
        self.assertGreaterEqual(train_counts['out_of_scope'], 800)
        self.assertLessEqual(train_counts['out_of_scope'], 1000)

        # Hard-negative out-of-scope training examples mention real cities and NFS-e/tax/weather terms.
        train_oos = [row for row in train if row['expected'] is None]
        oos_text = ' '.join(row['question'].casefold() for row in train_oos)
        for keyword in ('iss', 'certificado', 'previsão do tempo', 'nfs-e'):
            self.assertIn(keyword, oos_text)
        self.assertTrue(any(row['uf'] is not None for row in train_oos))

        # Positional (~80% mid-sentence city), unseen delimiters, and full state names -> 2-letter UF.
        for name, rows in (('train', train), ('validation', validation), ('test', test)):
            city_rows = [
                row for row in rows
                if row['expected'] and row['expected']['function'] == 'get_municipality_info'
            ]
            mid_ratio = sum(
                not row['question'].startswith(row['expected']['arguments']['municipio'])
                for row in city_rows
            ) / len(city_rows)
            with self.subTest(split=name):
                self.assertGreaterEqual(mid_ratio, 0.75)
                self.assertLessEqual(mid_ratio, 0.85)
                self.assertTrue(any(
                    f"{row['expected']['arguments']['municipio']}/{row['expected']['arguments']['uf']}"
                    in row['question']
                    for row in city_rows
                ))
                self.assertTrue(any(
                    f"{row['expected']['arguments']['municipio']} - {row['expected']['arguments']['uf']}"
                    in row['question']
                    for row in city_rows
                ))
                self.assertTrue(any(
                    UF_TO_STATE_NAME[row['expected']['arguments']['uf']] in row['question']
                    for row in city_rows
                ))

        # Held-out test maps full state name "Minas Gerais" -> "MG".
        self.assertTrue(any(
            'Minas Gerais' in row['question']
            and row['expected'] is not None
            and row['expected']['arguments'].get('uf') == 'MG'
            for row in test
        ))

        # Zero rendered question overlap across all 4 splits and zero UF overlap across train/val/test.
        question_sets = {
            name: {row['question'] for row in rows}
            for name, rows in (('train', train), ('validation', validation), ('test', test), ('challenge', challenge))
        }
        names = tuple(question_sets)
        for idx, left in enumerate(names):
            for right in names[idx + 1:]:
                self.assertEqual(question_sets[left] & question_sets[right], set())

        uf_sets = {
            name: {row['uf'] for row in rows if row['uf'] is not None}
            for name, rows in (('train', train), ('validation', validation), ('test', test))
        }
        self.assertFalse(uf_sets['train'] & uf_sets['validation'])
        self.assertFalse(uf_sets['train'] & uf_sets['test'])
        self.assertFalse(uf_sets['validation'] & uf_sets['test'])

        # Validation and challenge calls all execute cleanly against the real CSV.
        for row in validation + challenge:
            if row['expected'] is not None:
                fn = lookup.registry[row['expected']['function']]
                fn(**row['expected']['arguments'])

    def test_challenge_examples_use_only_held_out_states_and_out_of_scope(self):
        _, _, _, manifest = build_examples(self.df)
        challenge = build_challenge_examples(self.df, cities_per_state=2)
        self.assertEqual(challenge, build_challenge_examples(self.df, cities_per_state=2))
        tasks = {row['task'] for row in challenge}
        self.assertEqual(tasks, {
            'city_paraphrase',
            'ibge_paraphrase',
            'search_paraphrase',
            'statistics_paraphrase',
            'region_statistics_paraphrase',
            'list_paraphrase',
            'rank_states_paraphrase',
            'list_capitals_paraphrase',
            'out_of_scope',
        })
        used_ufs = {row['uf'] for row in challenge if row['uf'] is not None}
        self.assertEqual(used_ufs, set(manifest['test_states']))
        self.assertFalse(used_ufs & set(manifest['validation_states']))
        self.assertFalse(used_ufs & set(manifest['train_candidate_states']))
        out_of_scope = [row for row in challenge if row['task'] == 'out_of_scope']
        self.assertTrue(out_of_scope)
        self.assertTrue(all(row['expected'] is None for row in out_of_scope))
        with self.assertRaisesRegex(ValueError, 'cities_per_state must be positive'):
            build_challenge_examples(self.df, cities_per_state=0)

    def test_evaluation_rejects_malformed_call_for_none_expected(self):
        example = {'question': 'q', 'task': 'out_of_scope', 'expected': None}
        outputs = iter([
            'Não há ferramenta para essa pergunta.',
            'call:broken{',
            'call:get_state_statistics{uf:<escape>SP<escape>}',
        ])
        results = evaluate([example] * 3, lambda _: next(outputs), self.lookup.registry)
        self.assertEqual([r['exact_match'] for r in results], [True, False, False])
        self.assertIsNotNone(results[1]['parse_error'])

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

    def test_db_hit_and_refusal_metrics(self):
        city = {'question': 'q', 'task': 'city', 'expected': {
            'function': 'get_municipality_info', 'arguments': {'municipio': 'Franca', 'uf': 'SP'},
        }}
        oos = {'question': 'q', 'task': 'out_of_scope', 'expected': None}
        examples = [city] * 4 + [oos] * 3
        outputs = iter([
            'call:get_municipality_info{municipio:<escape>Franca<escape>, uf:<escape>SP<escape>}',
            'call:get_municipality_info{municipio:<escape>Fran ca<escape>, uf:<escape>SP<escape>}',
            'call:get_state_statistics{uf:<escape>XX<escape>}',
            'Não sei.',
            'Não há ferramenta.',
            'call:broken{',
            'call:get_state_statistics{uf:<escape>SP<escape>}',
        ])
        results = evaluate(examples, lambda _: next(outputs), self.lookup.registry)
        self.assertEqual([r['executable'] for r in results], [True, True, True, False, False, False, True])
        self.assertEqual([r['db_hit'] for r in results], [True, False, False, False, False, False, True])
        self.assertEqual([r['refused'] for r in results], [False, False, False, True, True, False, False])
        summary = summarize(results)
        city_metrics = summary['by_task']['city']
        self.assertEqual(city_metrics['executable_rate'], 0.75)
        self.assertEqual(city_metrics['db_hit_rate'], 0.25)
        self.assertEqual(city_metrics['empty_result_rate'], 0.6667)
        self.assertIsNone(summary['by_task']['out_of_scope']['db_hit_rate'])
        self.assertEqual(summary['overall_db_hit_rate'], 0.25)
        self.assertEqual(summary['refusal_precision'], 0.5)
        self.assertEqual(summary['refusal_recall'], 0.3333)
        self.assertIsNone(summarize([])['refusal_precision'])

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
    def test_pt_br_prompt_explicitly_instructs_brief_portuguese_refusal_without_calling_function(self):
        lowered = PT_BR_PROMPT.casefold()
        self.assertIn('fora do escopo', lowered)
        self.assertIn('brevemente em português', lowered)
        self.assertIn('sem chamar nenhuma função', lowered)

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

    def test_generate_tool_calls_buckets_equal_lengths_and_guards_sliding_window(self):
        class FakeTensor:
            def __init__(self, rows):
                self.rows = [list(r) for r in rows]
                self.shape = (len(self.rows), len(self.rows[0]))

            def __getitem__(self, key):
                _, col_slice = key
                return FakeTensor([row[col_slice] for row in self.rows])

            def tolist(self):
                return [list(row) for row in self.rows]

        calls = {'generate': []}

        class FakeProcessor:
            padding_side = 'right'
            pad_token_id = 0

            def apply_chat_template(self, conversations, **kwargs):
                calls['padding_side'] = self.padding_side
                calls['template_kwargs'] = kwargs
                # Mixed lengths: q0 (3), q1 (5 >= sliding_window), q2 (3)
                return {'input_ids': [[10, 11, 12], [20, 21, 22, 23, 24], [30, 31, 32]]}

            def batch_decode(self, sequences, skip_special_tokens=False):
                return [','.join(map(str, seq)) for seq in sequences]

        class FakeModel:
            device = 'cuda:0'
            config = SimpleNamespace(sliding_window=5)

            def generate(self, **kwargs):
                calls['generate'].append(kwargs)
                rows = kwargs['input_ids'].tolist()
                # Append deterministic continuation tokens + trailing pad on first row
                out = []
                for idx, row in enumerate(rows):
                    suffix = [row[0] + 1, row[0] + 2, 0] if idx == 0 else [row[0] + 3, row[0] + 4]
                    out.append(row + suffix)
                return FakeTensor(out)

        fake_torch = SimpleNamespace(
            long='long',
            inference_mode=lambda: nullcontext(),
            tensor=lambda data, dtype=None, device=None: FakeTensor(data),
            ones_like=lambda tensor: FakeTensor([[1] * len(r) for r in tensor.rows]),
        )
        runner = FunctionGemma(FakeProcessor(), FakeModel(), tools=[])
        with patch.dict(sys.modules, {'torch': fake_torch}):
            outputs = runner.generate_tool_calls(['q0', 'q1', 'q2'])

        self.assertEqual(calls['padding_side'], 'left')
        self.assertFalse(calls['template_kwargs']['padding'])
        self.assertNotIn('tokenizer_kwargs', calls['template_kwargs'])
        self.assertEqual(len(calls['generate']), 2)
        # First sub-batch: width 3 (q0, q2), zero padding, default cache
        gen0, gen1 = calls['generate']
        self.assertEqual(gen0['input_ids'].tolist(), [[10, 11, 12], [30, 31, 32]])
        self.assertEqual(gen0['attention_mask'].tolist(), [[1, 1, 1], [1, 1, 1]])
        self.assertNotIn('use_cache', gen0)
        # Second sub-batch: width 5 == sliding_window (q1), use_cache disabled
        self.assertEqual(gen1['input_ids'].tolist(), [[20, 21, 22, 23, 24]])
        self.assertEqual(gen1['attention_mask'].tolist(), [[1, 1, 1, 1, 1]])
        self.assertFalse(gen1['use_cache'])
        # Restored original order with trailing pad stripped
        self.assertEqual(outputs, ['11,12', '21,22', '33,34'])


if __name__ == '__main__':
    unittest.main()

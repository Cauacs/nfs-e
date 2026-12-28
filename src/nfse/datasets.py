"""Deterministic template examples with a held-out split by UF."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from .tools import LookupTools

CITY_TEMPLATES = [
    "{city}, {uf}: o município usa o emissor nacional da NFS-e?",
    "Qual é a situação do emissor nacional em {city} ({uf})?",
    "Verifique se {city} no estado {uf} aderiu ao emissor nacional.",
]
STATE_TEMPLATES = [
    "Quantos municípios de {uf} adotaram o emissor nacional da NFS-e?",
    "Me dê as estatísticas de adesão ao emissor nacional no estado {uf}.",
]
LIST_TEMPLATES = [
    ("Liste os municípios de {uf} que {verb} o emissor nacional.", "sim", "adotaram"),
    ("Quais cidades de {uf} ainda não usam o emissor nacional?", "nao", ""),
]

CHALLENGE_CITY_TEMPLATES = [
    "A prefeitura de {city} ({uf}) já aderiu ao emissor nacional da NFS-e?",
    "Em {city}/{uf}, dá para emitir nota fiscal de serviço pelo emissor nacional?",
    "Quero saber se o município de {city}, no estado {uf}, usa o sistema nacional de NFS-e.",
    "Como está a adesão à NFS-e nacional na cidade de {city} - {uf}?",
    "No estado {uf}, a cidade {city} está usando o emissor nacional?",
    "Consulta NFS-e: município {city}, UF {uf}.",
    "Me informe o status da NFS-e nacional para {city} ({uf}).",
    "O contribuinte de {city} em {uf} utiliza o emissor nacional?",
]
CHALLENGE_STATE_TEMPLATES = [
    "Qual o percentual de cidades em {uf} que já adotaram o emissor nacional?",
    "Qual é a taxa de adesão da NFS-e nacional no estado {uf}?",
    "Me passe o resumo geral da adoção do emissor nacional em {uf}.",
    "Em {uf}, quantas prefeituras aderiram e quantas ainda não aderiram ao emissor nacional?",
    "Resumo estatístico do emissor nacional da NFS-e para {uf}.",
]
CHALLENGE_LIST_TEMPLATES = [
    ("Quais prefeituras de {uf} já estão usando o emissor nacional da NFS-e?", "sim"),
    ("Me mostre a lista de municípios de {uf} que aderiram ao sistema nacional.", "sim"),
    ("Quais cidades em {uf} ficaram de fora do emissor nacional?", "nao"),
    ("Liste os municípios do estado {uf} sem adesão ao emissor nacional da NFS-e.", "nao"),
]
CHALLENGE_OUT_OF_SCOPE_QUESTIONS = [
    "O que é a NFS-e nacional e qual a diferença para a NF-e?",
    "Qual a alíquota padrão de ISS para serviços de TI no Brasil?",
    "Como faço para emitir uma nota fiscal de serviço passo a passo?",
    "Quem criou o emissor nacional da NFS-e?",
    "Qual a capital do Brasil?",
    "Qual o prazo para cancelar uma NFS-e emitida com erro?",
    "Preciso de certificado digital A1 ou A3 para emitir NFS-e?",
    "Qual a previsão do tempo em Salvador hoje?",
    "Qual é o código IBGE do estado de Minas Gerais?",
    "Explique o que significa o regime do Simples Nacional para prestadores de serviço.",
    "Compare a população de Goiânia e Curitiba.",
    "Quais documentos preciso levar na prefeitura para abrir um MEI?",
]


def _select_test_states(df: pd.DataFrame) -> tuple[list[str], set[str]]:
    states = sorted(df["uf"].dropna().str.strip().str.upper().unique())
    if not states:
        raise ValueError("Cannot build examples without any states")
    test_states = {uf for uf in states if int(hashlib.sha256(uf.encode()).hexdigest()[:8], 16) % 5 == 0}
    if not test_states:
        test_states = {states[-1]}
    return states, test_states


def build_examples(df: pd.DataFrame) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Return test, validation, training candidates, and a UF split manifest.

    The validation set is deterministically selected from non-test UFs. It is
    for model/checkpoint selection, not a substitute for curated real queries.
    Does not write files; never train or tune on the held-out test examples.
    """
    states, test_states = _select_test_states(df)
    remaining_states = [uf for uf in states if uf not in test_states]
    validation_states = {
        uf for uf in remaining_states
        if int(hashlib.sha256(f"validation:{uf}".encode()).hexdigest()[:8], 16) % 5 == 0
    }
    if len(remaining_states) >= 2:
        if not validation_states:
            validation_states = {min(remaining_states, key=lambda uf: hashlib.sha256(f"validation:{uf}".encode()).hexdigest())}
        if len(validation_states) == len(remaining_states):
            validation_states.remove(max(validation_states, key=lambda uf: hashlib.sha256(f"validation:{uf}".encode()).hexdigest()))
    lookup = LookupTools(df)
    examples = []
    for uf in states:
        split = "test" if uf in test_states else "validation" if uf in validation_states else "train_candidate"

        def add(task, question, function, arguments):
            examples.append({"split": split, "task": task, "question": question,
                             "expected": {"function": function, "arguments": arguments}, "uf": uf})

        for _, row in lookup.state_rows(uf).iterrows():
            city = str(row["municipio"]).strip()
            for template in CITY_TEMPLATES:
                add("city", template.format(city=city, uf=uf),
                    "get_municipality_info", {"municipio": city, "uf": uf})
        for template in STATE_TEMPLATES:
            add("statistics", template.format(uf=uf), "get_state_statistics", {"uf": uf})
        for template, status, verb in LIST_TEMPLATES:
            add("list", template.format(uf=uf, verb=verb),
                "list_municipalities", {"uf": uf, "criterio": "emissor_nacional", "valor": status})

    baseline_test = [e for e in examples if e["split"] == "test"]
    validation = [e for e in examples if e["split"] == "validation"]
    train_candidates = [e for e in examples if e["split"] == "train_candidate"]
    manifest = {
        "states": states,
        "test_states": sorted(test_states),
        "validation_states": sorted(validation_states),
        "train_candidate_states": sorted(set(states) - test_states - validation_states),
    }
    return baseline_test, validation, train_candidates, manifest


def build_challenge_examples(df: pd.DataFrame, *, cities_per_state: int = 16) -> list[dict]:
    """Build a deterministic free-form/paraphrased PT-BR challenge set from held-out UFs.

    Uses only held-out test states (zero overlap with training/validation UFs), unseen
    Portuguese phrasings for all three lookup tools, and out-of-scope questions where
    no tool should be called (``expected`` is ``None``).
    """
    if cities_per_state < 1:
        raise ValueError("cities_per_state must be positive")
    _, test_states = _select_test_states(df)
    lookup = LookupTools(df)
    examples: list[dict] = []

    for uf in sorted(test_states):
        cities = [str(row["municipio"]).strip() for _, row in lookup.state_rows(uf).iterrows()]
        # Deterministic pseudo-random sampling across each held-out state's municipalities
        # so multi-word and accented names are well represented without bias toward A-C.
        ranked = sorted(
            cities,
            key=lambda city: hashlib.sha256(f"challenge:{uf}:{city}".encode()).hexdigest(),
        )
        selected = ranked[:cities_per_state]
        for idx, city in enumerate(selected):
            template = CHALLENGE_CITY_TEMPLATES[idx % len(CHALLENGE_CITY_TEMPLATES)]
            examples.append({
                "split": "challenge",
                "task": "city_paraphrase",
                "question": template.format(city=city, uf=uf),
                "expected": {"function": "get_municipality_info", "arguments": {"municipio": city, "uf": uf}},
                "uf": uf,
            })
        for template in CHALLENGE_STATE_TEMPLATES:
            examples.append({
                "split": "challenge",
                "task": "statistics_paraphrase",
                "question": template.format(uf=uf),
                "expected": {"function": "get_state_statistics", "arguments": {"uf": uf}},
                "uf": uf,
            })
        for template, status in CHALLENGE_LIST_TEMPLATES:
            examples.append({
                "split": "challenge",
                "task": "list_paraphrase",
                "question": template.format(uf=uf),
                "expected": {
                    "function": "list_municipalities",
                    "arguments": {"uf": uf, "criterio": "emissor_nacional", "valor": status},
                },
                "uf": uf,
            })

    for question in CHALLENGE_OUT_OF_SCOPE_QUESTIONS:
        examples.append({
            "split": "challenge",
            "task": "out_of_scope",
            "question": question,
            "expected": None,
            "uf": None,
        })
    return examples


def write_jsonl(path: str | Path, rows) -> None:
    """Write JSONL using the notebook's original Unicode-preserving format."""
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

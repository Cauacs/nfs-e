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


def build_examples(df: pd.DataFrame) -> tuple[list[dict], list[dict], dict]:
    """Return held-out examples, training candidates, and the UF split manifest.

    Does not write files. Never use the held-out examples for training or tuning.
    """
    states = sorted(df["uf"].dropna().str.strip().str.upper().unique())
    if not states:
        raise ValueError("Cannot build examples without any states")
    test_states = {uf for uf in states if int(hashlib.sha256(uf.encode()).hexdigest()[:8], 16) % 5 == 0}
    if not test_states:
        test_states = {states[-1]}
    lookup = LookupTools(df)
    examples = []
    for uf in states:
        split = "test" if uf in test_states else "train_candidate"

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
                "list_municipalities", {"uf": uf, "emissor_nacional": status})

    baseline_test = [e for e in examples if e["split"] == "test"]
    train_candidates = [e for e in examples if e["split"] == "train_candidate"]
    manifest = {"states": states, "test_states": sorted(test_states)}
    return baseline_test, train_candidates, manifest


def write_jsonl(path: str | Path, rows) -> None:
    """Write JSONL using the notebook's original Unicode-preserving format."""
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

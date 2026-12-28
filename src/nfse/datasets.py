"""Deterministic, balanced, template-disjoint v2 NFS-e dataset generation."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import pandas as pd

from .tools import LookupTools

STATE_INFO: dict[str, dict[str, str]] = {
    "AC": {"name": "Acre", "em": "no Acre", "de": "do Acre"},
    "AL": {"name": "Alagoas", "em": "em Alagoas", "de": "de Alagoas"},
    "AM": {"name": "Amazonas", "em": "no Amazonas", "de": "do Amazonas"},
    "AP": {"name": "Amapá", "em": "no Amapá", "de": "do Amapá"},
    "BA": {"name": "Bahia", "em": "na Bahia", "de": "da Bahia"},
    "CE": {"name": "Ceará", "em": "no Ceará", "de": "do Ceará"},
    "DF": {"name": "Distrito Federal", "em": "no Distrito Federal", "de": "do Distrito Federal"},
    "ES": {"name": "Espírito Santo", "em": "no Espírito Santo", "de": "do Espírito Santo"},
    "GO": {"name": "Goiás", "em": "em Goiás", "de": "de Goiás"},
    "MA": {"name": "Maranhão", "em": "no Maranhão", "de": "do Maranhão"},
    "MG": {"name": "Minas Gerais", "em": "em Minas Gerais", "de": "de Minas Gerais"},
    "MS": {"name": "Mato Grosso do Sul", "em": "no Mato Grosso do Sul", "de": "do Mato Grosso do Sul"},
    "MT": {"name": "Mato Grosso", "em": "no Mato Grosso", "de": "do Mato Grosso"},
    "PA": {"name": "Pará", "em": "no Pará", "de": "do Pará"},
    "PB": {"name": "Paraíba", "em": "na Paraíba", "de": "da Paraíba"},
    "PE": {"name": "Pernambuco", "em": "em Pernambuco", "de": "de Pernambuco"},
    "PI": {"name": "Piauí", "em": "no Piauí", "de": "do Piauí"},
    "PR": {"name": "Paraná", "em": "no Paraná", "de": "do Paraná"},
    "RJ": {"name": "Rio de Janeiro", "em": "no Rio de Janeiro", "de": "do Rio de Janeiro"},
    "RN": {"name": "Rio Grande do Norte", "em": "no Rio Grande do Norte", "de": "do Rio Grande do Norte"},
    "RO": {"name": "Rondônia", "em": "em Rondônia", "de": "de Rondônia"},
    "RR": {"name": "Roraima", "em": "em Roraima", "de": "de Roraima"},
    "RS": {"name": "Rio Grande do Sul", "em": "no Rio Grande do Sul", "de": "do Rio Grande do Sul"},
    "SC": {"name": "Santa Catarina", "em": "em Santa Catarina", "de": "de Santa Catarina"},
    "SE": {"name": "Sergipe", "em": "em Sergipe", "de": "de Sergipe"},
    "SP": {"name": "São Paulo", "em": "em São Paulo", "de": "de São Paulo"},
    "TO": {"name": "Tocantins", "em": "no Tocantins", "de": "do Tocantins"},
}
UF_TO_STATE_NAME: dict[str, str] = {uf: info["name"] for uf, info in STATE_INFO.items()}

REGIONS: tuple[str, ...] = ("Norte", "Nordeste", "Centro-Oeste", "Sudeste", "Sul")
REGION_RANK_LIMITS: dict[str, tuple[int, ...]] = {
    "Norte": (3, 5),
    "Nordeste": (3, 5),
    "Centro-Oeste": (2, 3, 4),
    "Sudeste": (2, 3, 4),
    "Sul": (2, 3),
}
NATIONAL_RANK_LIMITS: tuple[int, ...] = (3, 5, 7, 10, 12)

FILTER_PAIRS: tuple[tuple[str, str], ...] = (
    ("emissor_nacional", "sim"),
    ("emissor_nacional", "nao"),
    ("padrao_emissao_rfb", "sim"),
    ("padrao_emissao_rfb", "nao"),
    ("aderente_man", "sim"),
    ("aderente_man", "nao"),
    ("encontrado_na_api", "sim"),
    ("encontrado_na_api", "nao"),
)
METRIC_PAIRS: tuple[tuple[str, str], ...] = (
    ("emissor_nacional", "sim"),
    ("emissor_nacional", "nao"),
    ("padrao_emissao_rfb", "sim"),
    ("padrao_emissao_rfb", "nao"),
    ("aderente_man", "sim"),
    ("aderente_man", "nao"),
)
RANK_PAIRS: tuple[tuple[str, str], ...] = (
    ("emissor_nacional", "maior"),
    ("emissor_nacional", "menor"),
    ("padrao_emissao_rfb", "maior"),
    ("padrao_emissao_rfb", "menor"),
    ("aderente_man", "maior"),
    ("aderente_man", "menor"),
)

# Balanced v2 target counts per split on the full 5,570-municipality dataset.
# Train total = 7,100: get_municipality_info = 23.7% (<=25%), every tool >= 9.0% (>=8%),
# and hard-negative out_of_scope = 900 (within 800-1,000).
SPLIT_QUOTAS: dict[str, dict[str, int]] = {
    "train_candidate": {
        "get_municipality_info": 1680,
        "get_municipality_by_ibge": 640,
        "search_municipality": 640,
        "get_state_statistics": 640,
        "get_region_statistics": 640,
        "list_municipalities": 680,
        "rank_states": 640,
        "list_capitals": 640,
        "out_of_scope": 900,
    },
    "validation": {
        "get_municipality_info": 240,
        "get_municipality_by_ibge": 100,
        "search_municipality": 100,
        "get_state_statistics": 100,
        "get_region_statistics": 100,
        "list_municipalities": 112,
        "rank_states": 100,
        "list_capitals": 100,
        "out_of_scope": 148,
    },
    "test": {
        "get_municipality_info": 320,
        "get_municipality_by_ibge": 120,
        "search_municipality": 120,
        "get_state_statistics": 120,
        "get_region_statistics": 120,
        "list_municipalities": 140,
        "rank_states": 120,
        "list_capitals": 120,
        "out_of_scope": 180,
    },
}

# ---------------------------------------------------------------------------
# 1. get_municipality_info templates (strictly disjoint across all 4 splits)
#    Train / Validation / Test each keep exactly 80% mid-sentence {city} and
#    cover Cidade/UF, Cidade - UF, Cidade (UF), Cidade, UF, and full state names.
# ---------------------------------------------------------------------------
TRAIN_CITY_TEMPLATES: list[str] = [
    # 4 index-0 templates (20%)
    "{city}/{uf}: o município aderiu ao emissor nacional da NFS-e?",
    "{city} - {uf} já utiliza o emissor nacional da NFS-e?",
    "{city} ({uf}) segue o padrão RFB da NFS-e nacional?",
    "{city}, {state_name}: qual é a situação na NFS-e nacional?",
    # 16 mid-sentence templates (80%)
    "Verifique os dados da NFS-e nacional para {city}/{uf}.",
    "O município de {city}/{uf} já adotou o emissor nacional?",
    "Consulte se {city} - {uf} está aderente ao emissor nacional da NFS-e.",
    "Qual a situação de {city} - {uf} no cadastro da NFS-e nacional?",
    "Preciso conferir o status do emissor nacional em {city} ({uf}).",
    "A cidade de {city} ({uf}) permite aproveitamento de créditos na NFS-e?",
    "Me traga os detalhes de adesão à NFS-e nacional de {city}, {uf}.",
    "Como consta o registro de {city} em {uf} no emissor nacional?",
    "No estado {uf}, o município de {city} já usa o emissor nacional?",
    "Em {uf}, verifique se {city} aderiu ao padrão de emissão RFB.",
    "Gostaria de saber se {city} {in_state} adotou o emissor nacional da NFS-e.",
    "Confira os detalhes da NFS-e nacional para o município de {city}, {state_name}.",
    "Qual o status da NFS-e nacional de {city} ({state_name})?",
    "A prefeitura de {city} - {state_name} aderiu ao MAN e ao emissor nacional?",
    "Para {city} {in_state}, consulte o cadastro completo da NFS-e nacional.",
    "Olhando {in_state}, a cidade de {city} já opera com o emissor nacional?",
]

VAL_CITY_TEMPLATES: list[str] = [
    # 2 index-0 templates (20%)
    "{city} ({uf}): há adesão ao emissor nacional da NFS-e?",
    "{city} - {state_name}: o município integra o emissor nacional?",
    # 8 mid-sentence templates (80%)
    "Pode checar se {city}/{uf} já emite pelo emissor nacional da NFS-e?",
    "Quero os dados de adesão à NFS-e do município {city} - {uf}.",
    "Qual é o panorama da NFS-e nacional na prefeitura de {city} ({uf})?",
    "Busque os indicadores da NFS-e nacional para {city}, {uf}.",
    "Dentro de {uf}, qual o status de {city} no emissor nacional?",
    "Informe a adesão ao emissor nacional para {city} {in_state}.",
    "A cidade de {city}, {state_name}, consta como aderente à NFS-e nacional?",
    "Consultando {in_state}, {city} segue o padrão RFB na NFS-e?",
]

TEST_CITY_TEMPLATES: list[str] = [
    # 2 index-0 templates (20%)
    "{city}/{uf} já está integrado ao emissor nacional da NFS-e?",
    "{city}, {uf}: consulte o status no emissor nacional.",
    # 8 mid-sentence templates (80%)
    "Diga se o município de {city}/{uf} usa o emissor nacional da NFS-e.",
    "Traga a ficha da NFS-e nacional referente a {city} - {uf}.",
    "Poderia verificar o emissor nacional em {city} ({uf})?",
    "Mostre a situação cadastral da NFS-e em {city}, {uf}.",
    "Na UF {uf}, a prefeitura de {city} adotou a NFS-e nacional?",
    "Verifique o status do emissor nacional em {city} {in_state}.",
    "O município de {city} ({state_name}) já faz parte do emissor nacional?",
    "Falando {of_state}, como está a situação de {city} na NFS-e nacional?",
]

CHALLENGE_CITY_TEMPLATES: list[str] = [
    "A prefeitura de {city} ({uf}) já aderiu ao emissor nacional da NFS-e?",
    "Em {city}/{uf}, dá para emitir nota fiscal de serviço pelo emissor nacional?",
    "Quero saber se o município de {city}, no estado {uf}, usa o sistema nacional de NFS-e.",
    "Como está a adesão à NFS-e nacional na cidade de {city} - {uf}?",
    "No estado {uf}, a cidade {city} está usando o emissor nacional?",
    "Consulta NFS-e: município {city}, UF {uf}.",
    "Me informe o status da NFS-e nacional para {city} ({uf}).",
    "O contribuinte de {city} em {uf} utiliza o emissor nacional?",
    "O município de {city} {in_state} está aderente ao padrão RFB da NFS-e?",
    "Consulte o cadastro da NFS-e nacional de {city}, {state_name}.",
]

# ---------------------------------------------------------------------------
# 2. get_municipality_by_ibge templates (strictly disjoint)
# ---------------------------------------------------------------------------
TRAIN_IBGE_TEMPLATES: list[str] = [
    "Consulte a situação da NFS-e nacional para o código IBGE {ibge}.",
    "Qual município corresponde ao código IBGE {ibge} no cadastro da NFS-e?",
    "Verifique se o município de código IBGE {ibge} aderiu ao emissor nacional.",
    "Traga os detalhes da NFS-e para a cidade com IBGE {ibge}.",
    "O código IBGE {ibge} já adotou o emissor nacional da NFS-e?",
    "Busque o registro da NFS-e pelo código do IBGE {ibge}.",
    "Preciso conferir os dados de adesão do código IBGE {ibge}.",
    "Informe se o município identificado pelo IBGE {ibge} segue o padrão RFB.",
    "Código IBGE {ibge}: qual é o status no emissor nacional da NFS-e?",
    "Cheque na base da NFS-e nacional o código IBGE {ibge}.",
    "Quais são os dados do emissor nacional referentes ao IBGE {ibge}?",
    "A cidade de código IBGE {ibge} é aderente ao MAN?",
    "Mostre o cadastro completo da NFS-e para o identificador IBGE {ibge}.",
    "Pode consultar o município de código {ibge} do IBGE na NFS-e?",
    "Como está a adesão ao emissor nacional no código IBGE {ibge}?",
    "Pesquise na NFS-e nacional o município com número IBGE {ibge}.",
]

VAL_IBGE_TEMPLATES: list[str] = [
    "Verifique o cadastro da NFS-e para o município de IBGE {ibge}.",
    "O município registrado sob o código IBGE {ibge} utiliza o emissor nacional?",
    "Me passe a ficha da NFS-e nacional do código IBGE {ibge}.",
    "Pelo código IBGE {ibge}, consulte a situação na NFS-e nacional.",
    "Quero checar o status do emissor nacional referente ao IBGE {ibge}.",
    "Localize os detalhes da NFS-e nacional usando o código IBGE {ibge}.",
]

TEST_IBGE_TEMPLATES: list[str] = [
    "Diga a situação da NFS-e nacional do código IBGE {ibge}.",
    "Consultando pelo IBGE {ibge}, o município usa o emissor nacional?",
    "Exiba os dados do emissor nacional vinculados ao código IBGE {ibge}.",
    "Qual o status da prefeitura de código IBGE {ibge} na NFS-e?",
    "Faça uma consulta na base da NFS-e usando o código IBGE {ibge}.",
    "Confira se o código IBGE {ibge} está aderente ao padrão RFB.",
]

CHALLENGE_IBGE_TEMPLATES: list[str] = [
    "Consulta NFS-e por IBGE: código {ibge}.",
    "Consegue puxar os dados da NFS-e nacional para o IBGE {ibge}?",
    "O código municipal do IBGE {ibge} já opera no emissor nacional?",
    "Quero ver o status completo na NFS-e para o código IBGE {ibge}.",
    "Qual a situação de adesão à NFS-e do município com código IBGE {ibge}?",
    "Procure pelo código IBGE {ibge} se a prefeitura adotou a NFS-e nacional.",
]

# ---------------------------------------------------------------------------
# 3. search_municipality templates (no UF mentioned; ~80% mid-sentence {city})
# ---------------------------------------------------------------------------
TRAIN_SEARCH_TEMPLATES: list[str] = [
    # 3 index-0 templates (20%)
    "{city}: busque o município na base da NFS-e nacional sem restringir por estado.",
    "{city} já aderiu ao emissor nacional da NFS-e?",
    "{city} aparece na base da NFS-e em qual estado?",
    # 12 mid-sentence templates (80%)
    "Pesquise o município {city} na base da NFS-e nacional.",
    "Sem informar a UF, verifique a situação de {city} no emissor nacional.",
    "Qual é o status de {city} na NFS-e nacional?",
    "Busque todos os municípios chamados {city} no cadastro da NFS-e.",
    "A prefeitura de {city} já utiliza o emissor nacional da NFS-e?",
    "Quero consultar os dados da NFS-e para a cidade de {city}.",
    "Procure {city} em todos os estados na base do emissor nacional.",
    "Informe se a cidade {city} adotou o padrão RFB da NFS-e.",
    "Confira o registro de {city} na NFS-e sem filtrar por UF.",
    "Me traga os resultados da NFS-e nacional para o nome de município {city}.",
    "Como está a adesão de {city} ao emissor nacional da NFS-e?",
    "Verifique na base nacional se {city} é aderente ao emissor nacional.",
]

VAL_SEARCH_TEMPLATES: list[str] = [
    # 1 index-0 template (20%)
    "{city}: consulte a adesão ao emissor nacional em todos os estados.",
    # 4 mid-sentence templates (80%)
    "Localize o município de {city} no cadastro nacional da NFS-e.",
    "Pode pesquisar {city} na base da NFS-e sem especificar UF?",
    "Mostre os registros da NFS-e nacional encontrados para {city}.",
    "Desejo ver a situação de {city} no emissor nacional da NFS-e.",
]

TEST_SEARCH_TEMPLATES: list[str] = [
    # 1 index-0 template (20%)
    "{city}: qual é a situação do município no emissor nacional?",
    # 4 mid-sentence templates (80%)
    "Faça uma busca pelo município {city} na base da NFS-e nacional.",
    "Encontre as cidades de nome {city} no cadastro do emissor nacional.",
    "Sem especificar o estado, como está {city} na NFS-e nacional?",
    "Traga as informações da NFS-e para o município chamado {city}.",
]

CHALLENGE_SEARCH_TEMPLATES: list[str] = [
    "Não sei a UF, mas quero checar se {city} aderiu ao emissor nacional.",
    "Existe cadastro na NFS-e nacional para {city}?",
    "Dá para consultar a situação da NFS-e nacional da cidade {city}?",
    "Puxe todas as ocorrências do município {city} na base da NFS-e.",
    "A cidade {city} já está no emissor nacional da NFS-e?",
]

# ---------------------------------------------------------------------------
# 4. get_state_statistics templates (strictly disjoint; 50% UF, 50% full name)
# ---------------------------------------------------------------------------
TRAIN_STATE_TEMPLATES: list[str] = [
    # 20 UF templates
    "Quantos municípios de {uf} adotaram o emissor nacional da NFS-e?",
    "Me dê as estatísticas de adesão ao emissor nacional no estado {uf}.",
    "Qual é a taxa de adesão ao emissor nacional em {uf}?",
    "Mostre o resumo da NFS-e nacional para a UF {uf}.",
    "Quantas cidades em {uf} ainda não aderiram ao emissor nacional?",
    "Quais são os números gerais da NFS-e nacional em {uf}?",
    "Consulte os indicadores de adesão à NFS-e na UF {uf}.",
    "Qual o total de municípios aderentes ao padrão RFB em {uf}?",
    "Traga o balanço de adoção do emissor nacional para {uf}.",
    "Informe o percentual de municípios de {uf} no emissor nacional.",
    "Como estão as estatísticas de adesão ao MAN em {uf}?",
    "Verifique o panorama da NFS-e nacional no estado {uf}.",
    "Preciso dos dados consolidados da NFS-e para a UF {uf}.",
    "Quantas prefeituras de {uf} já usam o emissor nacional?",
    "Apresente os índices de emissão nacional e padrão RFB em {uf}.",
    "Qual é o resumo quantitativo da NFS-e nacional em {uf}?",
    "Diga quantos municípios de {uf} aderiram e quantos ficaram de fora da NFS-e.",
    "Cheque o desempenho de {uf} na adoção do emissor nacional.",
    "Quero ver o total de cidades e a taxa de adesão à NFS-e em {uf}.",
    "Forneça as métricas da NFS-e nacional para o estado {uf}.",
    # 20 full state name templates -> mapped to 2-letter UF
    "Quantos municípios {of_state} aderiram ao emissor nacional da NFS-e?",
    "Qual é a taxa de adesão ao emissor nacional {in_state}?",
    "Mostre as estatísticas da NFS-e nacional {in_state}.",
    "Traga o resumo de adoção da NFS-e nacional para {state_name}.",
    "Quantas cidades {in_state} ainda não utilizam o emissor nacional?",
    "Quais são os números consolidados da NFS-e {in_state}?",
    "Consulte os indicadores do emissor nacional {in_state}.",
    "Qual o percentual de adesão ao padrão RFB {in_state}?",
    "Me passe o balanço estadual da NFS-e nacional para {state_name}.",
    "Informe quantas prefeituras {of_state} já adotaram o emissor nacional.",
    "Como está a adesão ao MAN e ao emissor nacional {in_state}?",
    "Verifique o panorama geral da NFS-e {in_state}.",
    "Preciso das estatísticas completas de NFS-e {of_state}.",
    "Quantos municípios {in_state} estão no emissor nacional?",
    "Apresente os dados agregados da NFS-e nacional {in_state}.",
    "Qual o resumo quantitativo de adesão à NFS-e para {state_name}?",
    "Diga o total de cidades aderentes e não aderentes à NFS-e {in_state}.",
    "Confira os índices da NFS-e nacional {in_state}.",
    "Quero o levantamento estatístico do emissor nacional para {state_name}.",
    "Forneça o resumo de métricas da NFS-e nacional {of_state}.",
]

VAL_STATE_TEMPLATES: list[str] = [
    # 13 UF templates
    "Pode mostrar os números de adesão à NFS-e em {uf}?",
    "Qual o percentual atual do emissor nacional na UF {uf}?",
    "Gere o relatório estatístico da NFS-e para {uf}.",
    "Quantos municípios da UF {uf} seguem o emissor nacional?",
    "Quero consultar o consolidado estadual da NFS-e em {uf}.",
    "Como está o índice de adesão à NFS-e no estado {uf}?",
    "Exiba a contagem de adesões ao emissor nacional em {uf}.",
    "Qual a taxa de cidades aderentes ao MAN na UF {uf}?",
    "Me informe os dados agregados do emissor nacional para {uf}.",
    "Resumo dos indicadores de NFS-e da UF {uf}.",
    "Quantas cidades de {uf} adotam o padrão RFB segundo os dados?",
    "Levante o balanço geral do emissor nacional em {uf}.",
    "Quais as estatísticas atuais da NFS-e para {uf}?",
    # 12 full state name templates
    "Pode mostrar os números de adesão à NFS-e {in_state}?",
    "Qual o percentual atual do emissor nacional {in_state}?",
    "Gere o relatório estatístico da NFS-e para {state_name}.",
    "Quantos municípios {of_state} seguem o emissor nacional?",
    "Quero consultar o consolidado estadual da NFS-e {in_state}.",
    "Como está o índice de adesão à NFS-e {in_state}?",
    "Exiba a contagem de adesões ao emissor nacional {in_state}.",
    "Qual a taxa de cidades aderentes ao MAN {in_state}?",
    "Me informe os dados agregados do emissor nacional para {state_name}.",
    "Resumo dos indicadores de NFS-e {of_state}.",
    "Quantas cidades {of_state} adotam o padrão RFB segundo os dados?",
    "Levante o balanço geral do emissor nacional {in_state}.",
]

TEST_STATE_TEMPLATES: list[str] = [
    # 9 UF templates
    "Puxe as estatísticas da NFS-e nacional para {uf}.",
    "Qual a proporção de municípios de {uf} no emissor nacional?",
    "Mostre os totais de adesão ao emissor nacional na UF {uf}.",
    "Como anda a adoção da NFS-e nacional no estado {uf}?",
    "Detalhe os números de emissor nacional e padrão RFB em {uf}.",
    "Quantas prefeituras em {uf} adotaram e quantas não adotaram a NFS-e?",
    "Consulte o quadro estatístico da NFS-e em {uf}.",
    "Qual o índice consolidado da NFS-e nacional para a UF {uf}?",
    "Traga os dados estatísticos de municípios de {uf} na NFS-e.",
    # 9 full state name templates
    "Puxe as estatísticas da NFS-e nacional para {state_name}.",
    "Qual a proporção de municípios {of_state} no emissor nacional?",
    "Mostre os totais de adesão ao emissor nacional {in_state}.",
    "Como anda a adoção da NFS-e nacional {in_state}?",
    "Detalhe os números de emissor nacional e padrão RFB {in_state}.",
    "Quantas prefeituras {in_state} adotaram e quantas não adotaram a NFS-e?",
    "Consulte o quadro estatístico da NFS-e {in_state}.",
    "Qual o índice consolidado da NFS-e nacional para {state_name}?",
    "Traga os dados estatísticos de municípios {of_state} na NFS-e.",
]

CHALLENGE_STATE_TEMPLATES: list[str] = [
    "Qual o percentual de cidades em {uf} que já adotaram o emissor nacional?",
    "Qual é a taxa de adesão da NFS-e nacional no estado {uf}?",
    "Me passe o resumo geral da adoção do emissor nacional em {uf}.",
    "Em {uf}, quantas prefeituras aderiram e quantas ainda não aderiram ao emissor nacional?",
    "Resumo estatístico do emissor nacional da NFS-e para {uf}.",
    "Qual é a situação estatística da NFS-e nacional {in_state}?",
    "Quantas cidades {of_state} já estão usando o emissor nacional da NFS-e?",
]

# ---------------------------------------------------------------------------
# 5. get_region_statistics templates (strictly disjoint across all 4 splits)
# ---------------------------------------------------------------------------
_TRAIN_REGION_OPENINGS: tuple[str, ...] = (
    "Apresente",
    "Busque",
    "Calcule",
    "Confira",
    "Consulte",
    "Forneça",
    "Informe",
    "Mostre",
    "Obtenha",
    "Quero ver",
    "Traga",
    "Verifique",
)
_TRAIN_REGION_CLAUSES: tuple[str, ...] = (
    "as estatísticas de adesão ao emissor nacional na região {regiao}.",
    "o resumo da NFS-e nacional na Região {regiao}.",
    "os indicadores consolidados da NFS-e no {regiao}.",
    "a taxa de adoção do emissor nacional na região {regiao}.",
    "o balanço de municípios aderentes ao padrão RFB no {regiao}.",
    "os números de adesão ao MAN na região {regiao}.",
    "o panorama geral da NFS-e nacional para a região {regiao}.",
    "os dados agregados do emissor nacional do {regiao}.",
    "o total de municípios aderentes e não aderentes na região {regiao}.",
)
TRAIN_REGION_TEMPLATES: list[str] = [
    f"{opening} {clause}"
    for opening in _TRAIN_REGION_OPENINGS
    for clause in _TRAIN_REGION_CLAUSES
]

_TRAIN_NATIONAL_OPENINGS: tuple[str, ...] = (
    "Apresente",
    "Busque",
    "Confira",
    "Consulte",
    "Forneça",
    "Informe",
    "Mostre",
    "Obtenha",
    "Quero ver",
    "Traga",
    "Verifique",
)
_TRAIN_NATIONAL_CLAUSES: tuple[str, ...] = (
    "as estatísticas nacionais de adesão ao emissor nacional da NFS-e.",
    "o resumo geral da NFS-e nacional no Brasil.",
    "os indicadores consolidados do emissor nacional em todo o país.",
    "a taxa de adoção da NFS-e nacional em âmbito nacional.",
    "o balanço de municípios aderentes ao padrão RFB no Brasil.",
    "os números gerais de adesão ao MAN no território brasileiro.",
    "o panorama completo da NFS-e nacional para todo o Brasil.",
    "os dados agregados do emissor nacional em nível nacional.",
    "o total de cidades brasileiras que aderiram ao emissor nacional.",
    "o levantamento estatístico da NFS-e no país inteiro.",
)
TRAIN_NATIONAL_TEMPLATES: list[str] = [
    f"{opening} {clause}"
    for opening in _TRAIN_NATIONAL_OPENINGS
    for clause in _TRAIN_NATIONAL_CLAUSES
]

VAL_REGION_TEMPLATES: list[str] = [
    "Qual é a taxa de adesão ao emissor nacional na região {regiao}?",
    "Quantos municípios da região {regiao} adotaram o emissor nacional?",
    "Me passe os números da NFS-e nacional na Região {regiao}.",
    "Como está a adesão à NFS-e nacional no {regiao}?",
    "Quais são os dados consolidados da região {regiao} na NFS-e?",
    "Gere o resumo estatístico da NFS-e para a região {regiao}.",
    "Qual o percentual de cidades do {regiao} no emissor nacional?",
    "Exiba o levantamento regional da NFS-e na região {regiao}.",
    "Quantas prefeituras da região {regiao} já seguem o padrão RFB?",
    "Levante os índices de adoção do MAN no {regiao}.",
    "Qual o balanço da NFS-e nacional nos estados do {regiao}?",
    "Preciso das estatísticas regionais do emissor nacional no {regiao}.",
    "Diga quantos municípios do {regiao} aderiram ao emissor nacional.",
    "Resumo dos números da NFS-e para os estados da região {regiao}.",
    "Como estão os indicadores do emissor nacional na região {regiao}?",
    "Pode checar o total de adesões à NFS-e na Região {regiao}?",
    "Qual é a parcela de cidades aderentes à NFS-e na região {regiao}?",
]

VAL_NATIONAL_TEMPLATES: list[str] = [
    "Qual é a taxa de adesão ao emissor nacional no Brasil?",
    "Quantos municípios do Brasil adotaram o emissor nacional?",
    "Me passe os números gerais da NFS-e nacional no país.",
    "Como está a adesão à NFS-e nacional em todo o Brasil?",
    "Quais são os dados consolidados do Brasil na NFS-e?",
    "Gere o resumo estatístico nacional da NFS-e.",
    "Qual o percentual de cidades brasileiras no emissor nacional?",
    "Exiba o levantamento nacional da NFS-e no Brasil.",
    "Quantas prefeituras brasileiras já seguem o padrão RFB?",
    "Levante os índices de adoção do MAN no Brasil inteiro.",
    "Qual o balanço da NFS-e nacional considerando todos os estados?",
    "Preciso das estatísticas nacionais do emissor nacional.",
    "Diga quantos municípios no Brasil aderiram ao emissor nacional.",
    "Resumo dos números da NFS-e para o Brasil como um todo.",
    "Como estão os indicadores do emissor nacional no país?",
    "Pode checar o total de adesões à NFS-e no Brasil?",
    "Qual a proporção nacional de adoção do emissor nacional?",
    "Mostre a situação agregada da NFS-e em todo o território nacional.",
    "Qual é o consolidado brasileiro do emissor nacional da NFS-e?",
    "Quantas cidades em âmbito nacional ainda não adotaram o emissor nacional?",
]

TEST_REGION_TEMPLATES: list[str] = [
    "Puxe as estatísticas da NFS-e nacional para a região {regiao}.",
    "Qual o índice de adoção do emissor nacional no {regiao}?",
    "Detalhe os números da NFS-e nos estados da região {regiao}.",
    "Quantas cidades na região {regiao} ainda não usam o emissor nacional?",
    "Quero um retrato estatístico da NFS-e nacional no {regiao}.",
    "Qual é o total de municípios e a taxa de adesão da região {regiao}?",
    "Relate o desempenho da Região {regiao} na NFS-e nacional.",
    "Quais as métricas de emissor nacional e RFB na região {regiao}?",
    "Conte quantas prefeituras do {regiao} aderiram à NFS-e nacional.",
    "Dê o resumo quantitativo da NFS-e na região {regiao}.",
    "Como anda o emissor nacional nos estados da região {regiao}?",
    "Solicito o balanço regional de adesão à NFS-e no {regiao}.",
    "Qual a cobertura do emissor nacional na Região {regiao}?",
    "Mostre o consolidado de adoção da NFS-e no {regiao}.",
    "Quantos municípios da Região {regiao} são aderentes ao MAN?",
    "Em resumo, como está a região {regiao} na NFS-e nacional?",
    "Indique os dados estatísticos do emissor nacional na região {regiao}.",
    "Qual a taxa de cidades aderentes ao padrão RFB no {regiao}?",
    "Quadro estatístico da NFS-e nacional para a região {regiao}.",
    "Avalie numericamente a adesão à NFS-e na região {regiao}.",
]

TEST_NATIONAL_TEMPLATES: list[str] = [
    "Puxe as estatísticas da NFS-e nacional para o Brasil.",
    "Qual o índice de adoção do emissor nacional no país inteiro?",
    "Detalhe os números da NFS-e em todos os estados brasileiros.",
    "Quantas cidades no Brasil ainda não usam o emissor nacional?",
    "Quero um retrato estatístico da NFS-e nacional no Brasil.",
    "Qual é o total de municípios e a taxa de adesão do Brasil?",
    "Relate o desempenho geral do Brasil na NFS-e nacional.",
    "Quais as métricas de emissor nacional e RFB em âmbito nacional?",
    "Conte quantas prefeituras brasileiras aderiram à NFS-e nacional.",
    "Dê o resumo quantitativo da NFS-e no Brasil.",
    "Como anda o emissor nacional em todo o país?",
    "Solicito o balanço nacional de adesão à NFS-e no Brasil.",
    "Qual a cobertura do emissor nacional no território brasileiro?",
    "Mostre o consolidado de adoção da NFS-e no Brasil.",
    "Quantos municípios brasileiros são aderentes ao MAN?",
    "Em resumo, como está o Brasil na NFS-e nacional?",
    "Indique os dados estatísticos do emissor nacional para o Brasil.",
    "Qual a taxa de cidades aderentes ao padrão RFB no Brasil?",
    "Quadro estatístico da NFS-e nacional para todo o Brasil.",
    "Avalie numericamente a adesão à NFS-e em nível nacional.",
]

CHALLENGE_REGION_TEMPLATES: list[str] = [
    "Na região {regiao}, qual o percentual de municípios no emissor nacional?",
    "Consegue resumir a adesão à NFS-e nacional no {regiao}?",
    "Panorama estatístico da NFS-e nacional: região {regiao}.",
    "Quantas prefeituras da região {regiao} aderiram e quantas não aderiram à NFS-e?",
    "Me dê os indicadores de adoção do emissor nacional para a Região {regiao}.",
    "Como está o avanço do emissor nacional da NFS-e no {regiao}?",
]

CHALLENGE_NATIONAL_TEMPLATES: list[str] = [
    "No Brasil todo, qual o percentual de municípios no emissor nacional?",
    "Consegue resumir a adesão à NFS-e nacional no país?",
    "Panorama estatístico da NFS-e nacional: Brasil.",
    "Quantas prefeituras do Brasil aderiram e quantas não aderiram à NFS-e?",
    "Me dê os indicadores gerais de adoção do emissor nacional em todo o Brasil.",
    "Como está o avanço do emissor nacional da NFS-e em âmbito nacional?",
]

# ---------------------------------------------------------------------------
# 6. list_municipalities templates (all 8 (criterio, valor) pairs, UF + full name)
# ---------------------------------------------------------------------------
TRAIN_LIST_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("emissor_nacional", "sim"): [
        "Liste os municípios de {uf} que adotaram o emissor nacional da NFS-e.",
        "Quais cidades de {uf} já utilizam o emissor nacional?",
        "Mostre as prefeituras em {uf} aderentes ao emissor nacional da NFS-e.",
        "Liste os municípios {of_state} que adotaram o emissor nacional da NFS-e.",
        "Quais cidades {in_state} já utilizam o emissor nacional?",
        "Mostre as prefeituras {of_state} que aderiram ao emissor nacional.",
    ],
    ("emissor_nacional", "nao"): [
        "Quais cidades de {uf} ainda não usam o emissor nacional da NFS-e?",
        "Liste os municípios em {uf} sem adesão ao emissor nacional.",
        "Mostre as prefeituras de {uf} que não adotaram o emissor nacional.",
        "Quais cidades {in_state} ainda não usam o emissor nacional da NFS-e?",
        "Liste os municípios {of_state} sem adesão ao emissor nacional.",
        "Mostre as prefeituras {of_state} que não adotaram o emissor nacional.",
    ],
    ("padrao_emissao_rfb", "sim"): [
        "Liste os municípios de {uf} que seguem o padrão de emissão RFB.",
        "Quais cidades em {uf} adotam o padrão RFB da NFS-e?",
        "Mostre os municípios da UF {uf} com padrão de emissão RFB ativo.",
        "Liste os municípios {of_state} que seguem o padrão de emissão RFB.",
        "Quais cidades {in_state} adotam o padrão RFB da NFS-e?",
        "Mostre as prefeituras {of_state} com padrão de emissão RFB.",
    ],
    ("padrao_emissao_rfb", "nao"): [
        "Liste os municípios de {uf} que não seguem o padrão de emissão RFB.",
        "Quais cidades em {uf} não adotam o padrão RFB da NFS-e?",
        "Mostre os municípios da UF {uf} fora do padrão de emissão RFB.",
        "Liste os municípios {of_state} que não seguem o padrão de emissão RFB.",
        "Quais cidades {in_state} não adotam o padrão RFB da NFS-e?",
        "Mostre as prefeituras {of_state} fora do padrão de emissão RFB.",
    ],
    ("aderente_man", "sim"): [
        "Liste os municípios de {uf} que são aderentes ao MAN.",
        "Quais cidades em {uf} aderiram ao MAN da NFS-e?",
        "Mostre as prefeituras da UF {uf} com adesão ao MAN.",
        "Liste os municípios {of_state} que são aderentes ao MAN.",
        "Quais cidades {in_state} aderiram ao MAN da NFS-e?",
        "Mostre as prefeituras {of_state} com adesão ao MAN.",
    ],
    ("aderente_man", "nao"): [
        "Liste os municípios de {uf} que não são aderentes ao MAN.",
        "Quais cidades em {uf} não aderiram ao MAN da NFS-e?",
        "Mostre as prefeituras da UF {uf} sem adesão ao MAN.",
        "Liste os municípios {of_state} que não são aderentes ao MAN.",
        "Quais cidades {in_state} não aderiram ao MAN da NFS-e?",
        "Mostre as prefeituras {of_state} sem adesão ao MAN.",
    ],
    ("encontrado_na_api", "sim"): [
        "Liste os municípios de {uf} encontrados na API da NFS-e.",
        "Quais cidades em {uf} constam na API nacional da NFS-e?",
        "Mostre os municípios da UF {uf} localizados na API da NFS-e.",
        "Liste os municípios {of_state} encontrados na API da NFS-e.",
        "Quais cidades {in_state} constam na API nacional da NFS-e?",
        "Mostre os municípios {of_state} localizados na API da NFS-e.",
    ],
    ("encontrado_na_api", "nao"): [
        "Liste os municípios de {uf} que não foram encontrados na API da NFS-e.",
        "Quais cidades em {uf} estão ausentes na API da NFS-e?",
        "Mostre os municípios da UF {uf} não localizados na API da NFS-e.",
        "Liste os municípios {of_state} que não foram encontrados na API da NFS-e.",
        "Quais cidades {in_state} estão ausentes na API da NFS-e?",
        "Mostre os municípios {of_state} não localizados na API da NFS-e.",
    ],
}

VAL_LIST_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("emissor_nacional", "sim"): [
        "Informe a relação de municípios de {uf} que operam no emissor nacional.",
        "Quero a lista das cidades em {uf} com emissor nacional ativo.",
        "Informe a relação de municípios {of_state} que operam no emissor nacional.",
        "Quero a lista das cidades {in_state} com emissor nacional ativo.",
    ],
    ("emissor_nacional", "nao"): [
        "Informe a relação de municípios de {uf} fora do emissor nacional.",
        "Quero a lista das cidades em {uf} que não aderiram ao emissor nacional.",
        "Informe a relação de municípios {of_state} fora do emissor nacional.",
        "Quero a lista das cidades {in_state} que não aderiram ao emissor nacional.",
    ],
    ("padrao_emissao_rfb", "sim"): [
        "Traga a lista de cidades de {uf} aderentes ao padrão RFB.",
        "Quais municípios da UF {uf} utilizam o padrão de emissão RFB?",
        "Traga a lista de cidades {of_state} aderentes ao padrão RFB.",
        "Quais municípios {of_state} utilizam o padrão de emissão RFB?",
    ],
    ("padrao_emissao_rfb", "nao"): [
        "Traga a lista de cidades de {uf} sem padrão de emissão RFB.",
        "Quais municípios da UF {uf} ainda não utilizam o padrão RFB?",
        "Traga a lista de cidades {of_state} sem padrão de emissão RFB.",
        "Quais municípios {of_state} ainda não utilizam o padrão RFB?",
    ],
    ("aderente_man", "sim"): [
        "Traga a lista de cidades de {uf} participantes do MAN.",
        "Quais municípios da UF {uf} têm adesão confirmada ao MAN?",
        "Traga a lista de cidades {of_state} participantes do MAN.",
        "Quais municípios {of_state} têm adesão confirmada ao MAN?",
    ],
    ("aderente_man", "nao"): [
        "Traga a lista de cidades de {uf} que não participam do MAN.",
        "Quais municípios da UF {uf} ainda não têm adesão ao MAN?",
        "Traga a lista de cidades {of_state} que não participam do MAN.",
        "Quais municípios {of_state} ainda não têm adesão ao MAN?",
    ],
    ("encontrado_na_api", "sim"): [
        "Traga a lista de cidades de {uf} registradas na API da NFS-e.",
        "Quais municípios da UF {uf} retornaram como encontrados na API?",
        "Traga a lista de cidades {of_state} registradas na API da NFS-e.",
        "Quais municípios {of_state} retornaram como encontrados na API?",
    ],
    ("encontrado_na_api", "nao"): [
        "Traga a lista de cidades de {uf} sem registro na API da NFS-e.",
        "Quais municípios da UF {uf} não retornaram na API da NFS-e?",
        "Traga a lista de cidades {of_state} sem registro na API da NFS-e.",
        "Quais municípios {of_state} não retornaram na API da NFS-e?",
    ],
}

TEST_LIST_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("emissor_nacional", "sim"): [
        "Exiba todas as cidades de {uf} que aderiram ao emissor nacional.",
        "Diga quais municípios em {uf} estão usando o emissor nacional.",
        "Exiba todas as cidades {of_state} que aderiram ao emissor nacional.",
    ],
    ("emissor_nacional", "nao"): [
        "Exiba todas as cidades de {uf} que não aderiram ao emissor nacional.",
        "Diga quais municípios em {uf} ainda não adotaram o emissor nacional.",
        "Exiba todas as cidades {of_state} que não aderiram ao emissor nacional.",
    ],
    ("padrao_emissao_rfb", "sim"): [
        "Exiba os municípios de {uf} com adesão ao padrão RFB.",
        "Diga quais cidades em {uf} seguem o padrão de emissão RFB.",
        "Exiba os municípios {of_state} com adesão ao padrão RFB.",
    ],
    ("padrao_emissao_rfb", "nao"): [
        "Exiba os municípios de {uf} sem adesão ao padrão RFB.",
        "Diga quais cidades em {uf} não seguem o padrão de emissão RFB.",
        "Exiba os municípios {of_state} sem adesão ao padrão RFB.",
    ],
    ("aderente_man", "sim"): [
        "Exiba os municípios de {uf} que integram o MAN.",
        "Diga quais cidades em {uf} constam como aderentes ao MAN.",
        "Exiba os municípios {of_state} que integram o MAN.",
    ],
    ("aderente_man", "nao"): [
        "Exiba os municípios de {uf} que não integram o MAN.",
        "Diga quais cidades em {uf} constam sem adesão ao MAN.",
        "Exiba os municípios {of_state} que não integram o MAN.",
    ],
    ("encontrado_na_api", "sim"): [
        "Exiba os municípios de {uf} presentes na API da NFS-e.",
        "Diga quais cidades em {uf} foram encontradas na API nacional.",
        "Exiba os municípios {of_state} presentes na API da NFS-e.",
    ],
    ("encontrado_na_api", "nao"): [
        "Exiba os municípios de {uf} ausentes da API da NFS-e.",
        "Diga quais cidades em {uf} não constam na API nacional.",
        "Exiba os municípios {of_state} ausentes da API da NFS-e.",
    ],
}

# Preserve the 4 original challenge list templates and expand to all 4 criteria + full state names.
CHALLENGE_LIST_TEMPLATES: list[tuple[str, str, str]] = [
    ("Quais prefeituras de {uf} já estão usando o emissor nacional da NFS-e?", "emissor_nacional", "sim"),
    ("Me mostre a lista de municípios de {uf} que aderiram ao sistema nacional.", "emissor_nacional", "sim"),
    ("Quais cidades em {uf} ficaram de fora do emissor nacional?", "emissor_nacional", "nao"),
    ("Liste os municípios do estado {uf} sem adesão ao emissor nacional da NFS-e.", "emissor_nacional", "nao"),
    ("Quais municípios {of_state} adotaram o padrão de emissão RFB?", "padrao_emissao_rfb", "sim"),
    ("Quais cidades {in_state} não seguem o padrão RFB da NFS-e?", "padrao_emissao_rfb", "nao"),
    ("Me passe a lista de municípios {of_state} aderentes ao MAN.", "aderente_man", "sim"),
    ("Quais prefeituras {in_state} não foram encontradas na API da NFS-e?", "encontrado_na_api", "nao"),
]

# ---------------------------------------------------------------------------
# 7. rank_states templates (national and regional, strictly disjoint)
# ---------------------------------------------------------------------------
_TRAIN_RANK_METRIC_PHRASES: dict[str, tuple[str, str]] = {
    "emissor_nacional": ("emissor nacional da NFS-e", "adesão ao emissor nacional"),
    "padrao_emissao_rfb": ("padrão de emissão RFB", "adesão ao padrão RFB"),
    "aderente_man": ("MAN da NFS-e", "adesão ao MAN"),
}
_TRAIN_RANK_ORDER_PHRASES: dict[str, tuple[str, str]] = {
    "maior": ("maior taxa", "maiores índices"),
    "menor": ("menor taxa", "menores índices"),
}

_TRAIN_RANK_NATIONAL_PATTERNS: tuple[str, ...] = (
    "Liste os {limite} estados com {order_sg} de {metric_b}.",
    "Quais são os {limite} estados brasileiros com {order_sg} de {metric_b}?",
    "Mostre o ranking dos {limite} estados com {order_pl} de {metric_b}.",
    "Traga o top {limite} de estados por {order_sg} no {metric_a}.",
    "Consulte os {limite} estados com {order_pl} no {metric_a}.",
    "Classifique os {limite} estados do Brasil com {order_sg} de {metric_b}.",
    "Informe quais {limite} UFs têm {order_sg} de {metric_b}.",
    "Quero ver os {limite} estados com {order_pl} de {metric_b} no país.",
    "Apresente os {limite} estados ordenados por {order_sg} no {metric_a}.",
    "Verifique o ranking nacional com os {limite} estados de {order_sg} de {metric_b}.",
    "Gere a classificação das {limite} UFs com {order_pl} no {metric_a}.",
)

_TRAIN_RANK_REGIONAL_PATTERNS: tuple[str, ...] = (
    "Liste os {limite} estados da região {regiao} com {order_sg} de {metric_b}.",
    "Quais são os {limite} estados do {regiao} com {order_sg} de {metric_b}?",
    "Mostre o ranking dos {limite} estados da Região {regiao} com {order_pl} no {metric_a}.",
    "Traga as {limite} UFs da região {regiao} com {order_sg} no {metric_a}.",
    "Consulte os {limite} estados no {regiao} com {order_pl} de {metric_b}.",
)

TRAIN_RANK_NATIONAL_TEMPLATES: dict[tuple[str, str], list[str]] = {
    (criterio, ordem): [
        pattern.format(
            limite="{limite}",
            order_sg=_TRAIN_RANK_ORDER_PHRASES[ordem][0],
            order_pl=_TRAIN_RANK_ORDER_PHRASES[ordem][1],
            metric_a=_TRAIN_RANK_METRIC_PHRASES[criterio][0],
            metric_b=_TRAIN_RANK_METRIC_PHRASES[criterio][1],
        )
        for pattern in _TRAIN_RANK_NATIONAL_PATTERNS
    ]
    for criterio, ordem in RANK_PAIRS
}

TRAIN_RANK_REGIONAL_TEMPLATES: dict[tuple[str, str], list[str]] = {
    (criterio, ordem): [
        pattern.format(
            limite="{limite}",
            regiao="{regiao}",
            order_sg=_TRAIN_RANK_ORDER_PHRASES[ordem][0],
            order_pl=_TRAIN_RANK_ORDER_PHRASES[ordem][1],
            metric_a=_TRAIN_RANK_METRIC_PHRASES[criterio][0],
            metric_b=_TRAIN_RANK_METRIC_PHRASES[criterio][1],
        )
        for pattern in _TRAIN_RANK_REGIONAL_PATTERNS
    ]
    for criterio, ordem in RANK_PAIRS
}

VAL_RANK_NATIONAL_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("emissor_nacional", "maior"): [
        "Quais {limite} estados lideram a adoção do emissor nacional?",
        "Ordene os {limite} estados mais avançados no emissor nacional da NFS-e.",
    ],
    ("emissor_nacional", "menor"): [
        "Quais {limite} estados estão mais atrás na adoção do emissor nacional?",
        "Ordene os {limite} estados com pior percentual no emissor nacional da NFS-e.",
    ],
    ("padrao_emissao_rfb", "maior"): [
        "Quais {limite} estados lideram a adoção do padrão de emissão RFB?",
        "Ordene os {limite} estados mais avançados no padrão RFB da NFS-e.",
    ],
    ("padrao_emissao_rfb", "menor"): [
        "Quais {limite} estados estão mais atrás na adoção do padrão de emissão RFB?",
        "Ordene os {limite} estados com pior percentual no padrão RFB da NFS-e.",
    ],
    ("aderente_man", "maior"): [
        "Quais {limite} estados lideram a adesão ao MAN na NFS-e?",
        "Ordene os {limite} estados mais avançados em adesão ao MAN.",
    ],
    ("aderente_man", "menor"): [
        "Quais {limite} estados estão mais atrás na adesão ao MAN?",
        "Ordene os {limite} estados com pior percentual de adesão ao MAN.",
    ],
}

VAL_RANK_REGIONAL_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("emissor_nacional", "maior"): [
        "Na região {regiao}, quais {limite} estados lideram a adoção do emissor nacional?",
    ],
    ("emissor_nacional", "menor"): [
        "Na região {regiao}, quais {limite} estados têm o pior índice no emissor nacional?",
    ],
    ("padrao_emissao_rfb", "maior"): [
        "Na região {regiao}, quais {limite} estados lideram no padrão de emissão RFB?",
    ],
    ("padrao_emissao_rfb", "menor"): [
        "Na região {regiao}, quais {limite} estados têm o pior índice no padrão RFB?",
    ],
    ("aderente_man", "maior"): [
        "Na região {regiao}, quais {limite} estados lideram a adesão ao MAN?",
    ],
    ("aderente_man", "menor"): [
        "Na região {regiao}, quais {limite} estados têm o pior índice de adesão ao MAN?",
    ],
}

TEST_RANK_NATIONAL_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("emissor_nacional", "maior"): [
        "Me diga os {limite} estados no topo do emissor nacional da NFS-e.",
        "Exiba os {limite} estados com melhor desempenho no emissor nacional.",
    ],
    ("emissor_nacional", "menor"): [
        "Me diga os {limite} estados na lanterna do emissor nacional da NFS-e.",
        "Exiba os {limite} estados com menor desempenho no emissor nacional.",
    ],
    ("padrao_emissao_rfb", "maior"): [
        "Me diga os {limite} estados no topo do padrão de emissão RFB.",
        "Exiba os {limite} estados com melhor desempenho no padrão RFB.",
    ],
    ("padrao_emissao_rfb", "menor"): [
        "Me diga os {limite} estados na lanterna do padrão de emissão RFB.",
        "Exiba os {limite} estados com menor desempenho no padrão RFB.",
    ],
    ("aderente_man", "maior"): [
        "Me diga os {limite} estados no topo da adesão ao MAN.",
        "Exiba os {limite} estados com melhor desempenho no MAN.",
    ],
    ("aderente_man", "menor"): [
        "Me diga os {limite} estados na lanterna da adesão ao MAN.",
        "Exiba os {limite} estados com menor desempenho no MAN.",
    ],
}

TEST_RANK_REGIONAL_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("emissor_nacional", "maior"): [
        "Entre os estados do {regiao}, aponte os {limite} melhores no emissor nacional.",
    ],
    ("emissor_nacional", "menor"): [
        "Entre os estados do {regiao}, aponte os {limite} últimos no emissor nacional.",
    ],
    ("padrao_emissao_rfb", "maior"): [
        "Entre os estados do {regiao}, aponte os {limite} melhores no padrão RFB.",
    ],
    ("padrao_emissao_rfb", "menor"): [
        "Entre os estados do {regiao}, aponte os {limite} últimos no padrão RFB.",
    ],
    ("aderente_man", "maior"): [
        "Entre os estados do {regiao}, aponte os {limite} melhores em adesão ao MAN.",
    ],
    ("aderente_man", "menor"): [
        "Entre os estados do {regiao}, aponte os {limite} últimos em adesão ao MAN.",
    ],
}

CHALLENGE_RANK_NATIONAL_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("emissor_nacional", "maior"): [
        "Monte um ranking com os {limite} estados que mais adotaram o emissor nacional.",
    ],
    ("emissor_nacional", "menor"): [
        "Monte um ranking com os {limite} estados que menos adotaram o emissor nacional.",
    ],
    ("padrao_emissao_rfb", "maior"): [
        "Monte um ranking com os {limite} estados que mais seguem o padrão RFB.",
    ],
    ("padrao_emissao_rfb", "menor"): [
        "Monte um ranking com os {limite} estados que menos seguem o padrão RFB.",
    ],
    ("aderente_man", "maior"): [
        "Monte um ranking com os {limite} estados que mais aderiram ao MAN.",
    ],
    ("aderente_man", "menor"): [
        "Monte um ranking com os {limite} estados que menos aderiram ao MAN.",
    ],
}

CHALLENGE_RANK_REGIONAL_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("emissor_nacional", "maior"): [
        "No {regiao}, faça um ranking dos {limite} estados com maior adesão ao emissor nacional.",
    ],
    ("emissor_nacional", "menor"): [
        "No {regiao}, faça um ranking dos {limite} estados com menor adesão ao emissor nacional.",
    ],
    ("padrao_emissao_rfb", "maior"): [
        "No {regiao}, faça um ranking dos {limite} estados com maior adesão ao padrão RFB.",
    ],
    ("padrao_emissao_rfb", "menor"): [
        "No {regiao}, faça um ranking dos {limite} estados com menor adesão ao padrão RFB.",
    ],
    ("aderente_man", "maior"): [
        "No {regiao}, faça um ranking dos {limite} estados com maior adesão ao MAN.",
    ],
    ("aderente_man", "menor"): [
        "No {regiao}, faça um ranking dos {limite} estados com menor adesão ao MAN.",
    ],
}

# ---------------------------------------------------------------------------
# 8. list_capitals templates (all 4 argument shapes, strictly disjoint)
# ---------------------------------------------------------------------------
_TRAIN_CAP_OPENINGS: tuple[str, ...] = (
    "Apresente",
    "Busque",
    "Confira",
    "Consulte",
    "Informe",
    "Liste",
    "Mostre",
    "Traga",
)
_TRAIN_CAP_ALL_CLAUSES: tuple[str, ...] = (
    "todas as capitais brasileiras e seu status na NFS-e nacional.",
    "a relação completa das capitais estaduais no cadastro da NFS-e.",
    "os dados do emissor nacional para todas as capitais do Brasil.",
    "a situação de todas as capitais brasileiras frente ao emissor nacional.",
    "as 27 capitais do Brasil com seus indicadores de NFS-e.",
    "o painel das capitais brasileiras no sistema nacional da NFS-e.",
    "o cadastro completo das capitais estaduais na NFS-e nacional.",
    "os detalhes de adesão à NFS-e de todas as capitais do país.",
)
TRAIN_CAPITALS_ALL_TEMPLATES: list[str] = [
    f"{opening} {clause}"
    for opening in _TRAIN_CAP_OPENINGS
    for clause in _TRAIN_CAP_ALL_CLAUSES
]

_TRAIN_CAP_REG_OPENINGS: tuple[str, ...] = (
    "Apresente",
    "Busque",
    "Confira",
    "Consulte",
    "Informe",
    "Liste",
    "Mostre",
)
_TRAIN_CAP_REG_CLAUSES: tuple[str, ...] = (
    "as capitais da região {regiao} e sua situação na NFS-e nacional.",
    "o status do emissor nacional para as capitais do {regiao}.",
    "os dados da NFS-e referentes às capitais da Região {regiao}.",
    "a relação de capitais no {regiao} com indicadores da NFS-e.",
)
TRAIN_CAPITALS_REGION_TEMPLATES: list[str] = [
    f"{opening} {clause}"
    for opening in _TRAIN_CAP_REG_OPENINGS
    for clause in _TRAIN_CAP_REG_CLAUSES
]

_TRAIN_CAP_METRIC_CLAUSES: dict[tuple[str, str], tuple[str, ...]] = {
    ("emissor_nacional", "sim"): (
        "as capitais brasileiras que aderiram ao emissor nacional da NFS-e.",
        "as capitais do Brasil que já utilizam o emissor nacional.",
        "as capitais estaduais com emissor nacional ativo.",
    ),
    ("emissor_nacional", "nao"): (
        "as capitais brasileiras que ainda não aderiram ao emissor nacional.",
        "as capitais do Brasil que não utilizam o emissor nacional.",
        "as capitais estaduais fora do emissor nacional da NFS-e.",
    ),
    ("padrao_emissao_rfb", "sim"): (
        "as capitais brasileiras que adotam o padrão de emissão RFB.",
        "as capitais do Brasil que seguem o padrão RFB da NFS-e.",
        "as capitais estaduais com padrão de emissão RFB ativo.",
    ),
    ("padrao_emissao_rfb", "nao"): (
        "as capitais brasileiras que não adotam o padrão de emissão RFB.",
        "as capitais do Brasil fora do padrão RFB da NFS-e.",
        "as capitais estaduais que não seguem o padrão de emissão RFB.",
    ),
    ("aderente_man", "sim"): (
        "as capitais brasileiras que são aderentes ao MAN.",
        "as capitais do Brasil que aderiram ao MAN da NFS-e.",
        "as capitais estaduais participantes do MAN.",
    ),
    ("aderente_man", "nao"): (
        "as capitais brasileiras que não são aderentes ao MAN.",
        "as capitais do Brasil sem adesão ao MAN da NFS-e.",
        "as capitais estaduais fora do MAN.",
    ),
}
_TRAIN_CAP_METRIC_EXTRA: dict[tuple[str, str], tuple[str, str]] = {
    ("emissor_nacional", "sim"): (
        "Quais capitais do Brasil já adotaram o emissor nacional da NFS-e?",
        "Quero ver quais capitais estaduais usam o emissor nacional.",
    ),
    ("emissor_nacional", "nao"): (
        "Quais capitais do Brasil ainda não adotaram o emissor nacional da NFS-e?",
        "Quero ver quais capitais estaduais não usam o emissor nacional.",
    ),
    ("padrao_emissao_rfb", "sim"): (
        "Quais capitais do Brasil já adotam o padrão de emissão RFB?",
        "Quero ver quais capitais estaduais seguem o padrão RFB.",
    ),
    ("padrao_emissao_rfb", "nao"): (
        "Quais capitais do Brasil ainda não adotam o padrão de emissão RFB?",
        "Quero ver quais capitais estaduais não seguem o padrão RFB.",
    ),
    ("aderente_man", "sim"): (
        "Quais capitais do Brasil são aderentes ao MAN?",
        "Quero ver quais capitais estaduais aderiram ao MAN.",
    ),
    ("aderente_man", "nao"): (
        "Quais capitais do Brasil não são aderentes ao MAN?",
        "Quero ver quais capitais estaduais não aderiram ao MAN.",
    ),
}
TRAIN_CAPITALS_METRIC_TEMPLATES: dict[tuple[str, str], list[str]] = {
    pair: [
        f"{opening} {clause}"
        for opening in _TRAIN_CAP_OPENINGS
        for clause in _TRAIN_CAP_METRIC_CLAUSES[pair]
    ] + list(_TRAIN_CAP_METRIC_EXTRA[pair])
    for pair in METRIC_PAIRS
}

_TRAIN_CAP_BOTH_OPENINGS: tuple[str, ...] = ("Liste", "Mostre", "Consulte", "Traga", "Informe")
_TRAIN_CAP_BOTH_CLAUSES: dict[tuple[str, str], tuple[str, str]] = {
    ("emissor_nacional", "sim"): (
        "as capitais da região {regiao} que aderiram ao emissor nacional.",
        "as capitais do {regiao} que usam o emissor nacional da NFS-e.",
    ),
    ("emissor_nacional", "nao"): (
        "as capitais da região {regiao} que não aderiram ao emissor nacional.",
        "as capitais do {regiao} que ainda não usam o emissor nacional da NFS-e.",
    ),
    ("padrao_emissao_rfb", "sim"): (
        "as capitais da região {regiao} que seguem o padrão de emissão RFB.",
        "as capitais do {regiao} com adesão ao padrão RFB.",
    ),
    ("padrao_emissao_rfb", "nao"): (
        "as capitais da região {regiao} que não seguem o padrão de emissão RFB.",
        "as capitais do {regiao} sem adesão ao padrão RFB.",
    ),
    ("aderente_man", "sim"): (
        "as capitais da região {regiao} que são aderentes ao MAN.",
        "as capitais do {regiao} que aderiram ao MAN da NFS-e.",
    ),
    ("aderente_man", "nao"): (
        "as capitais da região {regiao} que não são aderentes ao MAN.",
        "as capitais do {regiao} sem adesão ao MAN da NFS-e.",
    ),
}
TRAIN_CAPITALS_BOTH_TEMPLATES: dict[tuple[str, str], list[str]] = {
    pair: [
        f"{opening} {clause}"
        for opening in _TRAIN_CAP_BOTH_OPENINGS
        for clause in _TRAIN_CAP_BOTH_CLAUSES[pair]
    ]
    for pair in METRIC_PAIRS
}

VAL_CAPITALS_ALL_TEMPLATES: list[str] = [
    "Quais são todas as capitais do Brasil e como está cada uma na NFS-e?",
    "Exiba a situação das 27 capitais brasileiras no emissor nacional.",
    "Me passe a lista geral de capitais na base da NFS-e nacional.",
    "Quero consultar o status da NFS-e para todas as capitais estaduais.",
    "Relacione todas as capitais do país com seus dados de NFS-e.",
    "Pode listar as capitais brasileiras presentes na base da NFS-e?",
    "Verifique o panorama da NFS-e em todas as capitais do Brasil.",
    "Gere a listagem das capitais estaduais no emissor nacional.",
    "Diga como estão todas as capitais brasileiras na NFS-e nacional.",
    "Puxe o cadastro das capitais brasileiras na NFS-e.",
]

VAL_CAPITALS_REGION_TEMPLATES: list[str] = [
    "Quais são as capitais da região {regiao} na base da NFS-e?",
    "Exiba o status da NFS-e das capitais da Região {regiao}.",
    "Me passe os dados das capitais do {regiao} no emissor nacional.",
    "Relacione as capitais localizadas no {regiao} com seus dados da NFS-e.",
]

VAL_CAPITALS_METRIC_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("emissor_nacional", "sim"): [
        "Exiba as capitais do Brasil que operam no emissor nacional.",
        "Relacione as capitais brasileiras integradas ao emissor nacional.",
        "Me diga quais capitais já estão no emissor nacional da NFS-e.",
        "Puxe as capitais estaduais que adotaram o emissor nacional.",
    ],
    ("emissor_nacional", "nao"): [
        "Exiba as capitais do Brasil que não operam no emissor nacional.",
        "Relacione as capitais brasileiras não integradas ao emissor nacional.",
        "Me diga quais capitais ainda estão fora do emissor nacional da NFS-e.",
        "Puxe as capitais estaduais que não adotaram o emissor nacional.",
    ],
    ("padrao_emissao_rfb", "sim"): [
        "Exiba as capitais do Brasil que operam no padrão de emissão RFB.",
        "Relacione as capitais brasileiras integradas ao padrão RFB.",
        "Me diga quais capitais seguem o padrão RFB na NFS-e.",
        "Puxe as capitais estaduais aderentes ao padrão RFB.",
    ],
    ("padrao_emissao_rfb", "nao"): [
        "Exiba as capitais do Brasil que não operam no padrão de emissão RFB.",
        "Relacione as capitais brasileiras fora do padrão RFB.",
        "Me diga quais capitais não seguem o padrão RFB na NFS-e.",
        "Puxe as capitais estaduais sem padrão de emissão RFB.",
    ],
    ("aderente_man", "sim"): [
        "Exiba as capitais do Brasil com adesão confirmada ao MAN.",
        "Relacione as capitais brasileiras integradas ao MAN.",
        "Me diga quais capitais aderiram ao MAN na NFS-e.",
        "Puxe as capitais estaduais que participam do MAN.",
    ],
    ("aderente_man", "nao"): [
        "Exiba as capitais do Brasil sem adesão confirmada ao MAN.",
        "Relacione as capitais brasileiras que não integram o MAN.",
        "Me diga quais capitais ficaram fora do MAN na NFS-e.",
        "Puxe as capitais estaduais que não participam do MAN.",
    ],
}

VAL_CAPITALS_BOTH_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("emissor_nacional", "sim"): [
        "Quais capitais da região {regiao} já operam no emissor nacional?",
        "Exiba as capitais do {regiao} integradas ao emissor nacional.",
    ],
    ("emissor_nacional", "nao"): [
        "Quais capitais da região {regiao} ainda não operam no emissor nacional?",
        "Exiba as capitais do {regiao} fora do emissor nacional.",
    ],
    ("padrao_emissao_rfb", "sim"): [
        "Quais capitais da região {regiao} seguem o padrão RFB?",
        "Exiba as capitais do {regiao} integradas ao padrão de emissão RFB.",
    ],
    ("padrao_emissao_rfb", "nao"): [
        "Quais capitais da região {regiao} não seguem o padrão RFB?",
        "Exiba as capitais do {regiao} fora do padrão de emissão RFB.",
    ],
    ("aderente_man", "sim"): [
        "Quais capitais da região {regiao} participam do MAN?",
        "Exiba as capitais do {regiao} com adesão ao MAN.",
    ],
    ("aderente_man", "nao"): [
        "Quais capitais da região {regiao} não participam do MAN?",
        "Exiba as capitais do {regiao} sem adesão ao MAN.",
    ],
}

TEST_CAPITALS_ALL_TEMPLATES: list[str] = [
    "Retorne todas as capitais brasileiras com seus registros da NFS-e.",
    "Mostre um quadro geral de todas as capitais na NFS-e nacional.",
    "Preciso da lista completa das capitais do Brasil na base da NFS-e.",
    "Qual a situação de adesão à NFS-e de cada capital brasileira?",
    "Detalhe todas as capitais estaduais no cadastro do emissor nacional.",
    "Forneça a relação de todas as capitais do Brasil na NFS-e.",
    "Quais dados de NFS-e constam para as 27 capitais brasileiras?",
    "Consulte em bloco todas as capitais brasileiras na NFS-e nacional.",
    "Liste o conjunto completo de capitais do país e sua adesão à NFS-e.",
    "Me traga a tabela de capitais brasileiras na NFS-e nacional.",
    "Cheque o status no emissor nacional para todas as capitais do Brasil.",
    "Quero o levantamento de todas as capitais estaduais na NFS-e.",
]

TEST_CAPITALS_REGION_TEMPLATES: list[str] = [
    "Retorne as capitais da região {regiao} com seus registros da NFS-e.",
    "Detalhe a adesão à NFS-e das capitais do {regiao}.",
    "Preciso da lista de capitais da Região {regiao} no emissor nacional.",
    "Forneça o status da NFS-e para todas as capitais do {regiao}.",
    "Cheque as capitais situadas na região {regiao} na base da NFS-e.",
]

TEST_CAPITALS_METRIC_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("emissor_nacional", "sim"): [
        "Retorne as capitais brasileiras que já usam o emissor nacional.",
        "Detalhe quais capitais do Brasil aderiram ao emissor nacional.",
        "Forneça a lista de capitais com adesão ao emissor nacional.",
        "Aponte as capitais estaduais presentes no emissor nacional.",
        "Quais capitais brasileiras constam como sim no emissor nacional?",
    ],
    ("emissor_nacional", "nao"): [
        "Retorne as capitais brasileiras que não usam o emissor nacional.",
        "Detalhe quais capitais do Brasil não aderiram ao emissor nacional.",
        "Forneça a lista de capitais sem adesão ao emissor nacional.",
        "Aponte as capitais estaduais ausentes do emissor nacional.",
        "Quais capitais brasileiras constam como não no emissor nacional?",
    ],
    ("padrao_emissao_rfb", "sim"): [
        "Retorne as capitais brasileiras que adotam o padrão RFB.",
        "Detalhe quais capitais do Brasil aderiram ao padrão de emissão RFB.",
        "Forneça a lista de capitais com adesão ao padrão RFB.",
        "Aponte as capitais estaduais que seguem o padrão RFB.",
        "Quais capitais brasileiras constam como sim no padrão RFB?",
    ],
    ("padrao_emissao_rfb", "nao"): [
        "Retorne as capitais brasileiras que não adotam o padrão RFB.",
        "Detalhe quais capitais do Brasil não aderiram ao padrão de emissão RFB.",
        "Forneça a lista de capitais sem adesão ao padrão RFB.",
        "Aponte as capitais estaduais que não seguem o padrão RFB.",
        "Quais capitais brasileiras constam como não no padrão RFB?",
    ],
    ("aderente_man", "sim"): [
        "Retorne as capitais brasileiras aderentes ao MAN.",
        "Detalhe quais capitais do Brasil aderiram ao MAN.",
        "Forneça a lista de capitais com adesão ao MAN.",
        "Aponte as capitais estaduais presentes no MAN.",
        "Quais capitais brasileiras constam como sim no MAN?",
    ],
    ("aderente_man", "nao"): [
        "Retorne as capitais brasileiras não aderentes ao MAN.",
        "Detalhe quais capitais do Brasil não aderiram ao MAN.",
        "Forneça a lista de capitais sem adesão ao MAN.",
        "Aponte as capitais estaduais ausentes do MAN.",
        "Quais capitais brasileiras constam como não no MAN?",
    ],
}

TEST_CAPITALS_BOTH_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("emissor_nacional", "sim"): [
        "Retorne as capitais do {regiao} que já aderiram ao emissor nacional.",
        "Aponte quais capitais na Região {regiao} utilizam o emissor nacional.",
    ],
    ("emissor_nacional", "nao"): [
        "Retorne as capitais do {regiao} que ainda não aderiram ao emissor nacional.",
        "Aponte quais capitais na Região {regiao} não utilizam o emissor nacional.",
    ],
    ("padrao_emissao_rfb", "sim"): [
        "Retorne as capitais do {regiao} que já aderiram ao padrão RFB.",
        "Aponte quais capitais na Região {regiao} utilizam o padrão de emissão RFB.",
    ],
    ("padrao_emissao_rfb", "nao"): [
        "Retorne as capitais do {regiao} que ainda não aderiram ao padrão RFB.",
        "Aponte quais capitais na Região {regiao} não utilizam o padrão de emissão RFB.",
    ],
    ("aderente_man", "sim"): [
        "Retorne as capitais do {regiao} aderentes ao MAN.",
        "Aponte quais capitais na Região {regiao} constam como aderentes ao MAN.",
    ],
    ("aderente_man", "nao"): [
        "Retorne as capitais do {regiao} sem adesão ao MAN.",
        "Aponte quais capitais na Região {regiao} não constam como aderentes ao MAN.",
    ],
}

CHALLENGE_CAPITALS_ALL_TEMPLATES: list[str] = [
    "Quero ver o status de todas as capitais do Brasil na NFS-e.",
    "Me mostra todas as capitais brasileiras e a situação no emissor nacional.",
    "Consulta geral das capitais estaduais na NFS-e nacional.",
    "Como está cada capital brasileira no cadastro da NFS-e?",
]

CHALLENGE_CAPITALS_REGION_TEMPLATES: list[str] = [
    "Quero ver o status das capitais do {regiao} na NFS-e nacional.",
    "Me mostra as capitais da região {regiao} no cadastro da NFS-e.",
]

CHALLENGE_CAPITALS_METRIC_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("emissor_nacional", "sim"): [
        "Me diga quais capitais brasileiras já estão emitindo pelo emissor nacional.",
        "Quais capitais do país aderiram ao emissor nacional?",
    ],
    ("emissor_nacional", "nao"): [
        "Me diga quais capitais brasileiras ainda não estão no emissor nacional.",
        "Quais capitais do país ficaram fora do emissor nacional?",
    ],
    ("padrao_emissao_rfb", "sim"): [
        "Me diga quais capitais brasileiras já seguem o padrão de emissão RFB.",
        "Quais capitais do país adotam o padrão RFB?",
    ],
    ("padrao_emissao_rfb", "nao"): [
        "Me diga quais capitais brasileiras não seguem o padrão de emissão RFB.",
        "Quais capitais do país ainda não adotam o padrão RFB?",
    ],
    ("aderente_man", "sim"): [
        "Me diga quais capitais brasileiras aderiram ao MAN.",
        "Quais capitais do país constam como aderentes ao MAN?",
    ],
    ("aderente_man", "nao"): [
        "Me diga quais capitais brasileiras ainda não aderiram ao MAN.",
        "Quais capitais do país estão fora do MAN?",
    ],
}

CHALLENGE_CAPITALS_BOTH_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("emissor_nacional", "sim"): [
        "No {regiao}, quais capitais já aderiram ao emissor nacional da NFS-e?",
    ],
    ("emissor_nacional", "nao"): [
        "No {regiao}, quais capitais ainda não aderiram ao emissor nacional da NFS-e?",
    ],
    ("padrao_emissao_rfb", "sim"): [
        "No {regiao}, quais capitais adotam o padrão RFB da NFS-e?",
    ],
    ("padrao_emissao_rfb", "nao"): [
        "No {regiao}, quais capitais não adotam o padrão RFB da NFS-e?",
    ],
    ("aderente_man", "sim"): [
        "No {regiao}, quais capitais são aderentes ao MAN?",
    ],
    ("aderente_man", "nao"): [
        "No {regiao}, quais capitais não são aderentes ao MAN?",
    ],
}

# ---------------------------------------------------------------------------
# 9. Hard-negative out-of-scope templates (strictly disjoint across all 4 splits)
#    Every question targets information NOT present in any LookupTools method
#    (ISS tax rates, digital certificates, weather, operational how-to, portal
#    credentials, demographics/GDP/politics, ICMS/NF-e/MEI/CNAE, state IBGE).
# ---------------------------------------------------------------------------
TRAIN_OOS_CITY_UF_TEMPLATES: list[str] = [
    # ISS tax rates & fiscal rules
    "Qual é a alíquota de ISS para serviços de TI em {city}/{uf}?",
    "Quanto se paga de ISS para consultoria empresarial em {city} - {uf}?",
    "Qual a alíquota mínima de ISS praticada pela prefeitura de {city} ({uf})?",
    "Existe retenção de ISS na fonte para obras em {city}, {state_name}?",
    "Qual o código de serviço da LC 116 usado para médicos em {city}/{uf}?",
    "Como solicitar isenção de ISS para MEI na prefeitura de {city} - {uf}?",
    # Digital certificates, portal & operational NFS-e
    "Preciso de certificado digital A1 ou A3 para emitir NFS-e em {city}/{uf}?",
    "A prefeitura de {city} ({uf}) exige e-CNPJ para emissão de nota fiscal de serviço?",
    "Qual o prazo máximo para cancelar uma NFS-e emitida em {city} - {uf}?",
    "Como recuperar a senha do portal da NFS-e da prefeitura de {city} {in_state}?",
    "Qual o passo a passo para emitir uma NFS-e de substituição em {city}, {uf}?",
    "Como gerar o XML e imprimir o DANFSE no sistema de {city}/{uf}?",
    "Onde faço o credenciamento da minha empresa para emitir NFS-e em {city} ({state_name})?",
    "Qual o telefone de suporte tributário da prefeitura de {city} - {state_name}?",
    "Qual o valor da multa por atraso no pagamento do ISS em {city} ({uf})?",
    "Como converter um RPS em NFS-e no portal de {city}/{uf}?",
    # Weather, demographics, geography & politics
    "Qual a previsão do tempo em {city}/{uf} hoje?",
    "Vai chover em {city} - {uf} neste fim de semana?",
    "Qual é a temperatura atual em {city} ({uf})?",
    "Qual é a população estimada de {city}, {state_name}?",
    "Qual o PIB municipal de {city} {in_state}?",
    "Quem é o prefeito atual de {city}/{uf}?",
    "Qual o código DDD telefônico de {city} - {uf}?",
    "Qual o CEP do centro comercial de {city} ({uf})?",
    "Quais são os feriados municipais de {city}, {uf} neste ano?",
    "Qual o endereço da sede da prefeitura de {city} ({state_name})?",
]

TRAIN_OOS_CITY_ONLY_TEMPLATES: list[str] = [
    "Qual a alíquota de ISS para construção civil em {city}?",
    "Preciso de certificado digital A3 para emitir nota fiscal em {city}?",
    "Qual a previsão do tempo em {city} amanhã?",
    "Quantos habitantes tem a cidade de {city}?",
    "Como abrir um MEI na prefeitura de {city}?",
    "Qual o prazo para cancelar uma nota fiscal de serviço em {city}?",
    "Quem é o prefeito de {city} atualmente?",
    "Qual o CNAE mais indicado para prestadores de TI em {city}?",
]

TRAIN_OOS_STATE_TEMPLATES: list[str] = [
    "Qual é a alíquota padrão de ICMS no estado {uf}?",
    "Qual é o código IBGE do estado {of_state}?",
    "Qual a população total {of_state} segundo o último censo?",
    "Quem é o governador atual {of_state}?",
    "Qual a previsão do tempo {in_state} para os próximos dias?",
    "Qual é o PIB anual {of_state}?",
]

TRAIN_OOS_REGION_CAPITAL_TEMPLATES: list[str] = [
    "Qual é a população total da região {regiao}?",
    "Qual o PIB combinado dos estados da região {regiao}?",
    "Como está o clima nas capitais da região {regiao} hoje?",
    "Quais são os 5 estados mais populosos da região {regiao}?",
    "Qual a alíquota média de ICMS nos estados do {regiao}?",
    "Qual é a capital mais populosa da região {regiao}?",
    "Quais estados do {regiao} têm o maior IDH?",
    "Compare a temperatura média das capitais da região {regiao}.",
]

TRAIN_OOS_STATIC_QUESTIONS: list[str] = [
    "Qual a diferença entre NF-e, NFC-e e NFS-e?",
    "Como funciona o enquadramento no Simples Nacional para prestadores de serviço?",
    "Qual o limite de faturamento anual do MEI no Brasil?",
    "Como instalar um certificado digital A1 no Windows para emitir nota fiscal?",
    "O que é o RPS e quando ele precisa ser convertido em NFS-e?",
    "Qual o prazo para substituir uma NFS-e emitida com valor errado?",
    "Como calcular o ISS devido no Anexo III do Simples Nacional?",
    "Quais documentos preciso para emitir um certificado e-CNPJ A3?",
    "O que muda na NFS-e com a Reforma Tributária do IBS e da CBS?",
    "Como consultar a situação cadastral de um CNPJ na Receita Federal?",
    "Qual a diferença entre alíquota efetiva e alíquota nominal do Simples Nacional?",
    "Como configurar a autenticação mTLS na API da NFS-e nacional?",
    "O que significa o código de tributação nacional da NFS-e?",
    "Posso emitir NFS-e sem certificado digital usando apenas login Gov.br?",
    "Qual o prazo de guarda obrigatória dos arquivos XML de NFS-e?",
    "Como preencher o campo de retenção de IRRF e INSS na NFS-e?",
    "Qual a multa por emitir nota fiscal de serviço fora do prazo?",
    "Qual é a diferença entre DANFSE e arquivo XML assinado?",
    "Como validar um XML de NFS-e contra o esquema XSD oficial?",
    "O MEI é obrigado a emitir NFS-e para pessoa física?",
    "Qual o horário de funcionamento do atendimento da Receita Federal?",
    "Como cancelar uma guia DAS paga em duplicidade?",
    "Quais atividades de serviço exigem registro no conselho de classe?",
    "Como emitir certidão negativa de débitos municipais pela internet?",
    "Qual a cotação do dólar hoje no Brasil?",
    "Quais são os 5 estados mais populosos do Brasil?",
    "Quais são os 3 estados com maior PIB do país?",
    "Compare a população de todas as capitais brasileiras.",
    "Qual a temperatura média anual nas capitais do Brasil?",
    "Quem criou o layout do padrão ABRASF de nota fiscal de serviço?",
    "Como gerar a guia de recolhimento do ISS mensal?",
    "Qual o procedimento para cadastrar um contador no portal Gov.br?",
    "Como corrigir o tomador de serviço em uma NFS-e já autorizada?",
    "Qual é o limite de dedução de materiais na base de cálculo do ISS?",
    "O que é substituição tributária no ISS?",
    "Como saber qual código CNAE devo colocar no meu CNPJ?",
    "Qual a diferença entre certificado digital em nuvem e token USB?",
    "Como renovar um certificado digital A1 vencido?",
    "Qual a alíquota máxima de ISS permitida pela Constituição Federal?",
    "Quando uma prestação de serviço tem o ISS devido no local do tomador?",
]

VAL_OOS_CITY_UF_TEMPLATES: list[str] = [
    "Qual a taxa de ISS cobrada para serviços contábeis em {city}/{uf}?",
    "A emissão de NFS-e em {city} - {uf} requer certificado digital A1?",
    "Como está o tempo agora em {city} ({uf})?",
    "Quantos moradores vivem em {city}, {state_name}?",
    "Onde consigo o manual de cancelamento de NFS-e de {city} {in_state}?",
    "Qual o horário de atendimento da secretaria de fazenda de {city}/{uf}?",
    "Qual é o valor do IPTU médio em {city} - {uf}?",
    "Como emitir segunda via da guia de ISS em {city} ({state_name})?",
]

VAL_OOS_CITY_ONLY_TEMPLATES: list[str] = [
    "Qual a temperatura máxima prevista para {city} hoje?",
    "Qual a alíquota de ISS cobrada para clínicas médicas em {city}?",
    "Como agendar atendimento presencial na prefeitura de {city}?",
    "Qual o número de habitantes do município de {city}?",
]

VAL_OOS_STATE_TEMPLATES: list[str] = [
    "Qual o valor da alíquota interna de ICMS {in_state}?",
    "Qual a área territorial em km² do estado {uf}?",
    "Qual é o código numérico do IBGE para o estado {of_state}?",
    "Quem governa {state_name} neste mandato?",
]

VAL_OOS_REGION_CAPITAL_TEMPLATES: list[str] = [
    "Qual é a previsão climática desta semana na região {regiao}?",
    "Qual o tamanho da população residente no {regiao}?",
    "Quais os 3 estados com maior PIB da região {regiao}?",
    "Qual é a densidade demográfica das capitais do {regiao}?",
]

VAL_OOS_STATIC_QUESTIONS: list[str] = [
    "Como emitir uma carta de correção para NFS-e?",
    "Qual o preço médio de um certificado digital e-CNPJ A1?",
    "Como calcular o Fator R do Simples Nacional para prestadores de serviço?",
    "Quando o tomador precisa reter PIS, COFINS e CSLL na NFS-e?",
    "O que fazer quando a assinatura digital do XML da NFS-e dá erro?",
    "Qual a diferença entre inscrição municipal e inscrição estadual?",
    "Como dar baixa em um CNPJ MEI pelo Portal do Empreendedor?",
    "Qual a taxa Selic atual definida pelo Banco Central?",
    "Quais são os 10 estados com maior população no Brasil?",
    "Qual capital brasileira tem a maior área territorial?",
    "Como importar arquivos XML de NFS-e no Excel?",
    "Qual o vencimento mensal do DAS para microempreendedores individuais?",
]

TEST_OOS_CITY_UF_TEMPLATES: list[str] = [
    "Qual o percentual de ISS aplicado a engenharia em {city}/{uf}?",
    "É obrigatório usar certificado A3 para emitir nota de serviço em {city} - {uf}?",
    "Vai fazer calor em {city} ({uf}) amanhã?",
    "Qual o número de eleitores registrados em {city}, {state_name}?",
    "Como cadastrar usuário e senha no sistema de NFS-e de {city} {in_state}?",
    "Qual o prazo legal para substituir uma NFS-e em {city}/{uf}?",
    "Qual a distância rodoviária até {city} - {uf}?",
    "Onde protocolo um pedido de restituição de ISS em {city} ({state_name})?",
]

TEST_OOS_CITY_ONLY_TEMPLATES: list[str] = [
    "Qual a umidade do ar hoje em {city}?",
    "Quanto é o ISS para serviços jurídicos em {city}?",
    "Como tirar certidão negativa na prefeitura de {city}?",
    "Qual o PIB per capita de {city}?",
]

TEST_OOS_STATE_TEMPLATES: list[str] = [
    "Qual a alíquota modal de ICMS praticada em {uf}?",
    "Qual o fuso horário oficial {of_state}?",
    "Informe o código de UF do IBGE correspondente a {state_name}.",
    "Quantos habitantes moram {in_state}?",
]

TEST_OOS_REGION_CAPITAL_TEMPLATES: list[str] = [
    "Qual é a estação chuvosa típica na região {regiao}?",
    "Qual o PIB per capita médio do {regiao}?",
    "Liste os 4 estados mais populosos da região {regiao}.",
    "Qual capital do {regiao} recebe mais turistas por ano?",
]

TEST_OOS_STATIC_QUESTIONS: list[str] = [
    "Como emitir uma NF-e de venda de mercadorias pela SEFAZ?",
    "Qual a validade de um certificado digital A3 em cartão?",
    "Como funciona a tributação do Lucro Presumido para prestadores de serviço?",
    "Posso cancelar uma NFS-e depois que o ISS já foi pago?",
    "Qual o código de erro E160 na transmissão de lote RPS?",
    "Como obter o código de acesso do Simples Nacional?",
    "O prestador autônomo pessoa física pode emitir NFS-e avulsa?",
    "Qual o valor do salário mínimo vigente no Brasil?",
    "Quais são os 5 estados com maior território no Brasil?",
    "Qual capital brasileira fica em maior altitude?",
    "Como integrar a emissão de NFS-e via webhook em Python?",
    "Quais impostos incidem sobre a prestação de serviços médicos?",
]

# Preserve the original 12 challenge out-of-scope questions verbatim for continuity,
# and add challenge-only hard negatives anchored on held-out test cities/states/regions.
CHALLENGE_OUT_OF_SCOPE_QUESTIONS: list[str] = [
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

CHALLENGE_OOS_CITY_UF_TEMPLATES: list[str] = [
    "Me diga a alíquota de ISS de {city}/{uf} para desenvolvimento de software.",
    "Preciso de token A3 para acessar o portal de NFS-e de {city} - {uf}?",
    "Qual a previsão de chuva para {city} ({uf}) esta semana?",
    "Quantas pessoas moram atualmente em {city}, {state_name}?",
    "Como faço para reemitir a guia de ISS atrasada em {city} {in_state}?",
]

CHALLENGE_OOS_CITY_ONLY_TEMPLATES: list[str] = [
    "Qual a taxa de ISS praticada na prefeitura de {city}?",
    "Qual a previsão meteorológica para {city} hoje?",
]

CHALLENGE_OOS_STATE_TEMPLATES: list[str] = [
    "Qual a alíquota de ICMS interestadual saindo {of_state}?",
    "Qual é o código estadual do IBGE para {state_name}?",
]

CHALLENGE_OOS_REGION_CAPITAL_TEMPLATES: list[str] = [
    "Qual o clima previsto para as capitais do {regiao} no fim de semana?",
    "Quais os 3 estados mais ricos da região {regiao} pelo PIB?",
]


def _state_fields(uf: str) -> dict[str, str]:
    clean = uf.strip().upper()
    info = STATE_INFO.get(clean)
    if info is None:
        return {"uf": clean, "state_name": clean, "in_state": f"em {clean}", "of_state": f"de {clean}"}
    return {"uf": clean, "state_name": info["name"], "in_state": info["em"], "of_state": info["de"]}


def _hash_key(*parts: object) -> str:
    joined = "|".join(str(part) for part in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _select_test_states(df: pd.DataFrame) -> tuple[list[str], set[str]]:
    states = sorted(df["uf"].dropna().str.strip().str.upper().unique())
    if not states:
        raise ValueError("Cannot build examples without any states")
    test_states = {uf for uf in states if int(hashlib.sha256(uf.encode()).hexdigest()[:8], 16) % 5 == 0}
    if not test_states:
        test_states = {states[-1]}
    return states, test_states


def _split_states(df: pd.DataFrame) -> tuple[list[str], list[str], list[str], list[str]]:
    states, test_states = _select_test_states(df)
    remaining_states = [uf for uf in states if uf not in test_states]
    validation_states = {
        uf for uf in remaining_states
        if int(hashlib.sha256(f"validation:{uf}".encode()).hexdigest()[:8], 16) % 5 == 0
    }
    if len(remaining_states) >= 2:
        if not validation_states:
            validation_states = {
                min(remaining_states, key=lambda uf: hashlib.sha256(f"validation:{uf}".encode()).hexdigest())
            }
        if len(validation_states) == len(remaining_states):
            validation_states.remove(
                max(validation_states, key=lambda uf: hashlib.sha256(f"validation:{uf}".encode()).hexdigest())
            )
    train_states = sorted(set(states) - test_states - validation_states)
    return states, sorted(test_states), sorted(validation_states), train_states


def _clean_ibge(value) -> str | None:
    if pd.isna(value):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        text = str(int(value))
    else:
        text = str(value).strip()
    return text if text else None


def _state_city_records(lookup: LookupTools, ufs: list[str]) -> dict[str, list[dict]]:
    has_ibge = "codigo_ibge" in lookup.df.columns
    by_uf: dict[str, list[dict]] = {}
    for uf in sorted(ufs):
        records = []
        for _, row in lookup.state_rows(uf).iterrows():
            city = str(row["municipio"]).strip()
            if not city:
                continue
            ibge = _clean_ibge(row["codigo_ibge"]) if has_ibge else None
            records.append({"city": city, "uf": uf, "ibge": ibge})
        by_uf[uf] = records
    return by_uf


def _sample_cities_stratified(
    by_uf: dict[str, list[dict]],
    limit: int,
    *,
    salt: str,
    require_ibge: bool = False,
    unique_city_names: bool = False,
) -> list[dict]:
    """Deterministically sample cities across all available UFs without starving small states."""
    if limit <= 0 or not by_uf:
        return []
    queues: dict[str, list[dict]] = {}
    for uf in sorted(by_uf):
        items = [r for r in by_uf[uf] if (not require_ibge or r["ibge"] is not None)]
        items.sort(key=lambda r: _hash_key(salt, uf, r["city"], r["ibge"] or ""))
        if items:
            queues[uf] = items
    if not queues:
        return []

    selected: list[dict] = []
    seen_names: set[str] = set()
    # First pass: take one city per UF round-robin so every state (even 1-city DF) is represented.
    ufs_order = sorted(queues, key=lambda uf: _hash_key(salt, "uf_order", uf))
    cursor = {uf: 0 for uf in ufs_order}
    progressed = True
    while len(selected) < limit and progressed:
        progressed = False
        for uf in ufs_order:
            if len(selected) >= limit:
                break
            q = queues[uf]
            while cursor[uf] < len(q):
                cand = q[cursor[uf]]
                cursor[uf] += 1
                if unique_city_names and cand["city"] in seen_names:
                    continue
                selected.append(cand)
                seen_names.add(cand["city"])
                progressed = True
                break
    return selected


def _dedup_and_cap(rows: list[dict], limit: int, *, salt: str) -> list[dict]:
    """Deduplicate by exact question text and deterministically select up to ``limit`` rows."""
    seen: set[str] = set()
    unique: list[dict] = []
    for row in rows:
        q = row["question"]
        if q not in seen:
            seen.add(q)
            unique.append(row)
    if len(unique) <= limit:
        return unique
    ranked = sorted(unique, key=lambda r: _hash_key(salt, r["task"], r["question"]))
    return ranked[:limit]


def _make_row(split: str, task: str, question: str, expected: dict | None, uf: str | None) -> dict:
    return {
        "split": split,
        "task": task,
        "question": question,
        "expected": expected,
        "uf": uf,
    }


def _build_city_examples(
    split: str,
    task: str,
    by_uf: dict[str, list[dict]],
    templates: list[str],
    limit: int,
) -> list[dict]:
    cities = _sample_cities_stratified(by_uf, limit, salt=f"{split}:city")
    rows: list[dict] = []
    for idx, rec in enumerate(cities):
        template = templates[idx % len(templates)]
        fields = {"city": rec["city"], **_state_fields(rec["uf"])}
        rows.append(_make_row(
            split,
            task,
            template.format(**fields),
            {"function": "get_municipality_info", "arguments": {"municipio": rec["city"], "uf": rec["uf"]}},
            rec["uf"],
        ))
    return _dedup_and_cap(rows, limit, salt=f"{split}:city:cap")


def _build_ibge_examples(
    split: str,
    task: str,
    by_uf: dict[str, list[dict]],
    templates: list[str],
    limit: int,
) -> list[dict]:
    cities = _sample_cities_stratified(by_uf, limit, salt=f"{split}:ibge", require_ibge=True)
    rows: list[dict] = []
    for idx, rec in enumerate(cities):
        template = templates[idx % len(templates)]
        rows.append(_make_row(
            split,
            task,
            template.format(ibge=rec["ibge"]),
            {"function": "get_municipality_by_ibge", "arguments": {"codigo_ibge": rec["ibge"]}},
            rec["uf"],
        ))
    return _dedup_and_cap(rows, limit, salt=f"{split}:ibge:cap")


def _build_search_examples(
    split: str,
    task: str,
    by_uf: dict[str, list[dict]],
    templates: list[str],
    limit: int,
) -> list[dict]:
    cities = _sample_cities_stratified(by_uf, limit, salt=f"{split}:search", unique_city_names=True)
    rows: list[dict] = []
    for idx, rec in enumerate(cities):
        template = templates[idx % len(templates)]
        rows.append(_make_row(
            split,
            task,
            template.format(city=rec["city"]),
            {"function": "search_municipality", "arguments": {"municipio": rec["city"]}},
            rec["uf"],
        ))
    return _dedup_and_cap(rows, limit, salt=f"{split}:search:cap")


def _build_state_examples(
    split: str,
    task: str,
    ufs: list[str],
    templates: list[str],
    limit: int,
) -> list[dict]:
    if not ufs:
        return []
    candidates: list[dict] = []
    for uf in sorted(ufs):
        fields = _state_fields(uf)
        for template in templates:
            candidates.append(_make_row(
                split,
                task,
                template.format(**fields),
                {"function": "get_state_statistics", "arguments": {"uf": uf}},
                uf,
            ))
    return _dedup_and_cap(candidates, limit, salt=f"{split}:state:cap")


def _build_region_examples(
    split: str,
    task: str,
    region_templates: list[str],
    national_templates: list[str],
    limit: int,
) -> list[dict]:
    # Give Brasil ~17-20% of region_statistics and split the remainder evenly across all 5 regions.
    national_target = min(len(national_templates), max(1, round(limit / 6)))
    regional_total = max(0, limit - national_target)
    per_region_base, remainder = divmod(regional_total, len(REGIONS))

    rows: list[dict] = []
    for idx, region in enumerate(REGIONS):
        reg_limit = per_region_base + (1 if idx < remainder else 0)
        reg_candidates = [
            _make_row(
                split,
                task,
                template.format(regiao=region),
                {"function": "get_region_statistics", "arguments": {"regiao": region}},
                None,
            )
            for template in region_templates
        ]
        rows.extend(_dedup_and_cap(reg_candidates, reg_limit, salt=f"{split}:region:{region}"))

    nat_candidates = [
        _make_row(
            split,
            task,
            template,
            {"function": "get_region_statistics", "arguments": {"regiao": "Brasil"}},
            None,
        )
        for template in national_templates
    ]
    rows.extend(_dedup_and_cap(nat_candidates, national_target, salt=f"{split}:region:Brasil"))
    return _dedup_and_cap(rows, limit, salt=f"{split}:region:cap")


def _build_list_examples(
    split: str,
    task: str,
    ufs: list[str],
    templates_by_pair: dict[tuple[str, str], list[str]],
    limit: int,
) -> list[dict]:
    if not ufs:
        return []
    base_per_pair, remainder = divmod(limit, len(FILTER_PAIRS))
    rows: list[dict] = []
    for idx, pair in enumerate(FILTER_PAIRS):
        criterio, valor = pair
        pair_target = base_per_pair + (1 if idx < remainder else 0)
        pair_candidates: list[dict] = []
        for uf in sorted(ufs):
            fields = _state_fields(uf)
            for template in templates_by_pair[pair]:
                pair_candidates.append(_make_row(
                    split,
                    task,
                    template.format(**fields),
                    {
                        "function": "list_municipalities",
                        "arguments": {"uf": uf, "criterio": criterio, "valor": valor},
                    },
                    uf,
                ))
        rows.extend(_dedup_and_cap(pair_candidates, pair_target, salt=f"{split}:list:{criterio}:{valor}"))
    return _dedup_and_cap(rows, limit, salt=f"{split}:list:cap")


def _build_rank_examples(
    split: str,
    task: str,
    national_templates: dict[tuple[str, str], list[str]],
    regional_templates: dict[tuple[str, str], list[str]],
    limit: int,
) -> list[dict]:
    nat_target = limit // 2
    reg_target = limit - nat_target

    nat_candidates: list[dict] = []
    for criterio, ordem in RANK_PAIRS:
        for limite in NATIONAL_RANK_LIMITS:
            for template in national_templates[(criterio, ordem)]:
                nat_candidates.append(_make_row(
                    split,
                    task,
                    template.format(limite=limite),
                    {
                        "function": "rank_states",
                        "arguments": {"criterio": criterio, "ordem": ordem, "limite": limite},
                    },
                    None,
                ))

    reg_candidates: list[dict] = []
    for criterio, ordem in RANK_PAIRS:
        for regiao in REGIONS:
            for limite in REGION_RANK_LIMITS[regiao]:
                for template in regional_templates[(criterio, ordem)]:
                    reg_candidates.append(_make_row(
                        split,
                        task,
                        template.format(limite=limite, regiao=regiao),
                        {
                            "function": "rank_states",
                            "arguments": {
                                "criterio": criterio,
                                "ordem": ordem,
                                "limite": limite,
                                "regiao": regiao,
                            },
                        },
                        None,
                    ))

    selected = _dedup_and_cap(nat_candidates, nat_target, salt=f"{split}:rank:nat")
    selected.extend(_dedup_and_cap(reg_candidates, reg_target, salt=f"{split}:rank:reg"))
    return _dedup_and_cap(selected, limit, salt=f"{split}:rank:cap")


def _build_capitals_examples(
    split: str,
    task: str,
    all_templates: list[str],
    region_templates: list[str],
    metric_templates: dict[tuple[str, str], list[str]],
    both_templates: dict[tuple[str, str], list[str]],
    targets: tuple[int, int, int, int],
) -> list[dict]:
    n_all, n_reg, n_metric, n_both = targets

    all_candidates = [
        _make_row(split, task, template, {"function": "list_capitals", "arguments": {}}, None)
        for template in all_templates
    ]
    reg_candidates = [
        _make_row(
            split,
            task,
            template.format(regiao=regiao),
            {"function": "list_capitals", "arguments": {"regiao": regiao}},
            None,
        )
        for regiao in REGIONS
        for template in region_templates
    ]
    metric_candidates = [
        _make_row(
            split,
            task,
            template,
            {"function": "list_capitals", "arguments": {"criterio": criterio, "valor": valor}},
            None,
        )
        for criterio, valor in METRIC_PAIRS
        for template in metric_templates[(criterio, valor)]
    ]
    both_candidates = [
        _make_row(
            split,
            task,
            template.format(regiao=regiao),
            {
                "function": "list_capitals",
                "arguments": {"regiao": regiao, "criterio": criterio, "valor": valor},
            },
            None,
        )
        for regiao in REGIONS
        for criterio, valor in METRIC_PAIRS
        for template in both_templates[(criterio, valor)]
    ]

    selected: list[dict] = []
    selected.extend(_dedup_and_cap(all_candidates, n_all, salt=f"{split}:cap:all"))
    selected.extend(_dedup_and_cap(reg_candidates, n_reg, salt=f"{split}:cap:reg"))
    selected.extend(_dedup_and_cap(metric_candidates, n_metric, salt=f"{split}:cap:metric"))
    selected.extend(_dedup_and_cap(both_candidates, n_both, salt=f"{split}:cap:both"))
    return _dedup_and_cap(selected, sum(targets), salt=f"{split}:cap:total")


def _build_oos_examples(
    split: str,
    by_uf: dict[str, list[dict]],
    ufs: list[str],
    city_uf_templates: list[str],
    city_only_templates: list[str],
    state_templates: list[str],
    region_templates: list[str],
    static_questions: list[str],
    limit: int,
) -> list[dict]:
    # Allocate budget across hard-negative families while filling any shortfall from city+UF.
    static_rows = [
        _make_row(split, "out_of_scope", question, None, None)
        for question in static_questions
    ]
    region_rows = [
        _make_row(split, "out_of_scope", template.format(regiao=regiao), None, None)
        for regiao in REGIONS
        for template in region_templates
    ]
    state_rows = [
        _make_row(split, "out_of_scope", template.format(**_state_fields(uf)), None, uf)
        for uf in sorted(ufs)
        for template in state_templates
    ]

    static_quota = min(len(static_rows), max(1, round(limit * 0.08)))
    region_quota = min(len(region_rows), max(1, round(limit * 0.08)))
    state_quota = min(len(state_rows), max(1, round(limit * 0.10))) if ufs else 0
    city_only_quota = max(1, round(limit * 0.12)) if by_uf else 0
    city_uf_quota = max(0, limit - static_quota - region_quota - state_quota - city_only_quota)

    selected: list[dict] = []
    selected.extend(_dedup_and_cap(static_rows, static_quota, salt=f"{split}:oos:static"))
    selected.extend(_dedup_and_cap(region_rows, region_quota, salt=f"{split}:oos:region"))
    selected.extend(_dedup_and_cap(state_rows, state_quota, salt=f"{split}:oos:state"))

    if by_uf and city_only_templates:
        city_only_samples = _sample_cities_stratified(
            by_uf, city_only_quota, salt=f"{split}:oos:city_only", unique_city_names=True
        )
        city_only_rows = [
            _make_row(
                split,
                "out_of_scope",
                city_only_templates[idx % len(city_only_templates)].format(city=rec["city"]),
                None,
                rec["uf"],
            )
            for idx, rec in enumerate(city_only_samples)
        ]
        selected.extend(_dedup_and_cap(city_only_rows, city_only_quota, salt=f"{split}:oos:city_only:cap"))

    # Fill remaining budget with city+UF / city+state hard negatives.
    remaining = max(0, limit - len(selected))
    if by_uf and city_uf_templates and remaining > 0:
        city_uf_samples = _sample_cities_stratified(by_uf, remaining, salt=f"{split}:oos:city_uf")
        city_uf_rows = [
            _make_row(
                split,
                "out_of_scope",
                city_uf_templates[idx % len(city_uf_templates)].format(
                    city=rec["city"], **_state_fields(rec["uf"])
                ),
                None,
                rec["uf"],
            )
            for idx, rec in enumerate(city_uf_samples)
        ]
        # On tiny datasets with fewer cities than remaining, also cycle templates across available cities.
        if len(city_uf_rows) < remaining:
            all_cities = [rec for uf in sorted(by_uf) for rec in by_uf[uf]]
            for rec in all_cities:
                fields = {"city": rec["city"], **_state_fields(rec["uf"])}
                for template in city_uf_templates:
                    city_uf_rows.append(_make_row(
                        split, "out_of_scope", template.format(**fields), None, rec["uf"]
                    ))
        selected.extend(_dedup_and_cap(city_uf_rows, remaining, salt=f"{split}:oos:city_uf:cap"))

    return _dedup_and_cap(selected, limit, salt=f"{split}:oos:total")


def _split_config(split: str) -> dict:
    if split == "train_candidate":
        return {
            "city": TRAIN_CITY_TEMPLATES,
            "ibge": TRAIN_IBGE_TEMPLATES,
            "search": TRAIN_SEARCH_TEMPLATES,
            "state": TRAIN_STATE_TEMPLATES,
            "region": TRAIN_REGION_TEMPLATES,
            "national": TRAIN_NATIONAL_TEMPLATES,
            "list": TRAIN_LIST_TEMPLATES,
            "rank_nat": TRAIN_RANK_NATIONAL_TEMPLATES,
            "rank_reg": TRAIN_RANK_REGIONAL_TEMPLATES,
            "cap_all": TRAIN_CAPITALS_ALL_TEMPLATES,
            "cap_reg": TRAIN_CAPITALS_REGION_TEMPLATES,
            "cap_metric": TRAIN_CAPITALS_METRIC_TEMPLATES,
            "cap_both": TRAIN_CAPITALS_BOTH_TEMPLATES,
            "cap_targets": (64, 140, 156, 280),
            "oos_city_uf": TRAIN_OOS_CITY_UF_TEMPLATES,
            "oos_city_only": TRAIN_OOS_CITY_ONLY_TEMPLATES,
            "oos_state": TRAIN_OOS_STATE_TEMPLATES,
            "oos_region": TRAIN_OOS_REGION_CAPITAL_TEMPLATES,
            "oos_static": TRAIN_OOS_STATIC_QUESTIONS,
        }
    if split == "validation":
        return {
            "city": VAL_CITY_TEMPLATES,
            "ibge": VAL_IBGE_TEMPLATES,
            "search": VAL_SEARCH_TEMPLATES,
            "state": VAL_STATE_TEMPLATES,
            "region": VAL_REGION_TEMPLATES,
            "national": VAL_NATIONAL_TEMPLATES,
            "list": VAL_LIST_TEMPLATES,
            "rank_nat": VAL_RANK_NATIONAL_TEMPLATES,
            "rank_reg": VAL_RANK_REGIONAL_TEMPLATES,
            "cap_all": VAL_CAPITALS_ALL_TEMPLATES,
            "cap_reg": VAL_CAPITALS_REGION_TEMPLATES,
            "cap_metric": VAL_CAPITALS_METRIC_TEMPLATES,
            "cap_both": VAL_CAPITALS_BOTH_TEMPLATES,
            "cap_targets": (10, 20, 24, 46),
            "oos_city_uf": VAL_OOS_CITY_UF_TEMPLATES,
            "oos_city_only": VAL_OOS_CITY_ONLY_TEMPLATES,
            "oos_state": VAL_OOS_STATE_TEMPLATES,
            "oos_region": VAL_OOS_REGION_CAPITAL_TEMPLATES,
            "oos_static": VAL_OOS_STATIC_QUESTIONS,
        }
    if split == "test":
        return {
            "city": TEST_CITY_TEMPLATES,
            "ibge": TEST_IBGE_TEMPLATES,
            "search": TEST_SEARCH_TEMPLATES,
            "state": TEST_STATE_TEMPLATES,
            "region": TEST_REGION_TEMPLATES,
            "national": TEST_NATIONAL_TEMPLATES,
            "list": TEST_LIST_TEMPLATES,
            "rank_nat": TEST_RANK_NATIONAL_TEMPLATES,
            "rank_reg": TEST_RANK_REGIONAL_TEMPLATES,
            "cap_all": TEST_CAPITALS_ALL_TEMPLATES,
            "cap_reg": TEST_CAPITALS_REGION_TEMPLATES,
            "cap_metric": TEST_CAPITALS_METRIC_TEMPLATES,
            "cap_both": TEST_CAPITALS_BOTH_TEMPLATES,
            "cap_targets": (12, 25, 30, 53),
            "oos_city_uf": TEST_OOS_CITY_UF_TEMPLATES,
            "oos_city_only": TEST_OOS_CITY_ONLY_TEMPLATES,
            "oos_state": TEST_OOS_STATE_TEMPLATES,
            "oos_region": TEST_OOS_REGION_CAPITAL_TEMPLATES,
            "oos_static": TEST_OOS_STATIC_QUESTIONS,
        }
    raise ValueError(f"Unknown split: {split}")


def template_inventory() -> dict[str, set[str]]:
    """Return every raw prompt template string grouped by split for disjointness audits."""
    inventory: dict[str, set[str]] = {}
    for split in ("train_candidate", "validation", "test"):
        cfg = _split_config(split)
        templates: set[str] = set()
        for key in (
            "city", "ibge", "search", "state", "region", "national",
            "cap_all", "cap_reg", "oos_city_uf", "oos_city_only",
            "oos_state", "oos_region", "oos_static",
        ):
            templates.update(cfg[key])
        for key in ("list", "rank_nat", "rank_reg", "cap_metric", "cap_both"):
            for group in cfg[key].values():
                templates.update(group)
        inventory[split] = templates

    challenge_templates: set[str] = set()
    challenge_templates.update(CHALLENGE_CITY_TEMPLATES)
    challenge_templates.update(CHALLENGE_IBGE_TEMPLATES)
    challenge_templates.update(CHALLENGE_SEARCH_TEMPLATES)
    challenge_templates.update(CHALLENGE_STATE_TEMPLATES)
    challenge_templates.update(CHALLENGE_REGION_TEMPLATES)
    challenge_templates.update(CHALLENGE_NATIONAL_TEMPLATES)
    challenge_templates.update(t for t, _, _ in CHALLENGE_LIST_TEMPLATES)
    for mapping in (
        CHALLENGE_RANK_NATIONAL_TEMPLATES,
        CHALLENGE_RANK_REGIONAL_TEMPLATES,
        CHALLENGE_CAPITALS_METRIC_TEMPLATES,
        CHALLENGE_CAPITALS_BOTH_TEMPLATES,
    ):
        for group in mapping.values():
            challenge_templates.update(group)
    challenge_templates.update(CHALLENGE_CAPITALS_ALL_TEMPLATES)
    challenge_templates.update(CHALLENGE_CAPITALS_REGION_TEMPLATES)
    challenge_templates.update(CHALLENGE_OUT_OF_SCOPE_QUESTIONS)
    challenge_templates.update(CHALLENGE_OOS_CITY_UF_TEMPLATES)
    challenge_templates.update(CHALLENGE_OOS_CITY_ONLY_TEMPLATES)
    challenge_templates.update(CHALLENGE_OOS_STATE_TEMPLATES)
    challenge_templates.update(CHALLENGE_OOS_REGION_CAPITAL_TEMPLATES)
    inventory["challenge"] = challenge_templates
    return inventory


def _build_split_examples(split: str, ufs: list[str], lookup: LookupTools) -> list[dict]:
    if not ufs:
        return []
    cfg = _split_config(split)
    quotas = SPLIT_QUOTAS[split]
    by_uf = _state_city_records(lookup, ufs)

    rows: list[dict] = []
    rows.extend(_build_city_examples(split, "city", by_uf, cfg["city"], quotas["get_municipality_info"]))
    rows.extend(_build_ibge_examples(split, "ibge", by_uf, cfg["ibge"], quotas["get_municipality_by_ibge"]))
    rows.extend(_build_search_examples(split, "search", by_uf, cfg["search"], quotas["search_municipality"]))
    rows.extend(_build_state_examples(split, "statistics", ufs, cfg["state"], quotas["get_state_statistics"]))
    rows.extend(_build_region_examples(
        split, "region_statistics", cfg["region"], cfg["national"], quotas["get_region_statistics"]
    ))
    rows.extend(_build_list_examples(split, "list", ufs, cfg["list"], quotas["list_municipalities"]))
    rows.extend(_build_rank_examples(
        split, "rank_states", cfg["rank_nat"], cfg["rank_reg"], quotas["rank_states"]
    ))
    rows.extend(_build_capitals_examples(
        split,
        "list_capitals",
        cfg["cap_all"],
        cfg["cap_reg"],
        cfg["cap_metric"],
        cfg["cap_both"],
        cfg["cap_targets"],
    ))
    rows.extend(_build_oos_examples(
        split,
        by_uf,
        ufs,
        cfg["oos_city_uf"],
        cfg["oos_city_only"],
        cfg["oos_state"],
        cfg["oos_region"],
        cfg["oos_static"],
        quotas["out_of_scope"],
    ))

    # Deterministic hash order interleaves all tools and refusals cleanly (also helpful for smoke tests).
    rows.sort(key=lambda r: _hash_key("order", split, r["task"], r["question"]))
    return rows


def _tool_counts(rows: list[dict]) -> dict[str, int]:
    counts = Counter(
        "out_of_scope" if row["expected"] is None else row["expected"]["function"]
        for row in rows
    )
    return dict(sorted(counts.items()))


def build_examples(df: pd.DataFrame) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Return balanced, strictly template-disjoint test, validation, and train splits.

    UF-scoped examples are partitioned strictly by UF (same held-out split as v1),
    while prompt templates are strictly disjoint across train, validation, test,
    and challenge splits so ``validation.jsonl`` loss reflects unseen-phrasing
    generalization for early stopping. Does not write files.
    """
    states, test_states, validation_states, train_states = _split_states(df)
    lookup = LookupTools(df)

    baseline_test = _build_split_examples("test", test_states, lookup)
    validation = _build_split_examples("validation", validation_states, lookup)
    train_candidates = _build_split_examples("train_candidate", train_states, lookup)

    manifest = {
        "version": "v2",
        "template_disjoint": True,
        "states": states,
        "test_states": test_states,
        "validation_states": validation_states,
        "train_candidate_states": train_states,
        "counts": {
            "test": len(baseline_test),
            "validation": len(validation),
            "train_candidate": len(train_candidates),
        },
        "train_tool_counts": _tool_counts(train_candidates),
        "validation_tool_counts": _tool_counts(validation),
        "test_tool_counts": _tool_counts(baseline_test),
    }
    return baseline_test, validation, train_candidates, manifest


def build_challenge_examples(df: pd.DataFrame, *, cities_per_state: int = 16) -> list[dict]:
    """Build a deterministic paraphrased PT-BR challenge set across all 8 tools and refusals.

    Uses only held-out test states for UF-scoped queries (zero overlap with
    training/validation UFs) and challenge-only templates disjoint from train,
    validation, and baseline test splits.
    """
    if cities_per_state < 1:
        raise ValueError("cities_per_state must be positive")
    _, test_states = _select_test_states(df)
    sorted_test_states = sorted(test_states)
    lookup = LookupTools(df)
    by_uf = _state_city_records(lookup, sorted_test_states)
    examples: list[dict] = []

    secondary_per_state = max(1, cities_per_state // 2)

    for uf in sorted_test_states:
        records = by_uf[uf]
        fields_uf = _state_fields(uf)

        ranked_city = sorted(
            records,
            key=lambda r: hashlib.sha256(f"challenge:{uf}:{r['city']}".encode()).hexdigest(),
        )
        for idx, rec in enumerate(ranked_city[:cities_per_state]):
            template = CHALLENGE_CITY_TEMPLATES[idx % len(CHALLENGE_CITY_TEMPLATES)]
            examples.append(_make_row(
                "challenge",
                "city_paraphrase",
                template.format(city=rec["city"], **fields_uf),
                {"function": "get_municipality_info", "arguments": {"municipio": rec["city"], "uf": uf}},
                uf,
            ))

        ranked_ibge = sorted(
            [r for r in records if r["ibge"] is not None],
            key=lambda r: _hash_key("challenge:ibge", uf, r["city"], r["ibge"]),
        )
        for idx, rec in enumerate(ranked_ibge[:secondary_per_state]):
            template = CHALLENGE_IBGE_TEMPLATES[idx % len(CHALLENGE_IBGE_TEMPLATES)]
            examples.append(_make_row(
                "challenge",
                "ibge_paraphrase",
                template.format(ibge=rec["ibge"]),
                {"function": "get_municipality_by_ibge", "arguments": {"codigo_ibge": rec["ibge"]}},
                uf,
            ))

        ranked_search = sorted(
            records,
            key=lambda r: _hash_key("challenge:search", uf, r["city"]),
        )
        for idx, rec in enumerate(ranked_search[:secondary_per_state]):
            template = CHALLENGE_SEARCH_TEMPLATES[idx % len(CHALLENGE_SEARCH_TEMPLATES)]
            examples.append(_make_row(
                "challenge",
                "search_paraphrase",
                template.format(city=rec["city"]),
                {"function": "search_municipality", "arguments": {"municipio": rec["city"]}},
                uf,
            ))

        for template in CHALLENGE_STATE_TEMPLATES:
            examples.append(_make_row(
                "challenge",
                "statistics_paraphrase",
                template.format(**fields_uf),
                {"function": "get_state_statistics", "arguments": {"uf": uf}},
                uf,
            ))

        for template, criterio, status in CHALLENGE_LIST_TEMPLATES:
            examples.append(_make_row(
                "challenge",
                "list_paraphrase",
                template.format(**fields_uf),
                {
                    "function": "list_municipalities",
                    "arguments": {"uf": uf, "criterio": criterio, "valor": status},
                },
                uf,
            ))

    examples.extend(_build_region_examples(
        "challenge",
        "region_statistics_paraphrase",
        CHALLENGE_REGION_TEMPLATES,
        CHALLENGE_NATIONAL_TEMPLATES,
        36,
    ))
    examples.extend(_build_rank_examples(
        "challenge",
        "rank_states_paraphrase",
        CHALLENGE_RANK_NATIONAL_TEMPLATES,
        CHALLENGE_RANK_REGIONAL_TEMPLATES,
        48,
    ))
    examples.extend(_build_capitals_examples(
        "challenge",
        "list_capitals_paraphrase",
        CHALLENGE_CAPITALS_ALL_TEMPLATES,
        CHALLENGE_CAPITALS_REGION_TEMPLATES,
        CHALLENGE_CAPITALS_METRIC_TEMPLATES,
        CHALLENGE_CAPITALS_BOTH_TEMPLATES,
        (4, 10, 12, 16),
    ))

    # Include all 12 original out-of-scope questions plus challenge-only hard negatives.
    for question in CHALLENGE_OUT_OF_SCOPE_QUESTIONS:
        examples.append(_make_row("challenge", "out_of_scope", question, None, None))

    extra_oos = _build_oos_examples(
        "challenge",
        by_uf,
        sorted_test_states,
        CHALLENGE_OOS_CITY_UF_TEMPLATES,
        CHALLENGE_OOS_CITY_ONLY_TEMPLATES,
        CHALLENGE_OOS_STATE_TEMPLATES,
        CHALLENGE_OOS_REGION_CAPITAL_TEMPLATES,
        [],
        48,
    )
    examples.extend(extra_oos)
    return examples


def normalize_v1_challenge_rows(rows: list[dict]) -> list[dict]:
    """Translate legacy v1 list_municipalities expected arguments to the v2 schema."""
    normalized: list[dict] = []
    for row in rows:
        expected = row.get("expected")
        if (
            isinstance(expected, dict)
            and expected.get("function") == "list_municipalities"
            and isinstance(expected.get("arguments"), dict)
            and "emissor_nacional" in expected["arguments"]
            and "criterio" not in expected["arguments"]
        ):
            args = expected["arguments"]
            new_expected = {
                "function": "list_municipalities",
                "arguments": {
                    "uf": args["uf"],
                    "criterio": "emissor_nacional",
                    "valor": args["emissor_nacional"],
                },
            }
            normalized.append({**row, "expected": new_expected})
        else:
            normalized.append(dict(row))
    return normalized


def build_v1_challenge_examples(
    df: pd.DataFrame,
    *,
    cities_per_state: int = 16,
    v2_schema: bool = True,
) -> list[dict]:
    """Reproduce the original 186-example v1 challenge suite for regression checks.

    Uses the exact v1 templates and held-out UF ordering so v2 models can be
    regression-checked against the original challenge benchmark. When
    ``v2_schema=True`` (default), legacy ``list_municipalities(uf, emissor_nacional)``
    targets are mapped to ``list_municipalities(uf, criterio, valor)``.
    """
    if cities_per_state < 1:
        raise ValueError("cities_per_state must be positive")
    _, test_states = _select_test_states(df)
    sorted_test_states = sorted(test_states)
    lookup = LookupTools(df)
    by_uf = _state_city_records(lookup, sorted_test_states)
    v1_city_templates = CHALLENGE_CITY_TEMPLATES[:8]
    v1_state_templates = CHALLENGE_STATE_TEMPLATES[:5]
    v1_list_templates = CHALLENGE_LIST_TEMPLATES[:4]
    examples: list[dict] = []

    for uf in sorted_test_states:
        records = by_uf[uf]
        fields_uf = _state_fields(uf)
        ranked_city = sorted(
            records,
            key=lambda r: hashlib.sha256(f"challenge:{uf}:{r['city']}".encode()).hexdigest(),
        )
        for idx, rec in enumerate(ranked_city[:cities_per_state]):
            template = v1_city_templates[idx % len(v1_city_templates)]
            examples.append(_make_row(
                "challenge",
                "city_paraphrase",
                template.format(city=rec["city"], **fields_uf),
                {"function": "get_municipality_info", "arguments": {"municipio": rec["city"], "uf": uf}},
                uf,
            ))

        for template in v1_state_templates:
            examples.append(_make_row(
                "challenge",
                "statistics_paraphrase",
                template.format(**fields_uf),
                {"function": "get_state_statistics", "arguments": {"uf": uf}},
                uf,
            ))

        for template, criterio, status in v1_list_templates:
            arguments = (
                {"uf": uf, "criterio": criterio, "valor": status}
                if v2_schema
                else {"uf": uf, "emissor_nacional": status}
            )
            examples.append(_make_row(
                "challenge",
                "list_paraphrase",
                template.format(**fields_uf),
                {"function": "list_municipalities", "arguments": arguments},
                uf,
            ))

    for question in CHALLENGE_OUT_OF_SCOPE_QUESTIONS:
        examples.append(_make_row("challenge", "out_of_scope", question, None, None))
    return examples


def write_jsonl(path: str | Path, rows) -> None:
    """Write JSONL using the notebook's original Unicode-preserving format."""
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

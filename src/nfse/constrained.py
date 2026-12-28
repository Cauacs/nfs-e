"""Schema-driven constrained decoding for FunctionGemma NFS-e tool calls.

Provides three complementary interfaces derived from the exact 8-tool NFS-e schema:
1. EBNF grammar export (``build_ebnf_grammar``) for XGrammar / XGrammar-2 in vLLM and SGLang.
2. GBNF grammar export (``build_gbnf_grammar``) for ``llama.cpp`` (``llama-cli`` / ``llama-server``).
3. HuggingFace ``LogitsProcessor`` (``build_logits_processor``) supporting both
   ``xgrammar`` (when installed) and a zero-dependency, BPE-exact token-level FSM
   (``FunctionGemmaGrammarLogitsProcessor``) that runs offline on Kaggle T4 and CPU.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from typing import Literal

from .datasets import REGIONS, STATE_INFO

UF_VALUES: tuple[str, ...] = tuple(sorted(STATE_INFO.keys()))
REGION_VALUES: tuple[str, ...] = tuple(REGIONS)
REGION_OR_NATIONAL_VALUES: tuple[str, ...] = (*REGION_VALUES, "Brasil")
FILTER_CRITERIA: tuple[str, ...] = (
    "emissor_nacional",
    "padrao_emissao_rfb",
    "aderente_man",
    "encontrado_na_api",
)
METRIC_CRITERIA: tuple[str, ...] = (
    "emissor_nacional",
    "padrao_emissao_rfb",
    "aderente_man",
)
YES_NO_VALUES: tuple[str, ...] = ("sim", "nao")
RANK_ORDER_VALUES: tuple[str, ...] = ("maior", "menor")
LIMITE_VALUES: tuple[str, ...] = tuple(str(n) for n in range(1, 28))

ArgKind = Literal["enum_str", "free_str", "ibge_str", "positive_int"]


@dataclass(frozen=True)
class ArgSpec:
    name: str
    kind: ArgKind
    required: bool
    enum_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolSpec:
    name: str
    args: tuple[ArgSpec, ...]

    @property
    def required_args(self) -> frozenset[str]:
        return frozenset(a.name for a in self.args if a.required)

    @property
    def optional_args(self) -> frozenset[str]:
        return frozenset(a.name for a in self.args if not a.required)

    @property
    def arg_map(self) -> dict[str, ArgSpec]:
        return {a.name: a for a in self.args}


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="get_municipality_info",
        args=(
            ArgSpec("municipio", "free_str", required=True),
            ArgSpec("uf", "enum_str", required=True, enum_values=UF_VALUES),
        ),
    ),
    ToolSpec(
        name="get_municipality_by_ibge",
        args=(
            ArgSpec("codigo_ibge", "ibge_str", required=True),
        ),
    ),
    ToolSpec(
        name="search_municipality",
        args=(
            ArgSpec("municipio", "free_str", required=True),
        ),
    ),
    ToolSpec(
        name="get_state_statistics",
        args=(
            ArgSpec("uf", "enum_str", required=True, enum_values=UF_VALUES),
        ),
    ),
    ToolSpec(
        name="get_region_statistics",
        args=(
            ArgSpec("regiao", "enum_str", required=False, enum_values=REGION_OR_NATIONAL_VALUES),
        ),
    ),
    ToolSpec(
        name="list_municipalities",
        args=(
            ArgSpec("criterio", "enum_str", required=False, enum_values=FILTER_CRITERIA),
            ArgSpec("uf", "enum_str", required=True, enum_values=UF_VALUES),
            ArgSpec("valor", "enum_str", required=False, enum_values=YES_NO_VALUES),
        ),
    ),
    ToolSpec(
        name="rank_states",
        args=(
            ArgSpec("criterio", "enum_str", required=False, enum_values=METRIC_CRITERIA),
            ArgSpec("limite", "positive_int", required=False, enum_values=LIMITE_VALUES),
            ArgSpec("ordem", "enum_str", required=False, enum_values=RANK_ORDER_VALUES),
            ArgSpec("regiao", "enum_str", required=False, enum_values=REGION_VALUES),
        ),
    ),
    ToolSpec(
        name="list_capitals",
        args=(
            ArgSpec("criterio", "enum_str", required=False, enum_values=METRIC_CRITERIA),
            ArgSpec("regiao", "enum_str", required=False, enum_values=REGION_VALUES),
            ArgSpec("valor", "enum_str", required=False, enum_values=YES_NO_VALUES),
        ),
    ),
)

TOOL_SPEC_BY_NAME: dict[str, ToolSpec] = {spec.name: spec for spec in TOOL_SPECS}


def _quote_grammar_literal(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _enum_rule(values: tuple[str, ...]) -> str:
    return " | ".join(_quote_grammar_literal(v) for v in values)


def _arg_rule_name(tool_name: str, arg_name: str) -> str:
    return f"arg_{tool_name}_{arg_name}"


def _valid_arg_orders(spec: ToolSpec, *, canonical_arg_order: bool) -> list[tuple[str, ...]]:
    """Return every valid argument tuple (satisfying required args without duplicates)."""
    all_names = tuple(sorted(a.name for a in spec.args))
    required = spec.required_args
    orders: list[tuple[str, ...]] = []
    if canonical_arg_order:
        # Power set in canonical alphabetical order.
        n = len(all_names)
        for mask in range(1 << n):
            subset = tuple(all_names[i] for i in range(n) if mask & (1 << i))
            if required.issubset(subset):
                orders.append(subset)
    else:
        for k in range(len(required), len(all_names) + 1):
            for perm in permutations(all_names, k):
                if required.issubset(perm):
                    orders.append(perm)
    return orders


def _build_grammar_text(
    *,
    allow_refusal: bool = True,
    canonical_arg_order: bool = False,
    include_response_tag: bool = False,
) -> str:
    """Build a GBNF / XGrammar-compatible EBNF grammar for the 8 NFS-e tools."""
    lines: list[str] = []
    if allow_refusal:
        lines.append("root ::= function_call | refusal")
    else:
        lines.append("root ::= function_call")

    call_alts = " | ".join(f"call_{spec.name}" for spec in TOOL_SPECS)
    suffix = ' "<start_function_response>"?' if include_response_tag else ""
    lines.append(
        f'function_call ::= "<start_function_call>call:" ({call_alts}) "<end_function_call>"{suffix}'
    )

    if allow_refusal:
        # Plain-text refusal that cannot begin with '<' or 'call:' and avoids control tokens.
        lines.append('refusal ::= refusal_start refusal_char*')
        lines.append('refusal_start ::= [^<c\\r\\n] | "c" [^a<\\r\\n]')
        lines.append('refusal_char ::= [^<\\r\\n]')

    lines.append('esc ::= "<escape>"')
    lines.append(f"uf_val ::= {_enum_rule(UF_VALUES)}")
    lines.append(f"region_val ::= {_enum_rule(REGION_VALUES)}")
    lines.append(f"region_or_national_val ::= {_enum_rule(REGION_OR_NATIONAL_VALUES)}")
    lines.append(f"filter_criterio_val ::= {_enum_rule(FILTER_CRITERIA)}")
    lines.append(f"metric_criterio_val ::= {_enum_rule(METRIC_CRITERIA)}")
    lines.append(f"yes_no_val ::= {_enum_rule(YES_NO_VALUES)}")
    lines.append(f"rank_order_val ::= {_enum_rule(RANK_ORDER_VALUES)}")
    lines.append('ibge_val ::= [0-9] [0-9] [0-9] [0-9] [0-9] [0-9] [0-9]')
    lines.append(f"limite_val ::= {_enum_rule(LIMITE_VALUES)}")
    lines.append('city_first ::= [^<>{}\\r\\n\\t ]')
    lines.append('city_rest ::= [^<>{}\\r\\n\\t]*')
    lines.append('city_val ::= city_first city_rest')

    for spec in TOOL_SPECS:
        orders = _valid_arg_orders(spec, canonical_arg_order=canonical_arg_order)
        body_alts: list[str] = []
        for order in orders:
            if not order:
                body_alts.append('""')
            else:
                parts = [f'{_arg_rule_name(spec.name, name)}' for name in order]
                body_alts.append(' "," '.join(parts))
        lines.append(f'call_{spec.name} ::= "{spec.name}{{" ({" | ".join(body_alts)}) "}}"')

        for arg in spec.args:
            rname = _arg_rule_name(spec.name, arg.name)
            if arg.kind == "free_str":
                val_expr = 'esc city_val esc'
            elif arg.kind == "ibge_str":
                val_expr = 'esc ibge_val esc'
            elif arg.kind == "positive_int":
                val_expr = "limite_val"
            elif arg.enum_values == UF_VALUES:
                val_expr = "esc uf_val esc"
            elif arg.enum_values == REGION_VALUES:
                val_expr = "esc region_val esc"
            elif arg.enum_values == REGION_OR_NATIONAL_VALUES:
                val_expr = "esc region_or_national_val esc"
            elif arg.enum_values == FILTER_CRITERIA:
                val_expr = "esc filter_criterio_val esc"
            elif arg.enum_values == METRIC_CRITERIA:
                val_expr = "esc metric_criterio_val esc"
            elif arg.enum_values == YES_NO_VALUES:
                val_expr = "esc yes_no_val esc"
            elif arg.enum_values == RANK_ORDER_VALUES:
                val_expr = "esc rank_order_val esc"
            else:
                val_expr = f"esc ({_enum_rule(arg.enum_values)}) esc"
            lines.append(f'{rname} ::= "{arg.name}:" {val_expr}')

    return "\n".join(lines) + "\n"


def build_ebnf_grammar(
    *,
    allow_refusal: bool = True,
    canonical_arg_order: bool = False,
) -> str:
    """Return an XGrammar / XGrammar-2 EBNF grammar (for vLLM, SGLang, and XGrammar HF)."""
    return _build_grammar_text(
        allow_refusal=allow_refusal,
        canonical_arg_order=canonical_arg_order,
        include_response_tag=False,
    )


def build_gbnf_grammar(
    *,
    allow_refusal: bool = True,
    canonical_arg_order: bool = False,
) -> str:
    """Return a llama.cpp GBNF grammar (for ``llama-cli --grammar-file`` and ``llama-server``)."""
    return _build_grammar_text(
        allow_refusal=allow_refusal,
        canonical_arg_order=canonical_arg_order,
        include_response_tag=False,
    )


def write_grammar_artifacts(output_dir: str | Path) -> dict[str, Path]:
    """Write EBNF (XGrammar/vLLM/SGLang) and GBNF (llama.cpp) grammar files to a directory."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "ebnf_tool_or_refusal": out / "nfse_tool_or_refusal.ebnf",
        "ebnf_tool_only": out / "nfse_tool_only.ebnf",
        "gbnf_tool_or_refusal": out / "nfse_tool_or_refusal.gbnf",
        "gbnf_tool_only": out / "nfse_tool_only.gbnf",
    }
    artifacts["ebnf_tool_or_refusal"].write_text(
        build_ebnf_grammar(allow_refusal=True), encoding="utf-8"
    )
    artifacts["ebnf_tool_only"].write_text(
        build_ebnf_grammar(allow_refusal=False), encoding="utf-8"
    )
    artifacts["gbnf_tool_or_refusal"].write_text(
        build_gbnf_grammar(allow_refusal=True), encoding="utf-8"
    )
    artifacts["gbnf_tool_only"].write_text(
        build_gbnf_grammar(allow_refusal=False), encoding="utf-8"
    )
    return artifacts


class _VocabIndex:
    """Per-tokenizer piece table and first-character lookup for fast BPE-exact masking."""

    def __init__(self, tokenizer):
        tok = getattr(tokenizer, "tokenizer", tokenizer)
        self.tokenizer = tok
        self.vocab_size = max(getattr(tok, "vocab_size", 0), len(tok))
        self.start_call_id = _resolve_single_token_id(tok, "<start_function_call>")
        self.end_call_id = _resolve_single_token_id(tok, "<end_function_call>")
        self.start_response_id = _resolve_single_token_id(tok, "<start_function_response>")
        self.escape_id = _resolve_single_token_id(tok, "<escape>")
        self.end_of_turn_id = _resolve_single_token_id(tok, "<end_of_turn>")
        self.eos_id = getattr(tok, "eos_token_id", None)
        if isinstance(self.eos_id, list):
            self.eos_id = self.eos_id[0] if self.eos_id else None
        self.pad_id = getattr(tok, "pad_token_id", None)

        self.special_ids = set(getattr(tok, "all_special_ids", []) or [])
        for tid in (
            self.start_call_id,
            self.end_call_id,
            self.start_response_id,
            self.escape_id,
            self.end_of_turn_id,
            self.eos_id,
            self.pad_id,
        ):
            if tid is not None:
                self.special_ids.add(tid)

        self.stop_ids: frozenset[int] = frozenset(
            tid for tid in (self.end_of_turn_id, self.eos_id) if tid is not None
        )
        self.post_call_stop_ids: frozenset[int] = frozenset(
            tid for tid in (self.start_response_id, self.end_of_turn_id, self.eos_id)
            if tid is not None
        )

        # Decode each token id once using convert_ids_to_tokens + byte/spiece normalization
        # so indexing 262k tokens takes ~0.15s instead of calling decode() 262k times.
        self.id_to_piece: dict[int, str] = {}
        self.by_first_char: dict[str, list[tuple[int, str]]] = defaultdict(list)
        self.digit_tokens: dict[int, list[int]] = defaultdict(list)  # len -> [token_ids]

        raw_vocab = tok.get_vocab()
        for raw_token, tid in raw_vocab.items():
            if tid in self.special_ids:
                self.id_to_piece[tid] = raw_token
                continue
            piece = _normalize_vocab_token(raw_token)
            if not piece:
                continue
            self.id_to_piece[tid] = piece
            self.by_first_char[piece[0]].append((tid, piece))
            if piece.isascii() and piece.isdigit():
                self.digit_tokens[len(piece)].append(tid)

        # Precompute token sets for open-ended states (city strings and refusals).
        self.free_str_first_forbidden: list[int] = []
        self.free_str_body_forbidden: list[int] = []
        self.refusal_first_forbidden: list[int] = []
        self.refusal_body_forbidden: list[int] = []

        forbidden_city_chars = set("<>{}\n\r\t")
        for tid in range(self.vocab_size):
            piece = self.id_to_piece.get(tid)
            is_special = tid in self.special_ids
            if is_special or not piece:
                self.free_str_first_forbidden.append(tid)
                self.free_str_body_forbidden.append(tid)
                if tid not in self.stop_ids:
                    self.refusal_body_forbidden.append(tid)
                self.refusal_first_forbidden.append(tid)
                continue

            if any(ch in forbidden_city_chars for ch in piece):
                self.free_str_first_forbidden.append(tid)
                self.free_str_body_forbidden.append(tid)
            elif piece[0].isspace():
                self.free_str_first_forbidden.append(tid)

            if "<" in piece or ">" in piece or "\n" in piece or "\r" in piece:
                self.refusal_first_forbidden.append(tid)
                self.refusal_body_forbidden.append(tid)
            else:
                stripped = piece.lstrip()
                if stripped.startswith("call:") or stripped == "call":
                    self.refusal_first_forbidden.append(tid)

        self._prefix_cache: dict[tuple[str, tuple[str, ...]], frozenset[int]] = {}

    def tokens_advancing(self, prefix: str, targets: tuple[str, ...]) -> frozenset[int]:
        """Return every non-special token id t where prefix + piece[t] is a prefix of some target."""
        key = (prefix, targets)
        cached = self._prefix_cache.get(key)
        if cached is not None:
            return cached

        plen = len(prefix)
        next_chars = {t[plen] for t in targets if len(t) > plen and t.startswith(prefix)}
        if not next_chars:
            result: frozenset[int] = frozenset()
            self._prefix_cache[key] = result
            return result

        allowed: list[int] = []
        matching_suffixes = tuple(t[plen:] for t in targets if len(t) > plen and t.startswith(prefix))
        for ch in next_chars:
            for tid, piece in self.by_first_char.get(ch, ()):
                if any(suf.startswith(piece) for suf in matching_suffixes):
                    allowed.append(tid)
        result = frozenset(allowed)
        self._prefix_cache[key] = result
        return result


def _resolve_single_token_id(tokenizer, token: str) -> int | None:
    tid = tokenizer.convert_tokens_to_ids(token)
    if isinstance(tid, int) and tid >= 0:
        unk = getattr(tokenizer, "unk_token_id", None)
        if tid != unk:
            return tid
    encoded = tokenizer.encode(token, add_special_tokens=False)
    return encoded[0] if len(encoded) == 1 else None


def _normalize_vocab_token(raw_token: str) -> str:
    """Convert SentencePiece/BPE surface token string to decoded text."""
    if not raw_token:
        return ""
    if raw_token.startswith("<0x") and raw_token.endswith(">") and len(raw_token) == 6:
        try:
            byte_val = int(raw_token[3:5], 16)
            return chr(byte_val) if 32 <= byte_val < 127 else ""
        except ValueError:
            return ""
    return raw_token.replace("\u2581", " ").replace("\u0120", " ")


_VOCAB_INDEX_CACHE: dict[int, _VocabIndex] = {}


def _get_vocab_index(tokenizer) -> _VocabIndex:
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    key = id(tok)
    cached = _VOCAB_INDEX_CACHE.get(key)
    if cached is None:
        cached = _VocabIndex(tok)
        _VOCAB_INDEX_CACHE[key] = cached
    return cached


_CALL_HEADERS: tuple[str, ...] = tuple(
    [f"call:{spec.name}{{" for spec in TOOL_SPECS]
    + [f"call:{spec.name}{{}}" for spec in TOOL_SPECS if not spec.required_args]
)


def _match_prefix_of_any(text: str, targets: tuple[str, ...]) -> bool:
    return any(t.startswith(text) for t in targets)


class FunctionGemmaGrammarLogitsProcessor:
    """Zero-dependency BPE-exact constrained decoding LogitsProcessor for NFS-e tools.

    Enforces the full 8-tool FunctionGemma schema (valid tool names, required and
    optional arguments without duplicates, exact 27 UFs, exact region/criterio/valor/ordem
    enums, 7-digit IBGE codes, positive integer limits, ``<escape>`` delimiters, and
    clean ``}<end_function_call>`` termination), while optionally allowing plain-text
    refusals when ``allow_refusal=True``.
    """

    def __init__(
        self,
        tokenizer,
        *,
        allow_refusal: bool = True,
        canonical_arg_order: bool = False,
        max_free_str_chars: int = 64,
    ):
        self.index = _get_vocab_index(tokenizer)
        self.allow_refusal = allow_refusal
        self.canonical_arg_order = canonical_arg_order
        self.max_free_str_chars = max_free_str_chars
        self._prompt_length: int | None = None
        self._tensor_cache: dict[tuple[str, str], object] = {}

    def reset(self, prompt_length: int | None = None) -> None:
        self._prompt_length = prompt_length

    def allowed_tokens_for_generated_ids(self, gen_ids: list[int]) -> tuple[str, object]:
        """Classify the current grammar state and return either ('allow', frozenset) or ('forbid_mask', name)."""
        idx = self.index
        if not gen_ids:
            if not self.allow_refusal:
                return ("allow", frozenset({idx.start_call_id}))
            return ("refusal_or_start_call", None)

        if gen_ids[0] != idx.start_call_id:
            if any(tid in idx.stop_ids for tid in gen_ids):
                stop = set(idx.stop_ids)
                if idx.pad_id is not None:
                    stop.add(idx.pad_id)
                return ("allow", frozenset(stop))
            return ("refusal_body", None)

        rest = gen_ids[1:]
        if idx.end_call_id in rest:
            stop = set(idx.post_call_stop_ids)
            if idx.pad_id is not None:
                stop.add(idx.pad_id)
            return ("allow", frozenset(stop))

        # Reconstruct call text preserving <escape> tokens cleanly.
        text = "".join(idx.id_to_piece.get(tid, "") for tid in rest)

        # 1. Header phase: `call:<tool_name>{` (or `call:<tool_name>{}` for zero-arg calls).
        brace_pos = text.find("{")
        if brace_pos == -1:
            return ("allow", idx.tokens_advancing(text, _CALL_HEADERS))

        if text.endswith("{}") and text in _CALL_HEADERS:
            return ("allow", frozenset({idx.end_call_id}))

        header = text[: brace_pos + 1]
        if not header.startswith("call:"):
            return ("allow", frozenset(idx.post_call_stop_ids))
        tool_name = header[len("call:") : -1]
        spec = TOOL_SPEC_BY_NAME.get(tool_name)
        if spec is None:
            return ("allow", frozenset(idx.post_call_stop_ids))

        body = text[brace_pos + 1 :]
        return self._allowed_for_body(spec, body)

    def _allowed_for_body(self, spec: ToolSpec, body: str) -> tuple[str, object]:
        idx = self.index
        if body == "}":
            return ("allow", frozenset({idx.end_call_id}))

        all_arg_names = tuple(sorted(spec.arg_map.keys()))
        used_args: set[str] = set()
        pos = 0
        blen = len(body)

        while True:
            # Determine which argument keys can appear next.
            if self.canonical_arg_order and used_args:
                last_used = max(used_args)
                remaining_names = tuple(a for a in all_arg_names if a > last_used)
            else:
                remaining_names = tuple(a for a in all_arg_names if a not in used_args)

            # Check if we are between arguments or at start of body.
            if pos == blen:
                targets: list[str] = []
                if not used_args:
                    if not spec.required_args:
                        targets.append("}")
                    targets.extend(f"{name}:" for name in remaining_names)
                else:
                    if spec.required_args.issubset(used_args):
                        targets.append("}")
                    if remaining_names:
                        targets.append(",")
                return ("allow", idx.tokens_advancing("", tuple(targets)))

            # If we already parsed at least one arg, we must see ',' or '}'.
            if used_args:
                if body[pos] == "}":
                    if pos + 1 == blen:
                        return ("allow", frozenset({idx.end_call_id}))
                    return ("allow", frozenset({idx.end_call_id}))
                if body[pos] != ",":
                    return ("allow", frozenset({idx.end_call_id}))
                pos += 1
                if pos == blen:
                    key_targets = tuple(f"{name}:" for name in remaining_names)
                    return ("allow", idx.tokens_advancing("", key_targets))

            # Parse argument key up to ':'.
            colon_pos = body.find(":", pos)
            if colon_pos == -1:
                partial_key = body[pos:]
                key_targets = tuple(f"{name}:" for name in remaining_names)
                return ("allow", idx.tokens_advancing(partial_key, key_targets))

            arg_name = body[pos:colon_pos]
            arg_spec = spec.arg_map.get(arg_name)
            if arg_spec is None or arg_name in used_args:
                return ("allow", frozenset({idx.end_call_id}))

            val_start = colon_pos + 1
            val_slice = body[val_start:]

            # Parse value according to arg_spec.kind.
            if arg_spec.kind == "positive_int":
                # Value ends at ',' or '}' if present.
                sep_offset = None
                for offset, ch in enumerate(val_slice):
                    if ch in ",}":
                        sep_offset = offset
                        break
                if sep_offset is None:
                    allowed: set[int] = set(idx.tokens_advancing(val_slice, arg_spec.enum_values))
                    if val_slice in arg_spec.enum_values:
                        next_used = used_args | {arg_name}
                        next_remaining = (
                            tuple(a for a in all_arg_names if a > arg_name)
                            if self.canonical_arg_order
                            else tuple(a for a in all_arg_names if a not in next_used)
                        )
                        sep_targets: list[str] = []
                        if spec.required_args.issubset(next_used):
                            sep_targets.append("}")
                        if next_remaining:
                            sep_targets.append(",")
                        if sep_targets:
                            allowed.update(idx.tokens_advancing("", tuple(sep_targets)))
                    return ("allow", frozenset(allowed))
                used_args.add(arg_name)
                pos = val_start + sep_offset
                continue

            # String-typed values must be wrapped in <escape>...<escape>.
            esc = "<escape>"
            if not val_slice:
                return ("allow", frozenset({idx.escape_id}))
            if not val_slice.startswith(esc):
                return ("allow", frozenset({idx.escape_id}))

            inner_start = val_start + len(esc)
            close_esc = body.find(esc, inner_start)
            if close_esc == -1:
                inner = body[inner_start:]
                if arg_spec.kind == "enum_str":
                    if inner in arg_spec.enum_values:
                        allowed_set = set(idx.tokens_advancing(inner, arg_spec.enum_values))
                        allowed_set.add(idx.escape_id)
                        return ("allow", frozenset(allowed_set))
                    return ("allow", idx.tokens_advancing(inner, arg_spec.enum_values))
                if arg_spec.kind == "ibge_str":
                    remaining_digits = 7 - len(inner)
                    if remaining_digits <= 0:
                        return ("allow", frozenset({idx.escape_id}))
                    digit_ids: set[int] = set()
                    for dlen, tids in idx.digit_tokens.items():
                        if dlen <= remaining_digits:
                            digit_ids.update(tids)
                    return ("allow", frozenset(digit_ids))
                # free_str (municipality name)
                if not inner:
                    return ("free_str_first", None)
                if len(inner) >= self.max_free_str_chars:
                    return ("allow", frozenset({idx.escape_id}))
                return ("free_str_body_or_close", None)

            # Closed <escape>...<escape>: advance past closing <escape>.
            used_args.add(arg_name)
            pos = close_esc + len(esc)

    def _get_forbidden_indices(self, name: str, device):
        import torch

        key = (name, str(device))
        cached = self._tensor_cache.get(key)
        if cached is not None:
            return cached
        idx = self.index
        if name == "refusal_or_start_call":
            forbidden = [tid for tid in idx.refusal_first_forbidden if tid != idx.start_call_id]
        elif name == "refusal_body":
            forbidden = idx.refusal_body_forbidden
        elif name == "free_str_first":
            forbidden = idx.free_str_first_forbidden
        elif name == "free_str_body_or_close":
            forbidden = [tid for tid in idx.free_str_body_forbidden if tid != idx.escape_id]
        else:
            raise ValueError(f"Unknown mask name: {name}")
        tensor = torch.tensor(forbidden, dtype=torch.long, device=device)
        self._tensor_cache[key] = tensor
        return tensor

    def __call__(self, input_ids, scores):
        import torch

        if self._prompt_length is None:
            self._prompt_length = int(input_ids.shape[1])

        vocab_size = int(scores.shape[-1])
        device = scores.device
        neg_inf = torch.finfo(scores.dtype).min

        for row_idx in range(input_ids.shape[0]):
            gen_ids = input_ids[row_idx, self._prompt_length :].tolist()
            mode, payload = self.allowed_tokens_for_generated_ids(gen_ids)
            if mode == "allow":
                allowed = [tid for tid in payload if 0 <= tid < vocab_size]
                if not allowed:
                    continue
                row_scores = scores[row_idx]
                kept = row_scores[allowed].clone()
                row_scores.fill_(neg_inf)
                row_scores[allowed] = kept
            else:
                forbidden = self._get_forbidden_indices(mode, device)
                if forbidden.numel() > 0:
                    valid_forbidden = forbidden[forbidden < vocab_size]
                    scores[row_idx, valid_forbidden] = neg_inf
        return scores


def is_xgrammar_available() -> bool:
    """Return True if the optional ``xgrammar`` package is importable."""
    try:
        import xgrammar  # noqa: F401
        return True
    except ImportError:
        return False


def build_logits_processor(
    tokenizer,
    *,
    backend: Literal["auto", "xgrammar", "fsm"] = "auto",
    allow_refusal: bool = True,
    canonical_arg_order: bool = False,
):
    """Build a constrained-decoding HuggingFace LogitsProcessor.

    Uses ``xgrammar`` when ``backend="xgrammar"`` (or ``"auto"`` when installed) and
    falls back to the built-in BPE-exact ``FunctionGemmaGrammarLogitsProcessor``.
    """
    if backend not in ("auto", "xgrammar", "fsm"):
        raise ValueError(f"Unknown constrained decoding backend: {backend!r}")

    use_xgrammar = backend == "xgrammar" or (backend == "auto" and is_xgrammar_available())
    if use_xgrammar:
        import xgrammar as xgr

        tok = getattr(tokenizer, "tokenizer", tokenizer)
        grammar_str = build_ebnf_grammar(
            allow_refusal=allow_refusal,
            canonical_arg_order=canonical_arg_order,
        )
        tokenizer_info = xgr.TokenizerInfo.from_huggingface(tok)
        compiler = xgr.GrammarCompiler(tokenizer_info)
        compiled = compiler.compile_grammar(grammar_str)
        return xgr.contrib.hf.LogitsProcessor(compiled)

    return FunctionGemmaGrammarLogitsProcessor(
        tokenizer,
        allow_refusal=allow_refusal,
        canonical_arg_order=canonical_arg_order,
    )

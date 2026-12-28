"""Score generated tool calls independently of model loading and file output."""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import islice

from .parsing import parse_tool_call


def evaluate(
    examples: Iterable[dict],
    generate: Callable[[str], str],
    registry: Mapping[str, Callable],
) -> list[dict]:
    """Evaluate exact matches, executability, non-empty DB results, and refusals."""
    return evaluate_batched(examples, lambda questions: [generate(questions[0])],
                            registry, batch_size=1)


def evaluate_batched(
    examples: Iterable[dict],
    generate_batch: Callable[[list[str]], Sequence[str]],
    registry: Mapping[str, Callable],
    *,
    batch_size: int,
) -> list[dict]:
    """Score batches in input order, including the final partial batch."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    results = []
    remaining = iter(examples)
    while batch := list(islice(remaining, batch_size)):
        outputs = generate_batch([example["question"] for example in batch])
        if len(outputs) != len(batch):
            raise ValueError(f"Expected {len(batch)} generations, received {len(outputs)}")
        results.extend(_score(example, raw, registry) for example, raw in zip(batch, outputs))
    return results


def _is_db_hit(value) -> bool:
    """True when a tool returned real data: not None/empty and not an error payload."""
    if value is None:
        return False
    if isinstance(value, Mapping) and "error" in value:
        return False
    empty = getattr(value, "empty", None)  # pandas objects
    if isinstance(empty, bool):
        return not empty
    try:
        return len(value) > 0
    except TypeError:
        return True


def _score(example: dict, raw: str, registry: Mapping[str, Callable]) -> dict:
    try:
        predicted = parse_tool_call(raw)
        parse_error = None
    except ValueError as error:
        predicted, parse_error = None, str(error)
    executable = db_hit = False
    if predicted:
        try:
            fn = registry.get(predicted["function"])
            if fn:
                value = fn(**predicted["arguments"])
                executable = True
                db_hit = _is_db_hit(value)
        except Exception:
            pass
    return {**example, "raw_output": raw, "predicted": predicted,
            "parse_error": parse_error,
            "exact_match": parse_error is None and predicted == example["expected"],
            "executable": executable,
            # Executable but returned [] / {} / {"error": ...}: a silent miss.
            "db_hit": db_hit,
            # Plain-text answer with no (even malformed) tool call.
            "refused": predicted is None and parse_error is None}


def _rate(numerator: int, denominator: int) -> float | None:
    """Rounded ratio, or None when undefined so empty denominators are not shown as 0%."""
    return round(numerator / denominator, 4) if denominator else None


def _task_metrics(rows: list[dict]) -> dict:
    executed = [r for r in rows if r["executable"]]
    call_expected = [r for r in rows if r["expected"] is not None]
    return {
        "count": len(rows),
        "exact_match_rate": round(sum(r["exact_match"] for r in rows) / len(rows), 4),
        "executable_rate": round(sum(r["executable"] for r in rows) / len(rows), 4),
        # Share of rows expecting a tool call whose call returned non-empty data.
        "db_hit_rate": _rate(sum(r["db_hit"] for r in call_expected), len(call_expected)),
        # Share of executed calls that silently returned nothing.
        "empty_result_rate": _rate(sum(not r["db_hit"] for r in executed), len(executed)),
    }


def _refusal_metrics(rows: list[dict]) -> dict:
    refused = sum(r["refused"] for r in rows)
    should_refuse = sum(r["expected"] is None for r in rows)
    correct = sum(r["refused"] and r["expected"] is None for r in rows)
    return {"refusal_precision": _rate(correct, refused),
            "refusal_recall": _rate(correct, should_refuse)}


def summarize(results: list[dict]) -> dict:
    by_task = defaultdict(list)
    for result in results:
        by_task[result["task"]].append(result)
    summary = {task: _task_metrics(rows) for task, rows in by_task.items()}
    call_expected = [r for r in results if r["expected"] is not None]
    executed = [r for r in results if r["executable"]]
    return {
        "overall_count": len(results),
        "overall_exact_match_rate": (
            round(sum(r["exact_match"] for r in results) / len(results), 4) if results else 0.0
        ),
        "overall_db_hit_rate": _rate(sum(r["db_hit"] for r in call_expected), len(call_expected)),
        "overall_empty_result_rate": _rate(sum(not r["db_hit"] for r in executed), len(executed)),
        **_refusal_metrics(results),
        "by_task": summary,
    }


def decompose_errors(
    results: list[dict],
    *,
    valid_tools: set[str] | frozenset[str] | Sequence[str] | None = None,
) -> dict:
    """Break predictions into syntax/schema vs semantic routing/argument/refusal buckets.

    Separates failure modes that grammar-constrained decoding can fix (parse errors,
    unknown tools, non-executable argument schemas) from those that require
    fine-tuning (wrong tool selection, entity/argument extraction, refusal policy).
    """
    allowed = set(valid_tools) if valid_tools is not None else None
    counts = {
        "exact_match": 0,
        "parse_error": 0,
        "missed_refusal": 0,
        "false_refusal": 0,
        "unknown_tool": 0,
        "wrong_tool": 0,
        "wrong_args_same_tool": 0,
    }
    wrong_args_subtypes = {
        "not_executable": 0,
        "empty_db_result": 0,
        "wrong_value_with_db_hit": 0,
    }
    in_scope_total = 0
    in_scope_correct_tool = 0
    in_scope_executable = 0

    for row in results:
        expected = row.get("expected")
        predicted = row.get("predicted")
        parse_error = row.get("parse_error")

        if expected is not None:
            in_scope_total += 1
            if row.get("executable"):
                in_scope_executable += 1
            if (
                parse_error is None
                and isinstance(predicted, dict)
                and predicted.get("function") == expected.get("function")
            ):
                in_scope_correct_tool += 1

        if row.get("exact_match"):
            counts["exact_match"] += 1
            continue
        if parse_error is not None:
            counts["parse_error"] += 1
            continue
        if expected is None:
            counts["missed_refusal"] += 1
            continue
        if predicted is None:
            counts["false_refusal"] += 1
            continue

        pred_fn = predicted.get("function")
        exp_fn = expected.get("function")
        if allowed is not None and pred_fn not in allowed:
            counts["unknown_tool"] += 1
        elif allowed is None and not row.get("executable") and pred_fn != exp_fn:
            counts["unknown_tool"] += 1
        elif pred_fn != exp_fn:
            counts["wrong_tool"] += 1
        else:
            counts["wrong_args_same_tool"] += 1
            if not row.get("executable"):
                wrong_args_subtypes["not_executable"] += 1
            elif not row.get("db_hit"):
                wrong_args_subtypes["empty_db_result"] += 1
            else:
                wrong_args_subtypes["wrong_value_with_db_hit"] += 1

    total = len(results)
    schema_or_syntax_errors = (
        counts["parse_error"]
        + counts["unknown_tool"]
        + wrong_args_subtypes["not_executable"]
    )
    semantic_errors = (
        counts["wrong_tool"]
        + counts["missed_refusal"]
        + counts["false_refusal"]
        + wrong_args_subtypes["empty_db_result"]
        + wrong_args_subtypes["wrong_value_with_db_hit"]
    )
    return {
        "total": total,
        "counts": counts,
        "wrong_args_subtypes": wrong_args_subtypes,
        "rates": {
            "exact_match_rate": _rate(counts["exact_match"], total),
            "parse_error_rate": _rate(counts["parse_error"], total),
            "schema_or_syntax_error_rate": _rate(schema_or_syntax_errors, total),
            "semantic_error_rate": _rate(semantic_errors, total),
            "in_scope_tool_selection_accuracy": _rate(in_scope_correct_tool, in_scope_total),
            "in_scope_executable_rate": _rate(in_scope_executable, in_scope_total),
        },
    }

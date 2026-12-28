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

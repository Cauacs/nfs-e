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
    """Evaluate exact call matches and executability (not semantic correctness)."""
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


def _score(example: dict, raw: str, registry: Mapping[str, Callable]) -> dict:
    try:
        predicted = parse_tool_call(raw)
        parse_error = None
    except ValueError as error:
        predicted, parse_error = None, str(error)
    executable = False
    if predicted:
        try:
            fn = registry.get(predicted["function"])
            if fn:
                fn(**predicted["arguments"])
                executable = True
        except Exception:
            pass
    return {**example, "raw_output": raw, "predicted": predicted,
            "parse_error": parse_error,
            "exact_match": parse_error is None and predicted == example["expected"],
            "executable": executable}


def summarize(results: list[dict]) -> dict:
    by_task = defaultdict(list)
    for result in results:
        by_task[result["task"]].append(result)
    summary = {
        task: {
            "count": len(rows),
            "exact_match_rate": round(sum(r["exact_match"] for r in rows) / len(rows), 4),
            "executable_rate": round(sum(r["executable"] for r in rows) / len(rows), 4),
        }
        for task, rows in by_task.items()
    }
    return {
        "overall_count": len(results),
        "overall_exact_match_rate": (
            round(sum(r["exact_match"] for r in results) / len(results), 4) if results else 0.0
        ),
        "by_task": summary,
    }

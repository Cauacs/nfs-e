"""Score generated tool calls independently of model loading and file output."""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping

from .parsing import parse_tool_call


def evaluate(
    examples: Iterable[dict],
    generate: Callable[[str], str],
    registry: Mapping[str, Callable],
) -> list[dict]:
    """Evaluate exact call matches and executability (not semantic correctness)."""
    results = []
    for example in examples:
        raw = generate(example["question"])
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
        results.append({**example, "raw_output": raw, "predicted": predicted,
                        "parse_error": parse_error, "exact_match": predicted == example["expected"],
                        "executable": executable})
    return results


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

"""Parse the first FunctionGemma call from a generated continuation."""

import re

CALL_START = re.compile(r"(?:<start_function_call>|^\s*)\s*call\s*:\s*(\w+)\s*\{")
CALL_END = re.compile(r"\}\s*(?:<end_function_call>|(?=<start_function_response>|<end_of_turn>|<eos>|$))")
ARGUMENT = re.compile(
    r"\s*(?P<name>\w+)\s*:\s*(?:"
    r"<escape>(?P<str>(?:(?!<escape>).)*)<escape>"
    r"|(?P<bool>true|false)"
    r"|(?P<float>-?\d+\.\d+)"
    r"|(?P<int>-?\d+)"
    r")\s*(?P<sep>,|$)",
    re.DOTALL,
)


def _decode_argument(match: re.Match[str]):
    if match.group("str") is not None:
        return match.group("str")
    if match.group("bool") is not None:
        return match.group("bool") == "true"
    if match.group("float") is not None:
        return float(match.group("float"))
    return int(match.group("int"))


def parse_tool_call(output: str) -> dict | None:
    """Return the first call, None for plain text, or raise for malformed call syntax."""
    start = CALL_START.search(output)
    if start is None:
        if "<start_function_call>" in output or re.match(r"\s*call\s*:", output):
            raise ValueError("Malformed function call header")
        return None

    end = CALL_END.search(output, start.end())
    if end is None:
        raise ValueError("Function call has no closing brace")

    body = output[start.end():end.start()].strip()
    arguments = {}
    offset = 0
    while offset < len(body):
        arg = ARGUMENT.match(body, offset)
        if arg is None:
            raise ValueError(f"Malformed function arguments near {body[offset:]!r}")
        name = arg.group("name")
        if name in arguments:
            raise ValueError(f"Duplicate function argument: {name}")
        arguments[name] = _decode_argument(arg)
        offset = arg.end()
        if arg.group("sep") and offset == len(body):
            raise ValueError("Trailing comma in function arguments")

    return {"function": start[1], "arguments": arguments}

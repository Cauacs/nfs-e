"""Parse the first FunctionGemma call from a generated continuation."""

import re

CALL_START = re.compile(r"(?:<start_function_call>|^\s*)\s*call\s*:\s*(\w+)\s*\{")
CALL_END = re.compile(r"\}\s*(?:<end_function_call>|(?=<start_function_response>|<end_of_turn>|<eos>|$))")
STRING_ARGUMENT = re.compile(r"\s*(\w+)\s*:\s*<escape>((?:(?!<escape>).)*)<escape>\s*(,|$)", re.DOTALL)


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
        arg = STRING_ARGUMENT.match(body, offset)
        if arg is None:
            raise ValueError(f"Malformed function arguments near {body[offset:]!r}")
        name, value, separator = arg.groups()
        if name in arguments:
            raise ValueError(f"Duplicate function argument: {name}")
        arguments[name] = value
        offset = arg.end()
        if separator and offset == len(body):
            raise ValueError("Trailing comma in function arguments")

    return {"function": start[1], "arguments": arguments}

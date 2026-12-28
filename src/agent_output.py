"""Parse the agent's final response without executing generated code."""

import ast
import json
import re


_PREDICTION_START = re.compile(r"""\{\s*["'](?:answer|confidence|explanation)["']\s*:""")
_LITERAL_ERRORS = (SyntaxError, ValueError, TypeError, RecursionError)


def _prediction_sources(text):
    # Smolagents may append a serialized tool request to the final response.
    response, _, tools = text.partition("Calling tools:")
    yield response
    if "final_answer" not in tools:
        return
    try:
        calls = ast.literal_eval(tools[tools.index("["):tools.rindex("]") + 1])
    except _LITERAL_ERRORS:
        return
    if not isinstance(calls, list):
        return
    for call in calls:
        if not isinstance(call, dict):
            continue
        function = call.get("function", call)
        if not isinstance(function, dict):
            continue
        args = function.get("arguments")
        is_final = function.get("name") == "final_answer"
        if isinstance(args, str) and (is_final or "final_answer(" in args):
            yield args
        elif isinstance(args, dict) and is_final:
            yield repr(args)


def _python_predictions(source):
    # Bound parsing work on malformed responses with many unmatched braces.
    if len(source) > 100_000 or source.count("}") > 100:
        return
    for start in _PREDICTION_START.finditer(source):
        candidate = source[start.start():]
        for end in re.finditer("}", candidate):
            try:
                node = ast.parse(candidate[:end.end()], mode="eval").body
                if not isinstance(node, ast.Dict) or len(node.keys) != 3:
                    continue
                prediction = ast.literal_eval(node)
            except _LITERAL_ERRORS:
                continue
            if (
                set(prediction) == {"answer", "confidence", "explanation"}
                and type(prediction["answer"]) is bool
                and type(prediction["confidence"]) is int
                and 1 <= prediction["confidence"] <= 5
                and isinstance(prediction["explanation"], str)
                and prediction["explanation"].strip()
            ):
                yield prediction
                break


def parse_agent_output(text: str) -> dict:
    """Prefer the existing JSON result; only recover unambiguous Python literals."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("No JSON object found in string")
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        if len(text) > 100_000:
            raise
        result = None
        for source in _prediction_sources(text):
            for prediction in _python_predictions(source):
                if result is not None and prediction != result:
                    raise
                result = prediction
        if result is None:
            raise
        return result

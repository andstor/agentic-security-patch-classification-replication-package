import json
import unittest

from src.agent_output import parse_agent_output


class AgentOutputTests(unittest.TestCase):
    def test_json_still_takes_precedence(self):
        output = {"answer": False, "confidence": 2, "explanation": "Calling tools: none"}
        self.assertEqual(parse_agent_output(f"```json\n{json.dumps(output)}\n```"), output)

    def test_python_result_with_comments_and_braces(self):
        text = """Thought: examine {context}.
        <code>
        result = {
            'answer': False,  # not a fix
            'explanation': 'Unrelated change to {version}.',
            'confidence': 4,
        }
        final_answer(result)
        </code>"""
        self.assertEqual(parse_agent_output(text), {
            "answer": False, "confidence": 4, "explanation": "Unrelated change to {version}."
        })

    def test_serialized_final_answer_and_duplicate_result(self):
        result = {"answer": True, "confidence": 5, "explanation": "Matches the fix."}
        code = f"result = {result!r}\nfinal_answer(result)"
        for name, args in [("python_interpreter", code), ("final_answer", result)]:
            calls = [{"function": {"name": name, "arguments": args}}]
            text = f"Calling tools:\n{calls!r}"
            self.assertEqual(parse_agent_output(text), result)
            self.assertEqual(parse_agent_output(code + "\n" + text), result)

    def test_conflicts_and_nonfinal_tools_keep_original_error(self):
        result = {"answer": True, "confidence": 3, "explanation": "Example"}
        conflicting = dict(result, answer=False)
        calls = [{"function": {"name": "search", "arguments": result}}]
        for text in [f"{result}\n{conflicting}", f"Calling tools:\n{calls}"]:
            with self.assertRaises(json.JSONDecodeError) as caught:
                parse_agent_output(text)
            self.assertEqual(caught.exception.doc, text[text.index("{"):text.rindex("}") + 1])

    def test_invalid_or_nonliteral_predictions_are_not_recovered(self):
        for fields in ["'answer': 1", "'answer': bool(1)", "'answer': is_patch",
                       "'answer': True, 'answer': False", "'answer': False, 'extra': 0"]:
            with self.subTest(fields=fields), self.assertRaises(json.JSONDecodeError):
                parse_agent_output("{" + fields + ", 'confidence': 3, 'explanation': 'Example'}")
        for confidence, explanation in [(True, "Example"), (6, "Example"), (2, " ")]:
            with self.assertRaises(json.JSONDecodeError):
                parse_agent_output(repr(dict(answer=False, confidence=confidence, explanation=explanation)))

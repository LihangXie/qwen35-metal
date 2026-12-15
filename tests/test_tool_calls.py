"""Run from the project root with python -m unittest tests.test_tool_calls."""
import json
import unittest

from tools.tool_calls import normalize_messages, normalize_tools, parse_calls, split_stream

READ = {"type": "function", "function": {"name": "read", "parameters": {
    "type": "object", "required": ["path"], "additionalProperties": False,
    "properties": {"path": {"type": "string"}, "limit": {"type": "integer", "minimum": 1}},
}}}
CALL = """<tool_call>
<function=read>
<parameter=path>
001
</parameter>
<parameter=limit>
2
</parameter>
</function>
</tool_call>"""


class ToolCalls(unittest.TestCase):
    def setUp(self):
        _, self.validators = normalize_tools([READ], "auto")

    def test_roundtrip(self):
        text, calls = parse_calls("检查文件\n" + CALL, self.validators)
        self.assertEqual(text, "检查文件\n")
        args = {"path": "001", "limit": 2}
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), args)
        history = normalize_messages([
            dict(role="user", content="读取文件"),
            dict(role="assistant", content=None, tool_calls=calls),
            dict(role="tool", content="结果", tool_call_id=calls[0]["id"]),
        ])
        self.assertEqual(history[1]["tool_calls"][0]["function"]["arguments"], args)
        self.assertEqual(history[2], dict(role="tool", content="结果"))

    def test_stream(self):
        emitted = pending = ""
        for char in "请稍候\n" + CALL:
            piece, pending = split_stream(pending + char)
            emitted += piece
        self.assertEqual(emitted, "请稍候\n")
        self.assertEqual(pending, CALL)

    def test_invalid_calls_stay_text(self):
        for text in [CALL[:-1], CALL + " suffix", "Example: " + CALL,
                     CALL.replace("read", "write"), CALL.replace("path", "other"),
                     CALL.replace("limit", "path"), CALL.replace("2", "0"),
                     CALL + CALL[:-1]]:
            self.assertEqual(parse_calls(text, self.validators), (text, []))
        _, disabled = normalize_tools([READ], "none")
        self.assertEqual(parse_calls(CALL, disabled), (CALL, []))

    def test_multiple_calls(self):
        _, calls = parse_calls(CALL + "\n" + CALL, self.validators)
        self.assertEqual(len({c["id"] for c in calls}), 2)
        with self.assertRaises(ValueError):
            normalize_messages([dict(role="assistant", tool_calls=calls)])
        with self.assertRaises(ValueError):
            normalize_messages([dict(role="tool", tool_call_id="unknown", content="bad")])

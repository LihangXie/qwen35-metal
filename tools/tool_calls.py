"""Convert between OpenAI function calls and the Qwen3.5 chat template."""
import json
import re
from uuid import uuid4

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from referencing import Registry
from referencing.exceptions import Unresolvable

START = "<tool_call>"
NAME = re.compile(r"[A-Za-z0-9_.:-]+")
FUNCTION = re.compile(r"<tool_call>\s*<function=([^>]+)>\s*")
PARAM = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>\s*", re.S)
END = re.compile(r"</function>\s*</tool_call>\s*")


def normalize_tools(tools, choice):
    if choice not in (None, "auto", "none"):
        raise ValueError("Only tool_choice=auto or none is supported")
    if tools is None or choice == "none":
        return [], {}
    if not isinstance(tools, list):
        raise ValueError("tools must be an array")
    definitions, validators = [], {}
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError("Only function tools are supported")
        fn = tool.get("function")
        if not isinstance(fn, dict):
            raise ValueError("Missing function definition")
        name = fn.get("name")
        if not isinstance(name, str) or not NAME.fullmatch(name) or name in validators:
            raise ValueError("Invalid or duplicate tool name")
        schema = fn.get("parameters", {"type": "object", "properties": {}})
        if not isinstance(schema, dict) or schema.get("type", "object") != "object":
            raise ValueError("Tool parameters must be an object schema")
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            raise ValueError(f"Invalid parameters schema for {name}") from exc
        # Never retrieve external schemas from a URL supplied in a request.
        validators[name] = Draft202012Validator(schema, registry=Registry())
        definitions.append(tool)
    return definitions, validators


def normalize_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty array")
    result, pending = [], set()
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant", "tool"):
            raise ValueError("Invalid message role")
        role, content = m["role"], m.get("content")
        if role == "tool":
            cid = m.get("tool_call_id")
            if not isinstance(cid, str) or cid not in pending:
                raise ValueError("Unexpected tool_call_id")
            pending.remove(cid)
        elif pending:
            raise ValueError("Missing tool result")
        msg = dict(role=role, content=content)
        if m.get("tool_calls") is not None:
            if role != "assistant" or not isinstance(m["tool_calls"], list):
                raise ValueError("Expected assistant tool_calls array")
            calls = []
            for call in m["tool_calls"]:
                if not isinstance(call, dict) or call.get("type") != "function":
                    raise ValueError("Invalid function call")
                cid, fn = call.get("id"), call.get("function")
                if not isinstance(cid, str) or not cid or cid in pending or not isinstance(fn, dict):
                    raise ValueError("Invalid tool call ID or function")
                name, args = fn.get("name"), fn.get("arguments")
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(name, str) or not NAME.fullmatch(name) or not isinstance(args, dict):
                    raise ValueError("Invalid function name or arguments")
                pending.add(cid)
                calls.append(dict(function=dict(name=name, arguments=args)))
            if calls:
                msg["tool_calls"] = calls
                if content is None:
                    msg["content"] = ""
        if not isinstance(msg["content"], str):
            raise ValueError("Expected text message content")
        result.append(msg)
    if pending:
        raise ValueError("Missing tool result")
    return result


def split_stream(text):
    """Emit plain text now, retaining possible calls until generation stops."""
    marker = text.find(START)
    if marker < 0:
        # The tokenizer may split the marker anywhere, even inside its name.
        marker = next(i for i in range(max(0, len(text) - len(START)), len(text) + 1)
                      if START.startswith(text[i:]))
    return text[:marker], text[marker:]


def parse_calls(text, validators):
    """Accept a complete suffix of declared calls, or leave the whole answer as text."""
    first = text.find(START)
    if first < 0 or (first and text[first - 1] != "\n"):
        return text, []
    pos, calls = first, []
    while pos < len(text):
        match = FUNCTION.match(text, pos)
        if not match or match[1] not in validators:
            return text, []
        name, pos = match[1], match.end()
        validator = validators[name]
        props = validator.schema.get("properties", {})
        args = {}
        while param := PARAM.match(text, pos):
            key, value = param[1], param[2].removeprefix("\n").removesuffix("\n")
            if key in args or not NAME.fullmatch(key) or "<parameter=" in value or START in value:
                return text, []
            spec = props.get(key, {})
            if isinstance(spec, dict) and spec.get("type") in ("integer", "number", "boolean", "array", "object", "null"):
                try:
                    value = json.loads(value)
                except (ValueError, RecursionError):
                    return text, []
            args[key] = value
            pos = param.end()
        end = END.match(text, pos)
        if not end:
            return text, []
        try:
            if not validator.is_valid(args):
                return text, []
            encoded = json.dumps(args, ensure_ascii=False, allow_nan=False)
        except (ValueError, RecursionError, Unresolvable):
            return text, []
        calls.append(dict(id="call_" + uuid4().hex, type="function",
                          function=dict(name=name, arguments=encoded)))
        pos = end.end()
    return text[:first], calls

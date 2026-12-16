#!/usr/bin/env python3
"""Measure first visible text and steady decode over the local OpenAI SSE endpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
from urllib.request import Request, urlopen

from transformers import AutoTokenizer

if __package__:
    from .models import DEFAULT_MODEL, PRESETS
else:
    from models import DEFAULT_MODEL, PRESETS


def messages_for(tokenizer, target):
    text = ("An orchard has apple trees, pears and plums. The gardener records the weather, "
            "the soil temperature and the harvest for each season. ")
    task = "\nWrite a numbered list of 200 detailed recommendations for the gardener. Start with item 1."

    def messages(prefix):
        return [{"role": "user", "content": prefix + task}]

    def size(prefix):
        prompt = tokenizer.apply_chat_template(messages(prefix), tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        return len(tokenizer.encode(prompt, add_special_tokens=False, verbose=False))

    tokens = tokenizer.encode(text * (target // 10 + 1), add_special_tokens=False, verbose=False)
    length = target - size("")
    for _ in range(8):
        if length < 0:
            break
        prefix = tokenizer.decode(tokens[:length])
        diff = target - size(prefix)
        if not diff:
            return messages(prefix)
        length += diff
    raise ValueError(f"Cannot build a {target}-token prompt")


def measure(args, messages, target, limit):
    data = dict(model=args.model, messages=messages, stream=True, max_tokens=limit,
                stream_options={"include_usage": True}, temperature=0)
    req = Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                  data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    times, pieces = [], []
    usage = finish = None
    start = time.perf_counter()
    with urlopen(req, timeout=300) as response:
        for line in response:
            now = time.perf_counter()
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            event = json.loads(line[6:])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                if choice["delta"].get("content"):
                    times.append(now - start)
                    pieces.append(choice["delta"]["content"])
                finish = choice["finish_reason"] or finish
        else:
            raise RuntimeError("Missing SSE terminator")
    end = time.perf_counter() - start
    if not usage or usage["prompt_tokens"] != target or len(times) < 2:
        raise RuntimeError(f"Invalid stream or token count: {usage}")
    n = usage["completion_tokens"]
    return dict(**usage, finish=finish, ttft_ms=times[0] * 1000, elapsed_s=end,
                decode_tps=(n - 1) / (times[-1] - times[0]), chunks=len(times),
                sha256=hashlib.sha256("".join(pieces).encode()).hexdigest(),
                content_ms=[round(t * 1000, 3) for t in times])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 1024, 2048, 3840])
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--require-cold", action="store_true", help="Fail on prefix cache hits")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.repeat < 1 or not 2 <= args.tokens <= 1024:
        parser.error("Expected a valid port, repeat >= 1 and 2 to 1024 output tokens")
    if len(set(args.lengths)) != len(args.lengths) or min(args.lengths) < 1:
        parser.error("Input lengths must be unique and positive")
    checkpoint = args.checkpoint or PRESETS.get(args.model, PRESETS[DEFAULT_MODEL]).checkpoint
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    prompts = {n: messages_for(tokenizer, n) for n in args.lengths}
    measure(args, messages_for(tokenizer, 128), 128, 32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for trial in range(args.repeat):
        for n in args.lengths if trial % 2 == 0 else reversed(args.lengths):
            r = measure(args, prompts[n], n, args.tokens)
            cached = r.get("prompt_tokens_details", {}).get("cached_tokens")
            if args.require_cold and cached != 0:
                raise RuntimeError("Cold run requires reported cached_tokens=0. Start with --prefix-cache-slots 0.")
            rows.append(dict(trial=trial, **r))
            args.output.write_text(json.dumps(rows, indent=2))
            print(trial, n, r["completion_tokens"], r["chunks"], r["finish"],
                  round(r["ttft_ms"], 1), round(r["decode_tps"], 2), "cached", cached, flush=True)
    for n in prompts:
        group = [r for r in rows if r["prompt_tokens"] == n]
        rates = [r["decode_tps"] for r in group]
        print(n, "decode tok/s min/median/max", min(rates), statistics.median(rates), max(rates),
              "distinct outputs", len({r["sha256"] for r in group}))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Serve Qwen Metal workers over a local OpenAI-compatible API."""

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
import json
import logging
from pathlib import Path
import time
from uuid import uuid4

from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from tokenizers.decoders import DecodeStream
from transformers import AutoTokenizer
import uvicorn

if __package__:
    from .tool_calls import normalize_messages, normalize_tools, parse_calls, split_stream
else:
    from tool_calls import normalize_messages, normalize_tools, parse_calls, split_stream


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "weights/qwen35-q8-planar-joined-head4.bin"
MAX_BODY = 256 * 1024
MAX_OUTPUT = 1024
TERMINAL = {b"stop\n", b"length\n", b"cancelled\n"}
LOG = logging.getLogger("qwen.server")


class APIError(ValueError):
    def __init__(self, message, status=400, code=None):
        super().__init__(message)
        self.status = status
        self.code = code


class Engine:
    def __init__(self, args):
        self.args = args
        self.process = None
        self.online = False
        self.busy = False

    @property
    def ready(self):
        return self.online and self.process.returncode is None

    async def start(self):
        args = self.args
        self.process = await asyncio.create_subprocess_exec(
            str(args.binary.resolve()), str(args.weights.resolve()), "--worker-context", str(args.context),
            "--prefix-cache-slots", str(args.prefix_cache_slots),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, start_new_session=True,
        )
        if await asyncio.wait_for(self.process.stdout.readline(), 60) != b"ready\n":
            raise RuntimeError("Unexpected Metal worker startup response")
        self.online = True
        LOG.info("worker_ready pid=%d", self.process.pid)

    def abort(self):
        self.online = False
        with suppress(ProcessLookupError):
            self.process.kill()

    async def command(self, data):
        try:
            self.process.stdin.write(data)
            async with asyncio.timeout(self.args.worker_timeout):
                await self.process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, asyncio.TimeoutError) as exc:
            self.abort()
            raise APIError("Metal worker is unavailable", 503) from exc

    async def read(self):
        try:
            async with asyncio.timeout(self.args.worker_timeout):
                line = await self.process.stdout.readline()
        except asyncio.TimeoutError as exc:
            self.abort()
            raise APIError("Metal worker stalled", 503, "worker_timeout") from exc
        if not line:
            self.abort()
            raise APIError("Metal worker is unavailable", 503)
        return line

    async def cancel(self):
        """Drain the current response before reusing its pipe."""
        if not self.ready:
            return
        try:
            async with asyncio.timeout(3):
                await self.command(b"cancel\n")
                while await self.read() not in TERMINAL:
                    pass
        except (APIError, asyncio.TimeoutError):
            self.abort()
        except asyncio.CancelledError:
            self.abort()
            raise

    async def close(self):
        self.online = False
        if self.process is None:
            return
        self.process.stdin.close()
        try:
            await asyncio.wait_for(self.process.wait(), 3)
        except asyncio.TimeoutError:
            self.abort()
            await self.process.wait()


class Pool:
    def __init__(self, args):
        self.workers = [Engine(args) for _ in range(args.workers)]
        self.changed = asyncio.Event()
        self.timeout = args.queue_timeout

    @property
    def ready(self):
        return sum(worker.ready for worker in self.workers)

    async def supervise(self, worker):
        while True:
            code = await worker.process.wait()
            LOG.warning("worker_exit pid=%d code=%s", worker.process.pid, code)
            self.changed.set()
            # Never let an old request drain or cancel a replacement process.
            while worker.busy:
                self.changed.clear()
                await self.changed.wait()
            await worker.close()
            delay = 0.25
            while True:
                await asyncio.sleep(delay)
                try:
                    await worker.start()
                    self.changed.set()
                    break
                except (OSError, RuntimeError, asyncio.TimeoutError):
                    LOG.exception("worker restart failed")
                    await worker.close()
                    delay = min(10, delay * 2)

    @asynccontextmanager
    async def lease(self):
        try:
            async with asyncio.timeout(self.timeout):
                while True:
                    if not self.ready:
                        raise APIError("Metal workers are restarting", 503)
                    # Prefer the primary worker to retain locality for serial chats.
                    worker = next((w for w in self.workers if w.ready and not w.busy), None)
                    if worker:
                        break
                    self.changed.clear()
                    await self.changed.wait()
        except asyncio.TimeoutError as exc:
            raise APIError("Inference queue timed out", 429, "queue_timeout") from exc
        worker.busy = True
        try:
            yield worker
        finally:
            worker.busy = False
            self.changed.set()


async def read_json(request):
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise APIError("Content-Type must be application/json", 415)
    body = bytearray()
    async for piece in request.stream():
        if len(body) + len(piece) > MAX_BODY:
            raise APIError("Request body exceeds 256 KiB", 413)
        body.extend(piece)
    try:
        data = json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise APIError("Malformed JSON") from exc
    if not isinstance(data, dict):
        raise APIError("Request body must be a JSON object")
    return data


class Completion:
    def __init__(self, params, model, context, tokenizer):
        if params.get("model") != model:
            raise APIError("Unknown model. See GET /v1/models.", 404, "model_not_found")
        limits = [params[name] for name in ("max_tokens", "max_completion_tokens") if params.get(name) is not None]
        if any(type(limit) is not int or not 1 <= limit <= MAX_OUTPUT for limit in limits):
            raise APIError(f"Output limit must be an integer between 1 and {MAX_OUTPUT}")
        if len(limits) == 2 and limits[0] != limits[1]:
            raise APIError("max_tokens and max_completion_tokens disagree")
        self.limit = limits[0] if limits else 256
        for name, supported in (("temperature", 0), ("top_p", 1), ("n", 1)):
            value = params.get(name)
            if value is not None and (type(value) not in (int, float) or value != supported):
                raise APIError(f"Only {name}={supported} is supported")
        unknown = params.keys() - {
            "model", "messages", "max_tokens", "max_completion_tokens",
            "temperature", "top_p", "n", "stream", "stream_options", "tools", "tool_choice",
        }
        if any(params[name] is not None for name in unknown):
            raise APIError("Unsupported request parameters", code="unsupported_parameter")
        self.stream = params.get("stream", False)
        if type(self.stream) is not bool:
            raise APIError("stream must be a boolean")
        stream_options = params.get("stream_options")
        self.include_usage = False
        if stream_options is not None:
            if (not self.stream or not isinstance(stream_options, dict)
                    or stream_options.keys() - {"include_usage"}
                    or type(stream_options.get("include_usage", False)) is not bool):
                raise APIError("stream_options only supports include_usage with stream=true")
            self.include_usage = stream_options.get("include_usage", False)

        try:
            tools, self.validators = normalize_tools(params.get("tools"), params.get("tool_choice"))
            messages = normalize_messages(params.get("messages"))
        except ValueError as exc:
            raise APIError(str(exc)) from exc
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tools=tools or None,
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            self.prompt = tokenizer.encode(prompt, add_special_tokens=False, verbose=False)
        except Exception as exc:
            raise APIError("Invalid messages for the Qwen chat template") from exc
        remaining = max(0, context - len(self.prompt))
        if self.limit > remaining:
            raise APIError(
                f"Context limit is {context} tokens. Input uses {len(self.prompt)} tokens, "
                f"leaving {remaining} for generation.",
                code="context_length_exceeded",
            )

        self.model = model
        self.id = "chatcmpl-" + uuid4().hex
        self.created = int(time.time())
        self.output = []
        self.started = False
        self.status = "disconnected"
        self.cached = 0
        self.queue_ms = self.prefill_ms = 0
        self.first = self.last = None
        self.finish = "disconnected"

    def log(self, status, start):
        ttft = (self.first - start) * 1000 if self.first else None
        rate = (len(self.prompt) - self.cached) * 1000 / self.prefill_ms if self.prefill_ms else None
        decode = (len(self.output) - 1) / (self.last - self.first) if self.first and self.last > self.first else None
        LOG.info("status=%s duration_ms=%.1f input_tokens=%d cached_tokens=%d output_tokens=%d "
                 "queue_ms=%.1f ttft_ms=%s prefill_ms=%.1f prefill_tok_s=%s decode_tok_s=%s finish_reason=%s",
                 status, (time.monotonic() - start) * 1000, len(self.prompt), self.cached, len(self.output),
                 self.queue_ms, round(ttft, 2) if ttft is not None else "-", self.prefill_ms,
                 round(rate, 2) if rate else "-", round(decode, 2) if decode else "-", self.finish)

    def envelope(self, object_type, **fields):
        return dict(id=self.id, object=object_type, created=self.created, model=self.model, **fields)

    def usage(self):
        return dict(prompt_tokens=len(self.prompt), completion_tokens=len(self.output),
                    prompt_tokens_details={"cached_tokens": self.cached},
                    total_tokens=len(self.prompt) + len(self.output))

    def chunk(self, delta, finish=None, *, usage=False):
        choices = [] if usage else [dict(index=0, delta=delta, finish_reason=finish)]
        fields = dict(choices=choices)
        if self.include_usage:
            fields["usage"] = self.usage() if usage else None
        return self.envelope("chat.completion.chunk", **fields)


async def event(send, data, more=True):
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    await send({"type": "http.response.body", "body": f"data: {text}\n\n".encode(), "more_body": more})


def error_body(error):
    kind = {429: "rate_limit_error", 500: "server_error", 503: "server_error"}
    return {"error": {"message": str(error), "type": kind.get(error.status, "invalid_request_error"),
                      "param": None, "code": error.code}}


async def watch_disconnect(receive):
    while (await receive())["type"] != "http.disconnect":
        pass


class Service:
    def __init__(self, engine, tokenizer, args):
        self.engine = engine
        self.tokenizer = tokenizer
        self.model = args.model_id
        self.context = args.context
        self.port = args.port
        self.slots = args.workers + args.queue_size
        self.admitted = 0

    async def __call__(self, scope, receive, send):
        request = Request(scope, receive)
        completion = None
        start = time.monotonic()
        status = 500
        try:
            path, method = scope["path"], request.method
            hosts = {"127.0.0.1", "localhost", f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
            if (request.headers.get("host", "").lower() not in hosts or "origin" in request.headers):
                raise APIError("Only local clients are allowed", 403)
            if path == "/health" and method == "GET":
                if not self.engine.ready:
                    raise APIError("Metal worker is unavailable", 503)
                status = 200
                await JSONResponse({"status": "ready", "model": self.model, "workers_ready": self.engine.ready})(scope, receive, send)
            elif path == "/v1/models" and method == "GET":
                status = 200
                data = [{"id": self.model, "object": "model", "created": 0, "owned_by": "local"}]
                await JSONResponse({"object": "list", "data": data})(scope, receive, send)
            elif path == "/v1/chat/completions" and method == "POST":
                params = await read_json(request)
                if not self.engine.ready:
                    raise APIError("Metal worker is unavailable", 503)
                if self.admitted >= self.slots:
                    raise APIError("Inference queue is full", 429, "queue_full")
                completion = Completion(params, self.model, self.context, self.tokenizer)
                await self.run(completion, scope, receive, send)
                status = completion.status
            elif path in ("/health", "/v1/models", "/v1/chat/completions"):
                raise APIError("Method not allowed", 405)
            else:
                raise APIError("Endpoint not found", 404)
        except ClientDisconnect:
            status = "disconnected"
        except APIError as exc:
            status = exc.status
            if completion:
                completion.finish = exc.code or "error"
            if completion and completion.started:
                await event(send, error_body(exc), more=False)
            else:
                await JSONResponse(error_body(exc), status_code=status)(scope, receive, send)
        finally:
            if scope["path"] == "/v1/chat/completions":
                if completion:
                    completion.log(status, start)
                else:
                    LOG.info("status=%s duration_ms=%.1f finish_reason=rejected", status,
                             (time.monotonic() - start) * 1000)

    async def run(self, completion, scope, receive, send):
        self.admitted += 1
        job = asyncio.create_task(self.generate(completion, scope, receive, send))
        disconnect = asyncio.create_task(watch_disconnect(receive))
        try:
            await asyncio.wait((job, disconnect), return_when=asyncio.FIRST_COMPLETED)
            if job.done():
                await job
        finally:
            job.cancel()
            disconnect.cancel()
            await asyncio.gather(job, disconnect, return_exceptions=True)
            self.admitted -= 1

    async def generate(self, reply, scope, receive, send):
        queued = time.monotonic()
        try:
            async with self.engine.lease() as worker:
                reply.queue_ms = (time.monotonic() - queued) * 1000
                await self.infer(worker, reply, send)
        finally:
            if not reply.queue_ms:
                reply.queue_ms = (time.monotonic() - queued) * 1000

        text = self.tokenizer.decode(reply.output, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        calls = []
        if reply.validators and reply.finish == "stop":
            text, calls = parse_calls(text, reply.validators)
            if calls:
                reply.finish = "tool_calls"
        if reply.stream:
            if reply.emitted < len(text):
                await event(send, reply.chunk({"content": text[reply.emitted:]}))
            if calls:
                await event(send, reply.chunk({"tool_calls": [dict(index=i, **c) for i, c in enumerate(calls)]}))
            await event(send, reply.chunk({}, reply.finish))
            if reply.include_usage:
                await event(send, reply.chunk({}, usage=True))
            await event(send, "[DONE]", more=False)
        else:
            message = dict(role="assistant", content=text)
            if calls:
                message.update(content=text or None, tool_calls=calls)
            choice = dict(index=0, message=message, finish_reason=reply.finish)
            result = reply.envelope("chat.completion", choices=[choice], usage=reply.usage())
            await JSONResponse(result)(scope, receive, send)
        reply.status = 200

    async def infer(self, worker, reply, send):
        command = " ".join(map(str, [reply.limit, self.tokenizer.eos_token_id, *reply.prompt])) + "\n"
        running = True
        try:
            await worker.command(command.encode("ascii"))
            if reply.stream:
                decoder = DecodeStream(skip_special_tokens=True)
                reply.emitted = 0
                pending = ""
                await send({"type": "http.response.start", "status": 200, "headers": [
                    (b"content-type", b"text/event-stream; charset=utf-8"),
                    (b"cache-control", b"no-cache"),
                ]})
                reply.started = True
                await event(send, reply.chunk({"role": "assistant", "content": ""}))
            while True:
                line = await worker.read()
                if line in TERMINAL:
                    running = False
                    reply.finish = line.decode("ascii").strip()
                    break
                if line.startswith(b"prefill "):
                    _, cached, ms = line.split()
                    reply.cached, reply.prefill_ms = int(cached), float(ms)
                    continue
                reply.last = time.monotonic()
                if reply.first is None:
                    reply.first = reply.last
                token = int(line)
                reply.output.append(token)
                if reply.stream:
                    piece = decoder.step(self.tokenizer.backend_tokenizer, token)
                    if reply.validators:
                        piece, pending = split_stream(pending + (piece or ""))
                    if piece:
                        await event(send, reply.chunk({"content": piece}))
                        reply.emitted += len(piece)
        finally:
            if running:
                await worker.cancel()



async def serve(args):
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:
        raise RuntimeError("The checkpoint must provide a fast Qwen tokenizer and EOS token")
    engine = Pool(args)
    supervisors = []
    try:
        for worker in engine.workers:
            await worker.start()
            supervisors.append(asyncio.create_task(engine.supervise(worker)))
        server = uvicorn.Server(uvicorn.Config(
            Service(engine, tokenizer, args), host="127.0.0.1", port=args.port,
            lifespan="off", ws="none", access_log=False, timeout_graceful_shutdown=1,
        ))
        await server.serve()
    finally:
        for task in supervisors:
            task.cancel()
        await asyncio.gather(*supervisors, return_exceptions=True)
        await asyncio.gather(*(worker.close() for worker in engine.workers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "weights/hf35")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/qwen-metal")
    parser.add_argument("--model-id", default="qwen3.5-0.8b")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--queue-size", type=int, default=4, help="Maximum waiting requests")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--prefix-cache-slots", type=int, choices=range(9), default=4)
    parser.add_argument("--queue-timeout", type=float, default=30)
    parser.add_argument("--worker-timeout", type=float, default=120)
    args = parser.parse_args()
    if not (0 < args.queue_timeout < float("inf") and 0 < args.worker_timeout < float("inf")):
        parser.error("Timeouts must be positive finite seconds")
    if not (1 <= args.port <= 65535 and args.context >= 2 and args.queue_size >= 0 and args.model_id):
        parser.error("Expected a valid port, context >= 2, nonnegative queue size and a model ID")
    if args.weights == DEFAULT_WEIGHTS and not args.weights.is_file():
        parser.error("Missing default weights. Run tools/pack.py with --q8-planar-joined --int4-head "
                     "as shown in README.md, or select an existing file with --weights.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        pass
    except (APIError, OSError, RuntimeError, asyncio.TimeoutError) as exc:
        parser.exit(1, f"Service failed: {exc}\n")


if __name__ == "__main__":
    main()

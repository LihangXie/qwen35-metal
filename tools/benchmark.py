#!/usr/bin/env python3
"""Run 24 fixed, first-turn MT-Bench prompts against the Qwen text engine."""
import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

from transformers import AutoTokenizer

REVISION = "587d5cfa1609a43d192cedb8441cac3c17db105d"
DATASET_URL = (f"https://raw.githubusercontent.com/lm-sys/FastChat/{REVISION}"
               "/fastchat/llm_judge/data/mt_bench/question.jsonl")
DATASET_SHA256 = "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7"
IDS = (81, 85, 88, 91, 98, 99, 104, 107, 108, 116, 117, 120,
       122, 125, 130, 131, 139, 140, 141, 144, 150, 152, 157, 159)
OUTPUT_TOKENS = 16


def load_requests(dataset, checkpoint, question_ids=IDS):
    if dataset.exists():
        data = dataset.read_bytes()
    else:
        with urlopen(DATASET_URL, timeout=30) as source:
            data = source.read()
    if hashlib.sha256(data).hexdigest() != DATASET_SHA256:
        raise ValueError("MT-Bench dataset differs from the pinned upstream version")
    if not dataset.exists():
        dataset.parent.mkdir(parents=True, exist_ok=True)
        dataset.write_bytes(data)
    questions = {row["question_id"]: row for row in map(json.loads, data.splitlines())}
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    requests = []
    for question_id in question_ids:
        entry = questions[question_id]
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": entry["turns"][0]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        ids = tokenizer.encode(text, add_special_tokens=False)
        requests.append((question_id, entry["category"], ids))
    return requests


def run_request(binary, model, backend, ids, chunk, block_gdn, profile_mode,
                q8_gemv_packed=False, q8_fused_mlp=False, q8_lm_head_split=False, gdn_single=False, q8_fast=False,
                decode_batch=1, bf16_gemv=False, runtime_stats=False, gpu_top_k=0, seed=0,
                fuse_decode=False, decode_async=False, flash_decode=False, profile_prefill=False):
    cmd = [str(binary.resolve()), str(model), "--backend", backend, "--benchmark",
           "--prefill-chunk", str(chunk), "--generate", str(OUTPUT_TOKENS), *map(str, ids)]
    if bf16_gemv:
        cmd.append("--bf16-gemv")
    if runtime_stats:
        cmd.append("--runtime-stats")
    if decode_batch > 1:
        cmd += ["--decode-batch", str(decode_batch)]
    if gpu_top_k:
        cmd += ["--gpu-top-k", str(gpu_top_k), "--seed", str(seed)]
    if fuse_decode:
        cmd.append("--fuse-decode")
    if flash_decode:
        cmd.append("--flash-decode")
    if decode_async:
        cmd.append("--decode-async")
    if block_gdn:
        cmd.append("--gdn-block")
    if gdn_single:
        cmd.append("--gdn-single")
    if profile_prefill:
        cmd.append("--profile-prefill")
    if profile_mode:
        cmd += ["--profile-decode", profile_mode]
    if q8_gemv_packed:
        cmd.append("--q8-gemv-packed")
    if q8_fused_mlp:
        cmd.append("--q8-fused-mlp")
    if q8_lm_head_split:
        cmd.append("--q8-lm-head-split")
    if q8_fast:
        cmd.append("--q8-fast")
    start = time.perf_counter()
    result = subprocess.run(cmd, capture_output=True, text=True)
    process_ms = (time.perf_counter() - start) * 1000
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    record = next((line[6:] for line in result.stderr.splitlines() if line.startswith("BENCH ")), None)
    if record is None:
        raise ValueError("engine did not emit benchmark data; rebuild it")
    values = json.loads(record)
    tokens = [int(line) for line in result.stdout.splitlines()]
    marks = values.pop("token_ms")
    if len(tokens) != OUTPUT_TOKENS or len(marks) != OUTPUT_TOKENS:
        raise ValueError("engine did not generate the fixed number of tokens")
    prefill_ms = values.get("prefill_to_logits_ms")
    if prefill_ms is not None:
        if prefill_ms <= 0 or prefill_ms > marks[0]:
            raise ValueError("invalid prefill measurement")
        values["prefill_tok_s"] = 1000 * len(ids) / prefill_ms
    gaps = [end - begin for begin, end in zip(marks, marks[1:])]
    if marks[0] <= 0 or marks[-1] <= marks[0] or any(gap < 0 or (gap == 0 and decode_batch == 1) for gap in gaps):
        raise ValueError("invalid time measurements")
    if profile_prefill:
        line = next((line for line in result.stderr.splitlines() if line.startswith("PREFILL_PROFILE ")), "")
        profile = json.loads(line.removeprefix("PREFILL_PROFILE "))
        if profile["steps"] != len(ids):
            raise ValueError("prefill profile does not match prompt length")
        values["prefill_profile"] = profile
    if profile_mode:
        profile_line = next((line[8:] for line in result.stderr.splitlines() if line.startswith("PROFILE ")), None)
        if profile_line is None:
            raise ValueError("engine did not emit decode profiling data; rebuild it")
        profile = json.loads(profile_line)
        if profile["steps"] != len(gaps) or profile["mode"] != profile_mode:
            raise ValueError("decode profile does not match generated token count or requested mode")
        values["decode_profile"] = profile
    return dict(values, input_tokens=len(ids), output_tokens=len(tokens), generated_ids=tokens,
                ttft_ms=marks[0], itl_ms=gaps, tpot_ms=statistics.mean(gaps), e2e_ms=marks[-1],
                decode_tok_s=1000 * len(gaps) / sum(gaps), process_ms=process_ms)


def distribution(values):
    values = sorted(values)

    def percentile(fraction):
        index = fraction * (len(values) - 1)
        left = int(index)
        right = min(len(values) - 1, left + 1)
        return values[left] + (values[right] - values[left]) * (index - left)

    return dict(mean=statistics.mean(values), p50=percentile(0.5),
                p95=percentile(0.95), p99=percentile(0.99))


def summarize(rows):
    seconds = sum(row["e2e_ms"] for row in rows) / 1000
    inputs = sum(row["input_tokens"] for row in rows)
    outputs = sum(row["output_tokens"] for row in rows)
    gaps = [gap for row in rows for gap in row["itl_ms"]]
    result = {metric: distribution(row[metric] for row in rows)
              for metric in ("ttft_ms", "tpot_ms", "e2e_ms", "process_ms")}
    result["itl_ms"] = distribution(gaps)
    result.update(
        requests=len(rows), input_tokens=inputs, output_tokens=outputs,
        requests_per_s=len(rows) / seconds, input_tok_s=inputs / seconds,
        output_tok_s=outputs / seconds, total_tok_s=(inputs + outputs) / seconds,
        decode_tok_s=1000 * len(gaps) / sum(gaps),
        peak_rss_bytes=max(row["peak_rss_bytes"] for row in rows),
        max_scratch_bytes=max(row["scratch_bytes"] for row in rows),
    )
    if "prefill_tok_s" in rows[0]:
        result["prefill_tok_s"] = distribution([row["prefill_tok_s"] for row in rows])
        result["prefill_to_logits_ms"] = distribution([row["prefill_to_logits_ms"] for row in rows])
    if "runtime_stats" in rows[0]:
        result["runtime"] = {}
        for phase, tokens in (("prefill", inputs), ("decode", outputs - len(rows))):
            records = [row["runtime_stats"][phase] for row in rows]
            per_token = {key: sum(record[key] for record in records) / tokens for key in records[0]}
            if per_token["gpu_timed_buffers"] != per_token["command_buffers"]:
                per_token["gpu_ms"] = None
            result["runtime"][phase] = per_token
    for phase in ("prefill_profile", "decode_profile"):
        if phase not in rows[0]:
            continue
        profiles = [row[phase] for row in rows]
        steps = sum(p["steps"] for p in profiles)
        metrics = {key: sum(p[key] for p in profiles) / steps
                   for key in profiles[0] if key.endswith("_ms")}
        ops = {}
        for p in profiles:
            for name, stat in p["ops"].items():
                total = ops.setdefault(name, dict(calls=0, ms_per_token=0))
                total["calls"] += stat["calls"]
                total["ms_per_token"] += stat["ms"] / steps
        result[phase] = dict(timing=profiles[0]["timing"], mode=profiles[0]["mode"],
                             steps=steps, ms_per_token=metrics, ops=ops)
        if "sampled_passes" in profiles[0]:
            result[phase]["sampled_passes_per_token"] = (
                sum(p["sampled_passes"] for p in profiles) / steps
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/hf35"))
    parser.add_argument("--dataset", type=Path, default=Path("build/mt-bench.jsonl"))
    parser.add_argument("--binary", type=Path, default=Path("build/qwen-metal"))
    parser.add_argument("--backend", choices=("metal", "metal-step", "cpu"), default="metal")
    parser.add_argument("--model", type=Path, action="append", help="repeat for multiple weight files")
    parser.add_argument("--prefill-chunk", type=int, choices=range(1, 33), default=1)
    parser.add_argument("--question-id", type=int, action="append", choices=IDS)
    parser.add_argument("--profile-prefill", action="store_true")
    parser.add_argument("--profile-decode",
                        choices=("stages", "ops", "budget", "budget-detail", "budget-kernels"))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("build/mt-bench-results.json"))
    parser.add_argument("--gdn-block", action="store_true")
    parser.add_argument("--gdn-single", action="store_true")
    parser.add_argument("--q8-gemv-packed", action="store_true")
    parser.add_argument("--q8-fused-mlp", action="store_true")
    parser.add_argument("--q8-lm-head-split", action="store_true")
    parser.add_argument("--q8-fast", action="store_true")
    parser.add_argument("--decode-batch", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--gpu-top-k", type=int, choices=range(1, 33), default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fuse-decode", action="store_true")
    parser.add_argument("--flash-decode", action="store_true")
    parser.add_argument("--decode-async", action="store_true")
    parser.add_argument("--bf16-gemv", action="store_true")
    parser.add_argument("--runtime-stats", action="store_true")
    args = parser.parse_args()
    if (args.bf16_gemv or args.runtime_stats) and args.backend == "cpu":
        parser.error("Metal is required by --bf16-gemv and --runtime-stats")
    if args.decode_batch > 1 and (args.backend != "metal" or args.profile_decode):
        parser.error("--decode-batch greater than 1 requires metal without per-token profiling")
    if args.gpu_top_k and (args.backend != "metal" or args.profile_decode):
        parser.error("--gpu-top-k requires metal without per-token profiling")
    if args.fuse_decode and (not args.model or args.backend == "cpu"):
        parser.error("--fuse-decode requires an explicit planar Q8 model and a Metal backend")
    if args.flash_decode and not args.fuse_decode:
        parser.error("--flash-decode requires --fuse-decode")
    if args.decode_async and (not args.gpu_top_k or args.decode_batch != 1):
        parser.error("--decode-async requires --gpu-top-k with single-token decode")
    if not 0 <= args.seed <= 0xffffffff:
        parser.error("--seed must be a 32-bit unsigned integer")
    if args.gdn_block and args.prefill_chunk == 1:
        parser.error("--gdn-block requires --prefill-chunk greater than 1")
    if args.gdn_single and args.backend == "cpu":
        parser.error("--gdn-single requires a Metal backend")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    q8_feature = args.q8_gemv_packed or args.q8_fused_mlp or args.q8_lm_head_split or args.q8_fast
    if q8_feature and args.backend == "cpu":
        parser.error("Q8 Metal kernel options require a Metal backend")
    models = args.model or [Path("weights/qwen35-q8.bin")]
    if not args.model and args.bf16_gemv:
        models = [Path("weights/qwen35-bf16.bin")]
    elif not args.model and not q8_feature:
        models.insert(0, Path("weights/qwen35-bf16.bin"))
    if args.prefill_chunk > 1 and not args.model:
        parser.error("select BF16, planar Q8 or INT4 weights explicitly with --model for chunked prefill")
    if args.profile_prefill and args.backend != "metal":
        parser.error("--profile-prefill requires Metal")
    if args.profile_decode and args.backend == "metal-step":
        parser.error("decode profiling uses cpu or metal")
    if args.profile_decode in ("budget", "budget-detail", "budget-kernels") and (
        args.backend != "metal" or args.q8_fused_mlp
    ):
        parser.error("decode budget requires Metal and separate MLP projections")
    question_ids = tuple(dict.fromkeys(args.question_id)) if args.question_id else IDS
    requests = load_requests(args.dataset, args.checkpoint, question_ids)
    groups = []
    for model in models:
        rows = []
        for trial in range(args.repeat):
            for question_id, category, ids in requests:
                row = run_request(args.binary, model, args.backend, ids, args.prefill_chunk,
                                  args.gdn_block, args.profile_decode, args.q8_gemv_packed,
                                  args.q8_fused_mlp, args.q8_lm_head_split, args.gdn_single, args.q8_fast,
                                  args.decode_batch, args.bf16_gemv, args.runtime_stats, args.gpu_top_k,
                                  args.seed, args.fuse_decode, args.decode_async, args.flash_decode, args.profile_prefill)
                row.update(question_id=question_id, category=category, trial=trial + 1)
                rows.append(row)
                print(f"{model.stem} {len(rows)}/{len(requests) * args.repeat}: "
                      f"id={question_id}, input={len(ids)}, TTFT={row['ttft_ms']:.1f} ms, "
                      f"decode={row['decode_tok_s']:.2f} tok/s", flush=True)
        summary = summarize(rows)
        groups.append(dict(model=str(model), weight_bytes=model.stat().st_size,
                           summary=summary, requests=rows))
        print(json.dumps(summary, indent=2), flush=True)
    report = dict(dataset="MT-Bench", revision=REVISION, dataset_sha256=DATASET_SHA256,
                  question_ids=question_ids, generated_tokens_per_request=OUTPUT_TOKENS,
                  profile_prefill=args.profile_prefill, profile_decode=args.profile_decode, q8_gemv_packed=args.q8_gemv_packed,
                  q8_fused_mlp=args.q8_fused_mlp, q8_lm_head_split=args.q8_lm_head_split,
                  backend=args.backend, prefill_chunk=args.prefill_chunk, gdn_block=args.gdn_block,
                  gdn_single=args.gdn_single, q8_fast=args.q8_fast,
                  decode_batch=args.decode_batch, bf16_gemv=args.bf16_gemv, runtime_stats=args.runtime_stats,
                  gpu_top_k=args.gpu_top_k, seed=args.seed, fuse_decode=args.fuse_decode,
                  decode_async=args.decode_async, flash_decode=args.flash_decode,
                  repeat=args.repeat, platform=platform.platform(), groups=groups)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()

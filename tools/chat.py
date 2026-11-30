#!/usr/bin/env python3
"""Use the original Qwen tokenizer around the token-only runtime."""
import argparse
from pathlib import Path
import subprocess

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--prefill-chunk", type=int, choices=range(1, 33), default=1)
    parser.add_argument("--backend", choices=("cpu", "metal", "metal-step"), default="cpu")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--gdn-block", action="store_true")
    parser.add_argument("--gdn-single", action="store_true")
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
    args = parser.parse_args()
    if args.decode_batch > 1 and args.backend != "metal":
        parser.error("--decode-batch greater than 1 requires the metal backend")
    if args.gpu_top_k and args.backend != "metal":
        parser.error("--gpu-top-k requires the metal backend")
    if args.fuse_decode and args.backend == "cpu":
        parser.error("--fuse-decode requires a Metal backend")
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

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    tokens = tokenizer.encode(text, add_special_tokens=False)
    binary = args.binary or Path("build/qwen" if args.backend == "cpu" else "build/qwen-metal")
    cmd = [str(binary.resolve()), str(args.model), "--backend", args.backend,
           "--prefill-chunk", str(args.prefill_chunk), "--generate", str(args.steps),
           "--decode-batch", str(args.decode_batch), "--eos", str(tokenizer.eos_token_id), *map(str, tokens)]
    if args.gdn_block:
        cmd.append("--gdn-block")
    if args.gdn_single:
        cmd.append("--gdn-single")
    if args.q8_fused_mlp:
        cmd.append("--q8-fused-mlp")
    if args.q8_lm_head_split:
        cmd.append("--q8-lm-head-split")
    if args.bf16_gemv:
        cmd.append("--bf16-gemv")
    if args.q8_fast:
        cmd.append("--q8-fast")
    if args.gpu_top_k:
        cmd += ["--gpu-top-k", str(args.gpu_top_k), "--seed", str(args.seed)]
    if args.fuse_decode:
        cmd.append("--fuse-decode")
    if args.flash_decode:
        cmd.append("--flash-decode")
    if args.decode_async:
        cmd.append("--decode-async")
    ids = [int(line) for line in subprocess.check_output(cmd, text=True).splitlines()]
    print(tokenizer.decode(ids, skip_special_tokens=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Check every prompt-position logit and greedy token against Transformers."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration

from models import PRESETS
from pack import group64_bits, int4_weight_format, pack, packed_layout, text_config


def fixture(path, int4=False):
    torch.manual_seed(304)
    c = Qwen3_5TextConfig(
        hidden_size=64, intermediate_size=128 if int4 else 96, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_key_head_dim=16, linear_value_head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        vocab_size=256, max_position_embeddings=256, tie_word_embeddings=True, eos_token_id=255,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                         "partial_rotary_factor": 0.5, "mrope_section": [3, 3, 2]})
    model = Qwen3_5ForCausalLM(c)
    with torch.no_grad():
        for layer in model.model.layers:
            if layer.block_type == "full_attention":
                for norm in (layer.self_attn.q_norm, layer.self_attn.k_norm):
                    norm.weight.uniform_(-0.25, 0.25)
    model.to(torch.bfloat16).save_pretrained(path)


def read_group64(stream, offset, elements, first, count, bits):
    n = count * 64
    if bits == 8:
        stream.seek(offset + first * 64)
        signed = np.frombuffer(stream.read(n), dtype="i1")
    else:
        stream.seek(offset + first * 32)
        packed = np.frombuffer(stream.read(n // 2), dtype="u1")
        code = ((packed[:, None] >> np.array([0, 4], dtype="u1")) & 15).ravel()
        if bits == 6:
            stream.seek(offset + elements // 2 + first * 16)
            packed = np.frombuffer(stream.read(n // 4), dtype="u1")
            high = ((packed[:, None] >> np.array([0, 2, 4, 6], dtype="u1")) & 3).ravel()
            code |= high << 4
        signed = code.astype("i2") - (1 << (bits - 1))
    stream.seek(offset + elements // 8 * bits + first * 4)
    scales = np.frombuffer(stream.read(count * 4), dtype="<f4")
    return (signed.reshape(-1, 64) * scales[:, None]).ravel()


def reference(checkpoint, packed, prompt, weight_format):
    config = json.loads((checkpoint / "config.json").read_text())
    model_type = Qwen3_5ForConditionalGeneration if "text_config" in config else Qwen3_5ForCausalLM
    model = model_type.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager").eval()
    if weight_format:
        # Independently dequantize the packed matrices for the numerical reference.
        offset = 96
        weights = model.state_dict()
        with packed.open("rb") as stream, torch.no_grad():
            magic = stream.read(8)
            joined = magic in (b"QW35TX02", b"QW35TX03")
            for group in packed_layout(config, joined):
                offset += -offset % 16
                if weight_format == 2 and len(group[0][1]) == 2:
                    elements = sum(math.prod(shape) for _, shape in group)
                    first_block = 0
                    for name, shape in group:
                        blocks = math.prod(shape) // 32
                        for start in range(0, blocks, 65536):
                            count = min(65536, blocks - start)
                            first = first_block + start
                            stream.seek(offset + first * 32)
                            quants = np.frombuffer(stream.read(count * 32), dtype="i1").reshape(-1, 32)
                            stream.seek(offset + elements + first * 4)
                            scales = np.frombuffer(stream.read(count * 4), dtype="<f4")
                            values = (scales[:, None] * quants).reshape(-1)
                            weights[name].view(-1)[start * 32:(start + count) * 32].copy_(torch.from_numpy(values))
                        first_block += blocks
                    offset += elements // 32 * 36
                    continue
                name, shape = group[0]
                if len(shape) != 2:
                    offset += math.prod(shape) * 4
                    continue
                if weight_format >= 3:
                    elements = math.prod(shape)
                    blocks, bits = elements // 64, group64_bits(weight_format, name)
                    for first in range(0, blocks, 32768):
                        count = min(32768, blocks - first)
                        values = read_group64(stream, offset, elements, first, count, bits)
                        weights[name].view(-1)[first * 64:(first + count) * 64].copy_(torch.from_numpy(values))
                    offset += elements // 8 * bits + blocks * 4
                    continue
                blocks = shape[0] * shape[1] // 32
                stream.seek(offset)
                dtype = np.dtype([("scale", "<f4"), ("values", "i1", (32,))])
                for start in range(0, blocks, 65536):
                    count = min(65536, blocks - start)
                    data = np.frombuffer(stream.read(count * 36), dtype=dtype)
                    quants, scales = data["values"], data["scale"]
                    values = (scales[:, None] * quants).reshape(-1)
                    weights[name].view(-1)[start * 32:(start + count) * 32].copy_(torch.from_numpy(values))
                offset += blocks * 36
            if magic == b"QW35TX03":
                # Untie only the reference output projection. The input stays Q8.
                head = model.get_output_embeddings()
                head.weight = torch.nn.Parameter(torch.empty_like(head.weight), requires_grad=False)
                elements = head.weight.numel()
                offset += -offset % 16
                for first in range(0, elements // 64, 32768):
                    count = min(32768, elements // 64 - first)
                    values = read_group64(stream, offset, elements, first, count, 4)
                    head.weight.view(-1)[first * 64:(first + count) * 64].copy_(torch.from_numpy(values))
    with torch.inference_mode():
        return model(torch.tensor([prompt]), use_cache=False).logits[0].numpy()


def run(binary, backend, packed, prompt, dump, chunk, block_gdn, extra_flags=()):
    cmd = [str(binary.resolve()), str(packed), "--backend", backend,
           "--prefill-chunk", str(chunk), "--logits", str(dump), *map(str, prompt)]
    if block_gdn:
        cmd.append("--gdn-block")
    cmd.extend(extra_flags)
    subprocess.run(cmd, check=True)
    return np.fromfile(dump, dtype="<f4").reshape(len(prompt), -1)


def generate(binary, backend, packed, prompt, chunk, block_gdn, extra_flags=(), count=4, decode_batch=1):
    cmd = [str(binary.resolve()), str(packed), "--backend", backend,
           "--prefill-chunk", str(chunk), "--benchmark", "--generate", str(count), *map(str, prompt)]
    if decode_batch > 1:
        cmd += ["--decode-batch", str(decode_batch)]
    if block_gdn:
        cmd.append("--gdn-block")
    cmd.extend(extra_flags)
    output = subprocess.check_output(cmd, text=True)
    tokens = [int(line) for line in output.splitlines()]
    if len(tokens) != count:
        raise ValueError(f"expected {count} generated tokens")
    return tokens


def compare(label, actual, expected, atol, rtol):
    delta = np.abs(actual - expected)
    match = np.count_nonzero(actual.argmax(axis=-1) == expected.argmax(axis=-1))
    print(f"{label}: max_abs={delta.max():.7g} mean_abs={delta.mean():.7g} "
          f"greedy={match}/{len(expected)}", flush=True)
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=False)
    np.testing.assert_array_equal(actual.argmax(axis=-1), expected.argmax(axis=-1))


def perplexity(logits, tokens):
    targets = np.asarray(tokens[1:])
    logits = logits[:-1].astype(np.float64)
    shift = logits.max(axis=1)
    log_partition = shift + np.log(np.exp(logits - shift[:, None]).sum(axis=1))
    observed = logits[np.arange(len(targets)), targets]
    return float(np.exp(np.mean(log_partition - observed)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="omit to build a small BF16 fixture")
    parser.add_argument("--binary", type=Path, default=Path("build/qwen"))
    parser.add_argument("--backend", action="append", default=[])
    parser.add_argument("--prefill-chunk", type=int, choices=range(1, 33), default=1)
    parser.add_argument("--gdn-block", action="store_true")
    parser.add_argument("--gdn-single", action="store_true")
    parser.add_argument("--packed-dir", type=Path, help="retain the validated packed weights")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--q8", action="store_true", help="check Q8 only")
    precision.add_argument("--q8-planar", action="store_true", help="check planar Q8 only")
    precision.add_argument("--q8-planar-joined", action="store_true", help="check joined planar Q8 projections")
    precision.add_argument("--int4", action="store_true", help="check INT4 model weights")
    parser.add_argument("--int4-head", action="store_true", help="check joined Q8 with an independent INT4 output")
    parser.add_argument("--head-bits", type=int, choices=(4, 6, 8), default=4)
    precision.add_argument("--both", action="store_true", help="check BF16 and Q8")
    parser.add_argument("--tokens", nargs="+", type=int, default=[15, 21, 34, 9, 15, 8, 55, 89, 21])
    parser.add_argument("--atol", type=float, default=2e-4)
    parser.add_argument("--rtol", type=float, default=2e-4)
    parser.add_argument("--q8-gemv-packed", action="store_true")
    parser.add_argument("--q8-fused-mlp", action="store_true")
    parser.add_argument("--q8-lm-head-split", action="store_true")
    parser.add_argument("--q8-fast", action="store_true")
    parser.add_argument("--decode-batch", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--gpu-sampling", action="store_true", help="verify GPU greedy and seeded Top-K sampling")
    parser.add_argument("--fuse-decode", action="store_true", help="verify fused planar Q8 kernels")
    parser.add_argument("--flash-decode", action="store_true", help="verify split-KV attention starting at position 256")
    parser.add_argument("--decode-async", action="store_true", help="verify asynchronous GPU greedy decode")
    parser.add_argument("--bf16-gemv", action="store_true")
    args = parser.parse_args()
    if args.int4_head and not args.q8_planar_joined:
        parser.error("--int4-head requires --q8-planar-joined")
    if args.q8_planar_joined:
        args.q8_planar = True
    if not args.int4 and args.head_bits != 4:
        parser.error("--head-bits requires --int4")
    if args.bf16_gemv and (args.q8 or args.q8_planar or args.int4 or args.both):
        parser.error("--bf16-gemv requires BF16")
    q8_options = (
        ("--q8-gemv-packed", args.q8_gemv_packed),
        ("--q8-fused-mlp", args.q8_fused_mlp),
        ("--q8-lm-head-split", args.q8_lm_head_split),
    )
    q8_flags = [flag for flag, enabled in q8_options if enabled]
    extra_flags = q8_flags.copy()
    if args.q8_fast:
        extra_flags.append("--q8-fast")
    if args.fuse_decode:
        if not args.q8_planar:
            parser.error("--fuse-decode requires planar Q8")
        extra_flags.append("--fuse-decode")
    if args.flash_decode:
        if not args.fuse_decode:
            parser.error("--flash-decode requires --fuse-decode")
        extra_flags.append("--flash-decode")
    if args.bf16_gemv:
        extra_flags.append("--bf16-gemv")
    if args.gdn_single:
        extra_flags.append("--gdn-single")
    backends = args.backend or (["metal"] if extra_flags or args.decode_batch > 1 or args.gpu_sampling or args.decode_async else ["cpu"])
    if args.decode_batch > 1 and any(b != "metal" for b in backends):
        parser.error("--decode-batch greater than 1 requires the metal backend")
    if args.gpu_sampling and any(b != "metal" for b in backends):
        parser.error("--gpu-sampling requires the metal backend")
    if args.decode_async and (args.decode_batch != 1 or any(b != "metal" for b in backends)):
        parser.error("--decode-async requires single-token generation with the metal backend")
    if extra_flags and any(b not in ("metal", "metal-step") for b in backends):
        parser.error("Metal kernel options require a Metal backend")
    if q8_flags and not args.q8:
        parser.error("Q8 Metal kernel options require --q8")
    if args.q8_fast and not (args.q8 or args.q8_planar):
        parser.error("--q8-fast requires --q8 or --q8-planar")
    if (args.q8 or args.both) and args.prefill_chunk > 1:
        parser.error("chunked Q8 prefill requires planar Q8 weights")
    if args.gdn_block and args.prefill_chunk == 1:
        parser.error("--gdn-block requires --prefill-chunk greater than 1")
    torch.set_num_threads(2)
    failures = []
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        checkpoint = args.checkpoint or work / "fixture"
        if not args.checkpoint:
            fixture(checkpoint, int4=args.int4)
        packed_dir = args.packed_dir or work
        packed_dir.mkdir(parents=True, exist_ok=True)
        config = text_config(json.loads((checkpoint / "config.json").read_text()))
        prefix = next((p.file_prefix for p in PRESETS.values() if p.hidden_size == config["hidden_size"]), "qwen35")
        original = reference(checkpoint, None, args.tokens, False)
        selected = int4_weight_format(args.head_bits) if args.int4 else 2 if args.q8_planar else int(args.q8)
        for weight_format in ([0, 1] if args.both else [selected]):
            label = f"INT4-head{args.head_bits}" if args.int4 else ("BF16", "Q8", "Q8-planar")[weight_format]
            if args.q8_planar_joined:
                label = "Q8-planar-joined-head4" if args.int4_head else "Q8-planar-joined"
            packed = packed_dir / f"{prefix}-{label.lower()}.bin"
            print(f"Checking {label}", flush=True)
            pack(checkpoint, packed, weight_format, args.q8_planar_joined, args.int4_head)
            expected = reference(checkpoint, packed, args.tokens, weight_format) if weight_format else original
            if weight_format:
                delta = np.abs(expected - original)
                greedy = np.count_nonzero(expected.argmax(axis=-1) == original.argmax(axis=-1))
                print(f"{label} drift: max_abs={delta.max():.7g} mean_abs={delta.mean():.7g} "
                      f"greedy={greedy}/{len(expected)}", flush=True)
            if args.int4 and len(args.tokens) > 1:
                bf16_ppl = perplexity(original, args.tokens)
                int4_ppl = perplexity(expected, args.tokens)
                print(f"Prompt PPL: BF16={bf16_ppl:.6f} INT4={int4_ppl:.6f} delta={int4_ppl-bf16_ppl:+.6f}",
                      flush=True)
            for backend in backends:
                check = f"{label}/{backend}"
                try:
                    dump = work / "logits.bin"
                    actual = run(args.binary, backend, packed, args.tokens, dump, args.prefill_chunk,
                                 args.gdn_block, extra_flags)
                    compare(check, actual, expected, args.atol, args.rtol)
                    if extra_flags:
                        variant = " ".join(extra_flags)
                        baseline = run(args.binary, backend, packed, args.tokens, dump,
                                       args.prefill_chunk, args.gdn_block)
                        compare(f"{check} {variant} vs. original", actual, baseline, args.atol, args.rtol)
                        greedy = generate(args.binary, backend, packed, args.tokens,
                                          args.prefill_chunk, args.gdn_block, extra_flags)
                        expected_ids = generate(args.binary, backend, packed, args.tokens,
                                                args.prefill_chunk, args.gdn_block)
                        np.testing.assert_array_equal(greedy, expected_ids)
                        print(f"{check} {variant} generated tokens: 4/4 match", flush=True)
                    if args.decode_batch > 1:
                        count = args.decode_batch + 3
                        greedy = generate(args.binary, backend, packed, args.tokens, args.prefill_chunk,
                                          args.gdn_block, extra_flags, count=count, decode_batch=args.decode_batch)
                        expected_ids = generate(args.binary, backend, packed, args.tokens, args.prefill_chunk,
                                                args.gdn_block, extra_flags, count=count)
                        np.testing.assert_array_equal(greedy, expected_ids)
                        print(f"{check} batched decode generated tokens: {count}/{count} match", flush=True)
                    if args.gpu_sampling:
                        greedy = generate(args.binary, backend, packed, args.tokens, args.prefill_chunk,
                                          args.gdn_block, [*extra_flags, "--gpu-top-k", "1"],
                                          decode_batch=args.decode_batch)
                        expected_ids = generate(args.binary, backend, packed, args.tokens, args.prefill_chunk,
                                                args.gdn_block, extra_flags, decode_batch=args.decode_batch)
                        np.testing.assert_array_equal(greedy, expected_ids)
                        print(f"{check} GPU greedy: 4/4 match", flush=True)
                        top_k = min(4, actual.shape[-1])
                        top_k_flags = [*extra_flags, "--gpu-top-k", str(top_k), "--seed", "42"]
                        sampled = generate(args.binary, backend, packed, args.tokens, args.prefill_chunk,
                                           args.gdn_block, top_k_flags, decode_batch=args.decode_batch)
                        again = generate(args.binary, backend, packed, args.tokens, args.prefill_chunk,
                                         args.gdn_block, top_k_flags, decode_batch=args.decode_batch)
                        np.testing.assert_array_equal(sampled, again)
                        path_logits = run(args.binary, backend, packed, [*args.tokens, *sampled[:-1]],
                                          dump, args.prefill_chunk, args.gdn_block, extra_flags)
                        for token, scores in zip(sampled, path_logits[-len(sampled):]):
                            order = np.argsort(-scores, kind="stable")[:top_k]
                            if token not in order:
                                raise AssertionError(f"GPU sampled {token}, which is outside Top-{top_k}")
                        print(f"{check} GPU Top-{top_k}: seeded replay and candidate checks passed", flush=True)
                    if args.decode_async:
                        gpu_flags = [*extra_flags, "--gpu-top-k", "1"]
                        expected_ids = generate(args.binary, backend, packed, args.tokens, args.prefill_chunk,
                                                args.gdn_block, gpu_flags)
                        async_ids = generate(args.binary, backend, packed, args.tokens, args.prefill_chunk,
                                             args.gdn_block, [*gpu_flags, "--decode-async"])
                        np.testing.assert_array_equal(async_ids, expected_ids)
                        print(f"{check} async GPU greedy: 4/4 match", flush=True)
                    if args.prefill_chunk > 1:
                        baseline_chunk = args.prefill_chunk if args.gdn_block and not args.q8_planar else 1
                        baseline = run(args.binary, backend, packed, args.tokens, dump,
                                       baseline_chunk, False, extra_flags)
                        name = "GDN block vs. per-token recurrence" if baseline_chunk > 1 else "chunked vs. tokenwise"
                        compare(f"{check} {name}", actual, baseline, args.atol, args.rtol)
                        greedy = generate(args.binary, backend, packed, args.tokens, args.prefill_chunk,
                                          args.gdn_block, extra_flags)
                        expected_ids = generate(args.binary, backend, packed, args.tokens,
                                                baseline_chunk, False, extra_flags)
                        np.testing.assert_array_equal(greedy, expected_ids)
                        print(f"{check} generated tokens: 4/4 match", flush=True)
                except subprocess.CalledProcessError as error:
                    failures.append(check)
                    print(f"{check} failed with exit status {error.returncode}", file=sys.stderr)
                except (AssertionError, OSError, ValueError) as error:
                    failures.append(check)
                    print(f"{check} failed: {error}", file=sys.stderr)
    if failures:
        raise SystemExit("Failed checks: " + ", ".join(failures))


if __name__ == "__main__":
    main()

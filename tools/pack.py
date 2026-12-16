#!/usr/bin/env python3
"""Pack the text weights from a Qwen3.5 checkpoint for the C++ runtime."""
import argparse
import json
import math
import mmap
import os
from pathlib import Path
from itertools import islice
import struct
import tempfile


def text_config(config):
    return config.get("text_config", config)


def tensor_layout(config):
    c = text_config(config)
    prefix = "model.language_model" if "text_config" in config else "model"
    d, f, h, q, kv = (c[key] for key in (
        "hidden_size", "intermediate_size", "head_dim",
        "num_attention_heads", "num_key_value_heads"))
    dk = c["linear_key_head_dim"] * c["linear_num_key_heads"]
    dv = c["linear_value_head_dim"] * c["linear_num_value_heads"]
    vh = c["linear_num_value_heads"]
    yield prefix + ".embed_tokens.weight", (c["vocab_size"], d)
    for i, kind in enumerate(c["layer_types"]):
        layer = f"{prefix}.layers.{i}."
        yield layer + "input_layernorm.weight", (d,)
        if kind == "full_attention":
            for name, shape in (
                ("q_proj", (2 * q * h, d)), ("k_proj", (kv * h, d)),
                ("v_proj", (kv * h, d)), ("q_norm", (h,)), ("k_norm", (h,)),
                ("o_proj", (d, q * h)),
            ):
                yield layer + "self_attn." + name + ".weight", shape
        else:
            for name, shape in (
                ("in_proj_qkv.weight", (2 * dk + dv, d)), ("in_proj_z.weight", (dv, d)),
                ("in_proj_b.weight", (vh, d)), ("in_proj_a.weight", (vh, d)),
                ("conv1d.weight", (2 * dk + dv, 1, c["linear_conv_kernel_dim"])),
                ("dt_bias", (vh,)), ("A_log", (vh,)), ("norm.weight", (c["linear_value_head_dim"],)),
                ("out_proj.weight", (d, dv)),
            ):
                yield layer + "linear_attn." + name, shape
        yield layer + "post_attention_layernorm.weight", (d,)
        yield layer + "mlp.gate_proj.weight", (f, d)
        yield layer + "mlp.up_proj.weight", (f, d)
        yield layer + "mlp.down_proj.weight", (d, f)
    yield prefix + ".norm.weight", (d,)


def packed_layout(config, joined=False):
    tensors = iter(tensor_layout(config))
    for name, shape in tensors:
        followers = 0
        if joined:
            if name.endswith(".self_attn.q_proj.weight"):
                followers = 2
            elif name.endswith(".linear_attn.in_proj_qkv.weight"):
                followers = 3
            elif name.endswith(".mlp.gate_proj.weight"):
                followers = 1
        yield [(name, shape), *islice(tensors, followers)]


def quantize(out, raw, start, length, planar, plane_elements=0, first=0):
    import numpy as np

    # A block stores one little-endian FP32 scale followed by 32 signed bytes.
    dtype = np.dtype([("scale", "<f4"), ("values", "i1", (32,))])
    chunk = 1 << 21
    base = out.tell()
    elements = plane_elements or length // 2
    for offset in range(0, length, chunk):
        size = min(chunk, length - offset)
        bits = np.frombuffer(raw, dtype="<u2", count=size // 2, offset=start + offset)
        values = (bits.astype("<u4") << 16).view("<f4").reshape(-1, 32)
        blocks = np.empty(len(values), dtype=dtype)
        scale = np.max(np.abs(values), axis=1) / np.float32(127)
        blocks["scale"] = scale
        divisor = np.where(scale == 0, np.float32(1), scale)
        blocks["values"] = np.clip(np.rint(values / divisor[:, None]), -127, 127)
        if planar:
            out.seek(base + first + offset // 2)
            out.write(blocks["values"].tobytes())
            out.seek(base + elements + first // 8 + offset // 16)
            out.write(blocks["scale"].tobytes())
        else:
            out.write(blocks.tobytes())


def int4_weight_format(head_bits):
    return {4: 3, 6: 4, 8: 5}[head_bits]


def group64_bits(weight_format, name):
    return 4 + 2 * (weight_format - 3) if name.endswith(".embed_tokens.weight") else 4


def quantize_group64(out, raw, start, length, bits):
    import numpy as np

    base, elements = out.tell(), length // 2
    levels = (1 << (bits - 1)) - 1
    chunk = 1 << 21
    for offset in range(0, length, chunk):
        size = min(chunk, length - offset)
        words = np.frombuffer(raw, dtype="<u2", count=size // 2, offset=start + offset)
        values = (words.astype("<u4") << 16).view("<f4").reshape(-1, 64)
        scale = np.max(np.abs(values), axis=1) / np.float32(levels)
        divisor = np.where(scale == 0, np.float32(1), scale)
        signed = np.clip(np.rint(values / divisor[:, None]), -levels, levels).astype("i1").ravel()
        first = offset // 2
        if bits == 8:
            out.seek(base + first)
            out.write(signed.tobytes())
        else:
            code = (signed.astype("i2") + levels + 1).astype("u1")
            pairs = (code[::2] & 15) | ((code[1::2] & 15) << 4)
            out.seek(base + first // 2)
            out.write(pairs.tobytes())
            if bits == 6:
                high = code >> 4
                packed = high[::4] | (high[1::4] << 2) | (high[2::4] << 4) | (high[3::4] << 6)
                out.seek(base + elements // 2 + first // 4)
                out.write(packed.tobytes())
        out.seek(base + elements // 8 * bits + first // 16)
        out.write(scale.astype("<f4", copy=False).tobytes())


def model_header(config, weight_format, joined=False, int4_head=False):
    if int4_head and not joined:
        raise ValueError("INT4 output head requires joined planar Q8")
    if joined and weight_format != 2:
        raise ValueError("joined weights require planar Q8")
    c = text_config(config)
    rope = c["rope_parameters"]
    layers = c["layer_types"]
    if (c["model_type"] != "qwen3_5_text" or c.get("hidden_act") != "silu"
            or not config.get("tie_word_embeddings", c.get("tie_word_embeddings"))
            or c.get("attention_bias") or not c.get("attn_output_gate", True)
            or rope.get("rope_type", "default") != "default"
            or len(layers) != c["num_hidden_layers"] or len(layers) > 32
            or any(kind not in ("full_attention", "linear_attention") for kind in layers)):
        raise ValueError("expected a Qwen3.5 text configuration with tied weights and output gate")
    dims = [c[key] for key in (
        "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "head_dim", "vocab_size", "max_position_embeddings")]
    rotary = int(c["head_dim"] * rope.get("partial_rotary_factor", 1))
    linear = [c[key] for key in (
        "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
        "linear_value_head_dim", "linear_conv_kernel_dim")]
    full_mask = sum(1 << i for i, kind in enumerate(layers) if kind == "full_attention")
    magic = b"QW35TX03" if int4_head else b"QW35TX02" if joined else b"QW35TX01"
    return struct.pack("<8s16I2f16x", magic, *dims, weight_format, rotary, *linear, full_mask,
                       c["rms_norm_eps"], rope["rope_theta"])


def pack(directory, output, weight_format, joined=False, int4_head=False):
    config = json.loads((directory / "config.json").read_text())
    header = model_header(config, weight_format, joined, int4_head)
    index = directory / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
        shards = {mapping[name] for name, _ in tensor_layout(config)}
        if len(shards) != 1:
            raise ValueError("expected all text tensors in one safetensors shard")
        shard = Path(next(iter(shards)))
        if shard.name != str(shard):
            raise ValueError("expected a checkpoint shard filename")
        source = directory / shard
    else:
        source = directory / "model.safetensors"
    if source.resolve() == output.resolve():
        raise ValueError("output must differ from the source checkpoint")
    with source.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        base = 8 + struct.unpack_from("<Q", raw)[0]
        if base > len(raw):
            raise ValueError("truncated safetensors metadata")
        metadata = json.loads(raw[8:base])
        # The published checkpoint can store both names for the tied matrix.
        if "lm_head.weight" in metadata:
            embedding = metadata[next(iter(tensor_layout(config)))[0]]
            head = metadata["lm_head.weight"]
            if head["dtype"] != embedding["dtype"] or head["shape"] != embedding["shape"]:
                raise ValueError("LM head and embedding metadata differ")
            embed_start, embed_end = embedding["data_offsets"]
            head_start, head_end = head["data_offsets"]
            length = embed_end - embed_start
            if (min(embed_start, head_start) < 0 or length <= 0
                    or head_end - head_start != length or base + max(embed_end, head_end) > len(raw)):
                raise ValueError("invalid tied tensor offsets")
            if embed_start != head_start:
                chunk = 1 << 20
                for offset in range(0, length, chunk):
                    size = min(chunk, length - offset)
                    x, y = base + embed_start + offset, base + head_start + offset
                    if raw[x:x + size] != raw[y:y + size]:
                        raise ValueError("LM head and embedding weights differ")
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as out:
                temporary = Path(out.name)
                out.write(header)
                def span(name, shape):
                    entry = metadata[name]
                    start, end = entry["data_offsets"]
                    elements = math.prod(shape)
                    dtype = entry["dtype"]
                    fp32 = len(shape) != 2
                    element_size = 4 if dtype == "F32" else 2
                    if (dtype not in (("BF16", "F32") if fp32 else ("BF16",))
                            or tuple(entry["shape"]) != shape or end - start != element_size * elements
                            or start < 0 or base + end > len(raw)):
                        raise ValueError(f"invalid tensor {name}")
                    return start, end, elements, dtype

                for group in packed_layout(config, joined):
                    out.write(bytes(-out.tell() % 16))
                    if len(group) > 1:
                        plane = sum(math.prod(shape) for _, shape in group)
                        origin, first = out.tell(), 0
                        for name, shape in group:
                            start, end, elements, _ = span(name, shape)
                            if shape[1] % 32:
                                raise ValueError("Q8 requires columns divisible by 32")
                            out.seek(origin)
                            quantize(out, raw, base + start, end - start, True, plane, first)
                            first += elements
                        continue
                    name, shape = group[0]
                    start, end, elements, dtype = span(name, shape)
                    fp32 = len(shape) != 2
                    if fp32 and dtype == "BF16":
                        for i in range(0, elements, 65536):
                            count = min(65536, elements - i)
                            bits = struct.unpack_from(f"<{count}H", raw, base + start + 2 * i)
                            out.write(struct.pack(f"<{count}I", *(b << 16 for b in bits)))
                    elif weight_format >= 3 and len(shape) == 2:
                        if shape[1] % 64:
                            raise ValueError("INT4 models require columns divisible by 64")
                        quantize_group64(out, raw, base + start, end - start, group64_bits(weight_format, name))
                    elif weight_format and len(shape) == 2:
                        if shape[1] % 32:
                            raise ValueError("Q8 requires columns divisible by 32")
                        quantize(out, raw, base + start, end - start, weight_format == 2)
                    else:
                        with memoryview(raw)[base + start:base + end] as view:
                            out.write(view)
                if int4_head:
                    # Keep the Q8 input embedding. Quantize the output directly from BF16.
                    name, shape = next(iter(tensor_layout(config)))
                    if shape[1] % 64:
                        raise ValueError("INT4 head requires columns divisible by 64")
                    start, end, _, _ = span(name, shape)
                    out.write(bytes(-out.tell() % 16))
                    quantize_group64(out, raw, base + start, end - start, 4)
            os.replace(temporary, output)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--q8", action="store_true")
    precision.add_argument("--q8-planar", action="store_true")
    precision.add_argument("--q8-planar-joined", action="store_true")
    precision.add_argument("--int4", action="store_true")
    parser.add_argument("--head-bits", type=int, choices=(4, 6, 8), default=4)
    parser.add_argument("--int4-head", action="store_true", help="append an independent Group64 INT4 output to joined Q8")
    args = parser.parse_args()
    if args.int4_head and not args.q8_planar_joined:
        parser.error("--int4-head requires --q8-planar-joined")
    if not args.int4 and args.head_bits != 4:
        parser.error("--head-bits requires --int4")
    weight_format = int4_weight_format(args.head_bits) if args.int4 else 2 if args.q8_planar or args.q8_planar_joined else int(args.q8)
    pack(args.checkpoint, args.output, weight_format, args.q8_planar_joined, args.int4_head)

"""Local text-model presets. One service process loads one packed checkpoint."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import struct

if __package__:
    from .pack import model_header, pack, text_config
else:
    from pack import model_header, pack, text_config


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "qwen3.5-0.8b"


@dataclass(frozen=True)
class Preset:
    checkpoint: Path
    file_prefix: str
    hidden_size: int

    @property
    def weights(self):
        return ROOT / "weights" / f"{self.file_prefix}-q8-planar-joined-head4.bin"


PRESETS = {
    DEFAULT_MODEL: Preset(ROOT / "weights/hf35", "qwen35", 1024),
    "qwen3.5-2b": Preset(ROOT / "weights/hf35-2b", "qwen35-2b", 2048),
}


def check_preset(name, config):
    c = text_config(config)
    if c.get("model_type") != "qwen3_5_text":
        raise ValueError("Expected a Qwen3.5 text checkpoint")
    if name in PRESETS and c["hidden_size"] != PRESETS[name].hidden_size:
        raise ValueError(f"Checkpoint size does not match {name}")


def resolve_model(args):
    """Resolve the public name separately from the on-disk files and check their layout."""
    selected = args.model or (args.model_id if args.model_id in PRESETS else DEFAULT_MODEL)
    preset = PRESETS[selected]
    args.weights = args.weights or preset.weights
    args.checkpoint = args.checkpoint or preset.checkpoint
    if args.model_id is None:
        args.model_id = selected
    if not args.weights.is_file():
        raise ValueError(f"Missing {args.weights}. Pack {args.checkpoint} with tools/pack.py "
                         "--q8-planar-joined --int4-head or select --weights.")
    config = json.loads((args.checkpoint / "config.json").read_text())
    check_preset(args.model, config)
    check_preset(args.model_id, config)
    with args.weights.open("rb") as stream:
        header = stream.read(96)
    if len(header) != 96:
        raise ValueError("Truncated packed model header")
    magic = header[:8]
    weight_format = struct.unpack_from("<I", header, 40)[0]
    expected = model_header(config, weight_format, magic in (b"QW35TX02", b"QW35TX03"), magic == b"QW35TX03")
    if header != expected:
        raise ValueError("Packed weights and checkpoint config do not match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pack an installed checkpoint for the local Metal service")
    parser.add_argument("--model", choices=PRESETS, default=DEFAULT_MODEL)
    name = parser.parse_args().model
    preset = PRESETS[name]
    try:
        check_preset(name, json.loads((preset.checkpoint / "config.json").read_text()))
        pack(preset.checkpoint, preset.weights, weight_format=2, joined=True, int4_head=True)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(preset.weights)

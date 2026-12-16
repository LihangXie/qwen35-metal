"""Model selection tests use real QW35 header layouts without downloading weights."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import models
from tools.pack import model_header


def config(dim):
    return {"text_config": {
        "model_type": "qwen3_5_text", "hidden_size": dim, "hidden_act": "silu",
        "intermediate_size": 6144 if dim == 2048 else 3584, "tie_word_embeddings": True,
        "num_hidden_layers": 24, "num_attention_heads": 8, "num_key_value_heads": 2,
        "head_dim": 256, "vocab_size": 248320, "max_position_embeddings": 262144,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 6,
        "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000},
        "linear_num_key_heads": 16, "linear_num_value_heads": 16, "linear_key_head_dim": 128,
        "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "rms_norm_eps": 1e-6,
    }}


class PresetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        presets = {}
        for name, spec in models.PRESETS.items():
            checkpoint = root / "weights" / spec.checkpoint.name
            checkpoint.mkdir(parents=True)
            cfg = config(spec.hidden_size)
            (checkpoint / "config.json").write_text(json.dumps(cfg))
            presets[name] = models.Preset(checkpoint, spec.file_prefix, spec.hidden_size)
            (root / "weights" / spec.weights.name).write_bytes(model_header(cfg, 2, True, True))
        self.enterContext(patch.multiple(models, ROOT=root, PRESETS=presets))

    def resolve(self, model=None, model_id=None, checkpoint=None, weights=None):
        args = SimpleNamespace(model=model, model_id=model_id, checkpoint=checkpoint, weights=weights)
        models.resolve_model(args)
        return args

    def test_default_and_2b_are_distinct(self):
        small = self.resolve()
        large = self.resolve("qwen3.5-2b")
        self.assertEqual(small.model_id, "qwen3.5-0.8b")
        self.assertEqual(small.weights.name, "qwen35-q8-planar-joined-head4.bin")
        self.assertEqual(large.checkpoint.name, "hf35-2b")
        self.assertNotEqual(large.weights, small.weights)
        self.assertEqual(self.resolve(model_id="qwen3.5-2b").weights, large.weights)
        self.assertEqual(self.resolve("qwen3.5-2b", "custom").model_id, "custom")

    def test_reject_mixed_models(self):
        small = self.resolve()
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.resolve("qwen3.5-2b", weights=small.weights)
        with self.assertRaisesRegex(ValueError, "size"):
            self.resolve("qwen3.5-2b", checkpoint=small.checkpoint)
        with self.assertRaisesRegex(ValueError, "size"):
            self.resolve("qwen3.5-2b", model_id="qwen3.5-0.8b")

    def test_legacy_layouts_and_truncated_file(self):
        path = self.resolve().weights
        for fmt, joined in [(0, False), (1, False), (2, True), (3, False)]:
            path.write_bytes(model_header(config(1024), fmt, joined))
            self.assertEqual(self.resolve(weights=path).weights, path)
        path.write_bytes(b"QW35TX03")
        with self.assertRaisesRegex(ValueError, "Truncated"):
            self.resolve()

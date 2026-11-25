# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Tests of the Qwen2 forward and of block encoding on a tiny random Qwen2 model (CPU, no download; transformers is
the reference).

  python -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airattn.aggregation import Agg  # noqa: E402
from airattn.engine import Engine  # noqa: E402
from airattn.model import Qwen2  # noqa: E402

try:
    from transformers import Qwen2Config, Qwen2ForCausalLM
except ImportError:  # pragma: no cover
    Qwen2ForCausalLM = None


@unittest.skipIf(Qwen2ForCausalLM is None, "transformers is not installed")
class TinyQwen2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512, rope_theta=10000.0,
                          rms_norm_eps=1e-6, tie_word_embeddings=False)
        cls.hf = Qwen2ForCausalLM(cfg).eval()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.hf.save_pretrained(cls.tmp.name, safe_serialization=True)
        cls.m = Qwen2(cls.tmp.name, device="cpu", dtype=torch.float32)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def ids(self, n, seed):
        return torch.randint(0, 150000, (n,), generator=torch.Generator().manual_seed(seed)).tolist()

    def test_forward_matches_transformers(self):
        ids = self.ids(17, 1)
        t = torch.tensor([ids])
        ours, _ = self.m.forward(t, torch.arange(len(ids))[None], torch.ones((1, len(ids)), dtype=torch.bool), None)
        with torch.no_grad():
            ref = self.hf(t).logits[0, -1].float()
        self.assertLess(float((ours[0] - ref).abs().max()), 1e-4)

    def test_block_encoding_one_device_is_full_attention(self):
        """With one device and T = S = 1, block encoding and decoding with exact sums (eq. (4)) give the logits of one
        forward over prefix, context and suffix."""
        pre, blk, suf = self.ids(6, 2), self.ids(9, 3), self.ids(5, 4)
        E = Engine.__new__(Engine)
        E.m, E.dev = self.m, self.m.dev
        pc, rem, start = E.encode_devices(pre, [blk], 1.0, 1.0)
        P, C = len(pre), 1
        cache = [(K.expand(C, -1, -1, -1), V.expand(C, -1, -1, -1)) for K, V in pc]
        pos = (start + torch.arange(len(suf)))[None]
        agg = Agg([{"mode": "exact"}], self.m.L, torch.Generator().manual_seed(0))
        ours, _ = self.m.forward(torch.tensor([suf]), pos, torch.ones((1, P + len(suf)), dtype=torch.bool), cache,
                                 rem, agg)
        full = pre + blk + suf
        ref, _ = self.m.forward(torch.tensor([full]), torch.arange(len(full))[None],
                                torch.ones((1, len(full)), dtype=torch.bool), None)
        self.assertEqual(start, len(pre) + len(blk))
        self.assertLess(float((ours - ref).abs().max()), 1e-4)


if __name__ == "__main__":
    unittest.main()

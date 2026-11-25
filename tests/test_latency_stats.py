# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Tests of the latency model (eq. (26) and eq. (27)), the answer F1, the bootstrap, the record files and the head
selection of Table I (CPU).

  python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airattn import latency as LAT  # noqa: E402
from airattn.calibration import best_heads  # noqa: E402
from airattn.metrics import score  # noqa: E402
from airattn.records import load_records, load_shards, write_records  # noqa: E402
from airattn.stats import boot2, boot_diff, by_ds, macro, select_temperature  # noqa: E402

PR = ROOT / "paper_results"


def p_o(folder, key):
    recs = load_records(PR / folder)
    v = [r["air_diag"]["lev1"][key] for r in recs]
    return sum(v) / len(v)


class Latency(unittest.TestCase):
    def test_airattn_per_token_latency(self):
        """eq. (26) at N = 50 with the measured p_o (mean of the three channel draws) gives 9.13 ms at 100 MHz and
        24.23 ms at 20 MHz, and the latency does not depend on N."""
        po = sum(p_o(f"airattn_n50_draw{i}", "3a_md2") for i in (1, 2, 3)) / 3
        self.assertEqual(f"{1e3 * LAT.airattn_token(100, po):.2f}", "9.13")
        self.assertEqual(f"{1e3 * LAT.airattn_token(20, po):.2f}", "24.23")
        r = LAT.re_rate(100)
        t_q = (LAT.H * (8 * LAT.DH + 32) / LAT.DL_SE + LAT.LP) / r
        t_s, t_c, t_u = (65 * LAT.H + 160) / r, (16 * LAT.H + 32) / (LAT.DL_SE * r), LAT.H * (LAT.DH / 2 + 1) / r
        closed = LAT.L * (t_q + t_s + LAT.TAU0 + t_c + t_u + LAT.TAU0 + po * (LAT.TAU0 + t_s))
        self.assertAlmostEqual(closed, LAT.airattn_token(100, po), places=12)

    def test_secure_aggregation_latency(self):
        """eq. (27) at N = 50 with b* = 3 and the p_o of its run: 32.79 ms at 100 MHz and 150.80 ms at 20 MHz, by
        zero-forcing groups of three devices with one stream each; at N = 2 with b* = 4: 9.33 ms."""
        po = p_o("secure_aggregation_n50_low_bits", "3s3_md2")
        t, choice = LAT.sa_token(50, 100, 3, po)
        self.assertEqual((f"{1e3 * t:.2f}", choice), ("32.79", "zf_s1_K3"))
        self.assertEqual(f"{1e3 * LAT.sa_token(50, 20, 3, po)[0]:.2f}", "150.80")
        po2 = p_o("secure_aggregation_n2", "3s4_md2")
        self.assertEqual(f"{1e3 * LAT.sa_token(2, 100, 4, po2)[0]:.2f}", "9.33")
        self.assertGreater(LAT.sa_token(20, 100, 4, po)[0], LAT.sa_token(10, 100, 4, po)[0])


class AnswerF1(unittest.TestCase):
    def test_token_f1(self):
        self.assertEqual(score("The Eiffel Tower", ["Eiffel Tower"]), (1.0, 1.0))
        self.assertEqual(score("yes", ["no"]), (0.0, 0.0))
        self.assertEqual(score("no", ["no"]), (1.0, 1.0))
        f, em = score("Answer: Paris, France", ["Paris"])
        self.assertAlmostEqual(f, 2 / 3)
        self.assertEqual(em, 0.0)
        self.assertEqual(score("Paris\nbecause it is the capital", ["paris"]), (1.0, 1.0))
        self.assertEqual(score("London", ["Paris", "London"]), (1.0, 1.0))
        self.assertEqual(score("", ["Paris"]), (0.0, 0.0))

    def test_stored_f1_recomputes(self):
        """The F1 stored in a record equals the F1 recomputed from its predicted and gold answers."""
        for folder in ("airattn_n5_draw1", "answer_fusion_n5"):
            for r in load_records(PR / folder)[:300]:
                for k, p in r["pred"].items():
                    self.assertEqual(score(p, r["answers"])[0], r["f1"][k], (folder, r["id"], k))


class Bootstrap(unittest.TestCase):
    def recs(self):
        import random
        rng = random.Random(0)
        return [{"id": f"q{i}", "dataset": ("hotpotqa", "2wiki", "musique")[i % 3],
                 "f1": {"a": rng.random(), "b": rng.random()}} for i in range(90)]

    def test_deterministic(self):
        g = by_ds(self.recs())
        self.assertEqual(boot_diff(g, "a", "b"), boot_diff(g, "a", "b"))
        self.assertEqual(boot_diff(g, "a", "a"), (0.0, 0.0, 0.0))
        p, lo, hi = boot_diff(g, "a", "b")
        self.assertAlmostEqual(p, macro(g, "a") - macro(g, "b"), places=9)
        self.assertLessEqual(lo, p)
        self.assertLessEqual(p, hi)
        rr = [self.recs()]
        self.assertEqual(boot2(rr, "a", "b"), boot_diff(g, "a", "b"))
        three = boot2(rr * 3, "a", "b")
        self.assertEqual(three, boot2(rr * 3, "a", "b"))
        self.assertAlmostEqual(three[0], p, places=9)

    def test_temperature_selection(self):
        recs = [{"id": "x", "dataset": d, "f1": {f"g_par_1_{t}_{s}": (1.0 if (t, s) in ((0.8, 0.8), (0.6, 0.6)) else 0.0)
                                                for t in (1.0, 0.8, 0.6, 0.4) for s in (1.0, 0.8, 0.6, 0.4)}}
                for d in ("hotpotqa", "2wiki", "musique")]
        sel = select_temperature(recs)
        self.assertEqual((sel["temp"], sel["scale"]), (0.8, 0.8))          # ties go to the earlier pair


class Records(unittest.TestCase):
    def test_shards_and_gzip(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rows = [{"id": "a", "v": 1}, {"id": "b", "v": 2}, {"id": "a", "v": 3}]
            (d / "shard0.jsonl").write_text("\n".join(json.dumps(r) for r in rows[:2]) + "\n")
            (d / "shard1.jsonl").write_text(json.dumps(rows[2]) + "\n")
            recs = load_shards(d)
            self.assertEqual([(r["id"], r["v"]) for r in recs], [("a", 3), ("b", 2)])   # first position, last value
            write_records(d / "out" / "records.jsonl.gz", recs)
            self.assertEqual(load_records(d / "out"), recs)

    def test_paper_results(self):
        n = {"denominator_gain": 300, "denominator_gain_base": 300, "qwen3b_calibration": 300}
        folders = [p for p in PR.iterdir() if (p / "records.jsonl.gz").exists()]
        self.assertEqual(len(folders), 48)
        for p in folders:
            recs = load_records(p)
            self.assertEqual(len(recs), n.get(p.name, 900), p.name)
            self.assertEqual(len({r["id"] for r in recs}), len(recs), p.name)
            for r in recs:
                self.assertTrue({"id", "dataset", "answers", "pred", "f1"} <= set(r), p.name)


class HeadSelection(unittest.TestCase):
    def test_ties_at_the_16th_place(self):
        hits = torch.zeros(28 * 28)                                         # counts of the (layer, head) pairs
        above = [783, 2, 601, 5, 419, 111, 0, 230, 140, 88, 529, 66, 720, 1]
        hits[above] = torch.arange(30.0, 16.0, -1.0)                        # 14 pairs above the 16th place
        hits[[626, 312, 40, 521, 16]] = 10.0                                # five pairs tie for the last two places
        self.assertEqual(best_heads(hits.view(28, 28)).tolist(), above + [16, 40])


if __name__ == "__main__":
    unittest.main()

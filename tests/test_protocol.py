# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Tests of the anonymous scale exchange, the over-the-air sum and the analysis of Sections II to IV (CPU, no
weights).

  python -m unittest discover -s tests -v
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import airattn.over_the_air as ota  # noqa: E402
from airattn import analysis as A  # noqa: E402
from airattn.aggregation import Agg  # noqa: E402
from airattn.model import Qwen2, Remote  # noqa: E402

AIRATTN = {"mode": "aa", "scheme": "3a", "snr_db": 20, "M": 1, "Lp": 4, "theta": 0.1, "fade": "static", "iq": True,
           "q8": True, "Md": 2, "gth": 0.0, "cons": True, "paired": True}


def occ(bits):
    return torch.tensor([[c == "1" for c in bits]])


def device_cache(N=5, Hkv=2, R=40, dh=16, temp=0.6, seed=0):
    """Random device caches of one layer, R tokens split into N contiguous contexts."""
    g = torch.Generator().manual_seed(seed)
    K = [torch.randn((Hkv, R, dh), generator=g) * 3.0]
    V = [torch.randn((Hkv, R, dh), generator=g)]
    cuts = [0] + sorted(torch.randperm(R - 1, generator=g)[:N - 1].add(1).tolist()) + [R]
    return Remote(K, V, [(cuts[i], cuts[i + 1]) for i in range(N)], temp, temp)


def device_stats(rem, G=2, T=3, seed=1):
    """Attention statistics of eq. (2) for random queries, computed as model.Qwen2.attend does:
    (Adev [1, Hkv, G, T, N, dh], Bdev [1, Hkv, G, T, N], mr, l0, qn [1, Hkv, G, T]); the server LSE l0 puts the
    relevance level l0 / S near the total device LSE."""
    g = torch.Generator().manual_seed(seed)
    K, V = rem.K[0], rem.V[0]
    Hkv, R, dh = K.shape
    q = torch.randn((1, Hkv, G, T, dh), generator=g) * 3.0
    zr = torch.einsum("bkgtd,krd->bkgtr", q, K) / math.sqrt(dh) / rem.temp
    mr = zr.amax(-1)
    er = torch.exp(zr - mr[..., None])
    Adev = torch.stack([torch.einsum("bkgtr,krd->bkgtd", er[..., s:e], V[:, s:e]) for s, e in rem.segs], -2)
    Bdev = torch.stack([er[..., s:e].sum(-1) for s, e in rem.segs], -1)
    l0 = rem.s * (torch.logsumexp(zr, -1) + 0.5 * torch.randn(mr.shape, generator=g))
    return Adev, Bdev, mr, l0, q.norm(dim=-1)


def one_round(sim, rem, Adev, Bdev, mr, l0, qn):
    C = len(sim.cfgs)
    rep = lambda x: x.expand(C, *x.shape[1:])
    temp = torch.full((C,), rem.temp)
    return sim.round(0, rep(Adev), rep(Bdev), rep(mr), rep(l0), rep(qn), rem, temp, temp)


class RunReading(unittest.TestCase):
    """eq. (13): the run is read from bin 0 upward, bridges a single empty bin, and ends at two empty bins."""

    def test_patterns(self):
        cases = {"1110000": 2, "1101100": 4, "1100110": 1, "0110000": 2, "0011000": -1, "1111111": 6, "1111110": 5,
                 "1010101": 6, "0000000": -1}
        for bits, top in cases.items():
            self.assertEqual(int(ota.run_top(occ(bits))[0]), top, bits)

    def test_thermometer_code_with_noise_patched(self):
        """Three devices with tops 3, 5, 6; the last one arrives below the threshold, so the run ends at bin 5. A
        noise sample that cancels one bin is bridged; two cancelled bins in a row end the run."""
        sim = ota.AirSim([dict(AIRATTN, nd=True)], torch.Generator().manual_seed(0), 1)
        amp = torch.tensor([[[2.0, 2.0, 0.5]]], dtype=torch.complex64)
        top = torch.tensor([[[3, 5, 6]]])
        orig = ota.cn
        try:
            for cancel, want in (((), 5), ((2,), 5), ((2, 3), 1)):
                w = torch.zeros((1, 1, 10), dtype=torch.complex64)
                for j in cancel:
                    w[0, 0, j] = -4.5 if j <= 3 else -2.5
                ota.cn = lambda gen, shape, dev, w=w: w
                self.assertEqual(int(sim._run_read(amp, top, 10)[0, 0]), want, cancel)
        finally:
            ota.cn = orig


class OffsetAndScaling(unittest.TestCase):
    def test_levels(self):
        d = torch.tensor([-12.5, -12.0, -0.25, 11.99, 12.0, 27.5, 28.0, 100.0])
        self.assertEqual(ota.level_bins(d).tolist(), [-1, 0, 23, 47, 48, 63, 64, 64])

    def test_offset_range(self):
        """eq. (14) and eq. (15): with the offset at the upper edge of the highest occupied bin, the largest scaled
        denominator lies in [e^-omega, 1]."""
        g = torch.Generator().manual_seed(1)
        edges = ota.LEVEL_EDGES
        upper = torch.cat([edges[1:], torch.tensor([ota.LEVEL_TOP])])
        checked = 0
        for _ in range(2000):
            r = float(torch.randn((), generator=g)) * 50
            ln = r + torch.randn(5, generator=g) * 10 + 5
            k = ota.level_bins(ln - r)
            top = int(k.max())
            if not 0 <= top <= 63:
                continue
            c = r + float(upper[top])
            omega = float(upper[top] - edges[top])
            bmax = float(torch.exp(ln - c).max())
            self.assertGreaterEqual(bmax, math.exp(-omega) * (1 - 1e-5))
            self.assertLessEqual(bmax, 1.0 + 1e-5)
            checked += 1
        self.assertGreater(checked, 1000)

    def test_scaling_grid_and_backoff(self):
        """eq. (16): the common scaling is the smallest supportable scaling rounded down to the 0.5 dB grid, so every
        device that took part keeps alpha_n = 1 (eq. (17)); a device whose scaling lies below it backs off."""
        g = torch.Generator().manual_seed(2)
        for _ in range(200):
            D = 65.0 * 28
            e2 = torch.rand(6, generator=g, dtype=torch.float64) * 2 + 0.05     # |e^_n|^2
            E = torch.rand(6, generator=g, dtype=torch.float64) * 5 + 0.1       # block energies E_n
            Ebar = E * (1 + torch.rand(6, generator=g, dtype=torch.float64))    # conservative estimates
            eta_bar = D * e2 / Ebar
            took = torch.tensor([True] * 5 + [False])
            eta = ota.scaling_grid(eta_bar[took].min())
            self.assertLessEqual(float(eta), float(eta_bar[took].min()) * (1 + 1e-12))
            self.assertGreater(float(eta) * 10 ** 0.05, float(eta_bar[took].min()))
            q = math.log10(float(eta)) / ota.TB_ETA
            self.assertAlmostEqual(q, round(q), places=6)
            slack = (D * e2 / (eta * E))[None]
            alpha = ota.backoff(slack, torch.ones((1, 1, 6), dtype=torch.float64))[0, 0]
            self.assertTrue(bool((alpha[took] == 1).all()))
            if float(eta_bar[5]) < float(eta) and float(D * e2[5] / E[5]) < float(eta):
                self.assertLess(float(alpha[5]), 1.0)


class OverTheAirSum(unittest.TestCase):
    def test_server_estimates_at_high_snr(self):
        """eqs. (19) to (21): at 200 dB with perfect estimates and no residual phase, the estimates of the two sums
        equal the exact sums, in the first round and in a decoding round (reference of eq. (10))."""
        cfg = dict(AIRATTN, snr_db=200, Lp=None, theta=0.0)
        sim = ota.AirSim([cfg, dict(cfg, Md=4), dict(cfg, scheme="3s", bits=12)], torch.Generator().manual_seed(3), 1)
        rem = device_cache(seed=4)
        for T, seed in ((3, 5), (1, 6)):
            Adev, Bdev, mr, l0, qn = device_stats(rem, T=T, seed=seed)
            A_, B_ = one_round(sim, rem, Adev, Bdev, mr, l0, qn)
            Ae, Be = Adev.sum(-2), Bdev.sum(-1)
            for i in range(2):
                self.assertLess(float(((A_[i] - Ae[0]).norm() / Ae[0].norm())), 1e-5)
                self.assertLess(float(((B_[i] - Be[0]).abs() / Be[0]).max()), 1e-5)
            self.assertLess(float(((B_[2] - Be[0]).abs() / Be[0]).max()), 1e-2)    # 12-bit secure aggregation
        self.assertIsNotNone(sim.state[0])

    def test_undetected_device_backs_off(self):
        """eq. (12) and Proposition 1(a): a device in a deep fade is undetected, backs off, and leaves the sums."""
        cfg = dict(AIRATTN, snr_db=80, Lp=None, theta=0.0, Md=1)
        sim = ota.AirSim([cfg], torch.Generator().manual_seed(5), 1)
        h = torch.ones((1, 1, 5), dtype=torch.complex64)
        h[0, 0, 3] = 1e-5                                   # rho |e_3|^2 = 1e8 * 1e-10 < vartheta
        sim.H, sim.Hs = h.clone(), h.clone()
        rem = device_cache(seed=7)
        Adev, Bdev, mr, l0, qn = device_stats(rem, seed=8)
        A_, B_ = one_round(sim, rem, Adev, Bdev, mr, l0, qn)
        Bk = Bdev[..., [0, 1, 2, 4]].sum(-1)
        self.assertLess(float(((B_[0] - Bk[0]).abs() / Bdev.sum(-1)[0]).max()), 2e-3)
        self.assertGreater(sim.report()["unseen"][0], 0.0)

    def test_agg_exact_layers(self):
        """aggregation.Agg: exact sums, and no device part in the layers without remote access."""
        Adev, Bdev, mr, l0, qn = device_stats(device_cache())
        agg = Agg([{"mode": "exact"}, {"mode": "exact", "layers": []}], 2, torch.Generator().manual_seed(0))
        A_, B_ = agg.combine(0, Adev.expand(2, *Adev.shape[1:]), Bdev.expand(2, *Bdev.shape[1:]))
        self.assertTrue(torch.allclose(A_[0], Adev.sum(-2)[0]) and torch.allclose(B_[0], Bdev.sum(-1)[0]))
        self.assertEqual(float(A_[1].abs().max()), 0.0)


class Merge(unittest.TestCase):
    def test_merge_equals_softmax(self):
        """eq. (4) with T = S = 1 and exact sums is one softmax attention over the server and device tokens; the
        common offset c does not change it."""
        g = torch.Generator().manual_seed(7)
        m = Qwen2.__new__(Qwen2)
        m.Hkv, m.G, m.scale = 2, 2, 1 / math.sqrt(16)
        B, H, T, dh, S0, R = 1, 4, 3, 16, 10, 25
        q = torch.randn((B, H, T, dh), generator=g)
        K, V = torch.randn((B, 2, S0, dh), generator=g), torch.randn((B, 2, S0, dh), generator=g)
        Kr, Vr = torch.randn((2, R, dh), generator=g), torch.randn((2, R, dh), generator=g)
        rem = Remote([Kr], [Vr], [(0, 7), (7, 19), (19, 25)], 1.0, 1.0)
        mask = torch.ones((B, T, S0), dtype=torch.bool)
        agg = Agg([{"mode": "exact"}], 1, torch.Generator().manual_seed(0))
        out = m.attend(0, q, K, V, mask, rem, agg, None)
        Ka = torch.cat([K, Kr[None]], 2).repeat_interleave(2, 1)
        Va = torch.cat([V, Vr[None]], 2).repeat_interleave(2, 1)
        ref = torch.softmax(q @ Ka.transpose(-1, -2) * m.scale, -1) @ Va
        self.assertLess(float((out - ref).abs().max()), 1e-5)
        z = torch.randn((B, 2, 2, T, S0), generator=g)
        ml = z.amax(-1)
        Al, Bl = torch.exp(z - ml[..., None]) @ torch.randn((S0, dh), generator=g), torch.exp(z - ml[..., None]).sum(-1)
        Ar, Br, mr = torch.randn((B, 2, 2, T, dh), generator=g), torch.rand((B, 2, 2, T), generator=g) + 0.1, ml + 1
        o1 = Qwen2.mix(Al, Bl, ml, Ar, Br, mr, 0.6)
        o2 = Qwen2.mix(Al, Bl, ml, Ar * math.e ** -2, Br * math.e ** -2, mr + 2, 0.6)
        self.assertLess(float((o1 - o2).abs().max()), 1e-5)


class Proposition1(unittest.TestCase):
    def test_parts_a_b_c(self):
        rng = np.random.default_rng(8)
        for _ in range(3000):
            N, S = rng.integers(2, 8), 0.6
            b = rng.exponential(size=N) * np.exp(rng.normal(size=N))
            o = rng.normal(size=(N, 4)) * rng.exponential()
            gmin = rng.uniform(0.2, 1.0)
            gn = rng.uniform(gmin, gmin * rng.uniform(1.0, 4.0), size=N)
            kappa = gn.max() / gn.min()
            at, bt = (gn * b) @ o, (gn * b).sum()
            theta = gn * b / bt
            self.assertTrue(np.allclose(at / bt, theta @ o))                                    # (a)
            spread = max(np.linalg.norm(o[i] - o[j]) for i in range(N) for j in range(N))
            err = np.linalg.norm(at / bt - (b @ o) / b.sum())
            self.assertLessEqual(err, A.prop1_ratio_bound(kappa) * spread + 1e-9)               # (b)
            c, l0 = rng.normal() * 5, rng.normal() * 5
            sig = lambda x: 1 / (1 + math.exp(-x))
            dl = abs(sig(S * (c + math.log(bt)) - l0) - sig(S * (c + math.log(b.sum())) - l0))
            self.assertLessEqual(dl, A.prop1_weight_bound(S, np.abs(np.log(gn)).max()) + 1e-12)  # (c)

    def test_part_b_is_tight(self):
        kappa = 2.5
        p = 1 / (1 + math.sqrt(kappa))
        b = np.array([p, 1 - p])
        gn = np.array([kappa, 1.0])
        o = np.array([[1.0], [0.0]])
        err = abs((gn * b) @ o / (gn * b).sum() - b @ o / b.sum())[0]
        self.assertAlmostEqual(err, A.prop1_ratio_bound(kappa), places=12)


class Detection(unittest.TestCase):
    def test_undetected_probability_vs_monte_carlo(self):
        """eq. (25) against draws of |e_n|^2 = ||h_n||^2 with h_n ~ CN(0, I_Md)."""
        rng = np.random.default_rng(9)
        n = 2_000_000
        for md, rho in ((1, 100.0), (2, 100.0), (2, 10.0), (4, 10.0)):
            h2 = (rng.standard_normal((n, md)) ** 2 + rng.standard_normal((n, md)) ** 2).sum(1) / 2
            mc, p = float((rho * h2 < A.DET).mean()), A.p_undetected(md, rho)
            self.assertLess(abs(mc - p), 5 * math.sqrt(p * (1 - p) / n) + 1e-6, (md, rho))
        self.assertEqual(f"{100 * A.p_undetected(1):.2f}", "2.96")
        self.assertEqual(f"{100 * A.p_undetected(2):.3f}", "0.044")
        self.assertEqual(f"{100 * A.p_any_undetected(1, 5):.1f}", "13.9")
        self.assertEqual(f"{100 * A.p_any_undetected(2, 5):.2f}", "0.22")
        self.assertEqual(f"{100 * A.p_undetected(2, 10.0):.2f}", "3.69")

    def test_bin_error_probabilities(self):
        """eq. (18): false alarm on an empty bin and miss of a bin held alone at Gamma, against draws."""
        rng = np.random.default_rng(10)
        n = 2_000_000
        w = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)
        pf, pm = A.p_false_alarm(), A.p_miss()
        mf = float((np.abs(w) ** 2 >= A.DET).mean())
        mm = float((np.abs(math.sqrt(A.GAMMA) + w) ** 2 < A.DET).mean())
        self.assertLess(abs(mf - pf), 5 * math.sqrt(pf / n))
        self.assertLess(abs(mm - pm), 5 * math.sqrt(pm / n))
        self.assertEqual(f"{100 * pf:.0f}", "5")
        self.assertEqual(f"{100 * pm:.1f}", "1.5")
        self.assertEqual(f"{100 * (1 - (1 - pf) ** 2):.1f}", "9.7")
        self.assertEqual(f"{100 * A.p_weak_detected(2):.2f}", "0.42")
        self.assertEqual(f"{100 * A.p_weak_detected(1):.2f}", "6.56")


if __name__ == "__main__":
    unittest.main()

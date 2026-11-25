# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Aggregation of the device numerators A_n [.., N, dh] and denominators B_n [.., N] (eq. (2)) into the two sums of
eq. (3), for every server trajectory (one entry of the batch). Modes of a configuration:
  exact    sum of the device parts (exact aggregation)
  aa       AirAttn and the scale-acquisition baselines over the fading channel (over_the_air.AirSim), and the
           secure aggregation that shares the anonymous scale exchange (scheme 3s)
  digital  every device sends its numerator with `bits`-bit uniform quantization (scale = its largest |entry|) and its
           denominator and scale as floats with an 11-bit mantissa; the server sums the dequantized parts. It appears
           only as a reference trajectory of the runs v4t* and is not reported in the paper.
Options of any configuration:
  layers   layers with remote access; in the other layers the server attends only to its own tokens ([] = closed book)
  q8       the devices compute their parts from the 8-bit downlink query
"""
import torch

from .coherence import AirSimBlk
from .over_the_air import AirSim


def mantissa11(x):
    m, e = torch.frexp(x)
    return torch.ldexp(torch.round(m * 2048.0) / 2048.0, e)


def _bc(v, ref):  # [C] -> broadcastable against ref [C, ...]
    return v.view(-1, *([1] * (ref.dim() - 1)))


class Agg:
    def __init__(self, cfgs, L, gen, coherence=False):
        """cfgs: one configuration per trajectory; gen: the random generator of the question; coherence: draw the
        channel of the configurations with "blk" per coherence patch (coherence.AirSimBlk)."""
        self.cfgs, self.gen, dev = cfgs, gen, gen.device
        self.lmask = torch.tensor([[c.get("layers") is None or l in c["layers"] for l in range(L)] for c in cfgs],
                                  dtype=torch.float32, device=dev)
        self.full = bool(self.lmask.min() > 0)
        self.dig = [i for i, c in enumerate(cfgs) if c["mode"] == "digital"]
        aa = [i for i, c in enumerate(cfgs) if c["mode"] == "aa"]
        self.aa = torch.tensor(aa, dtype=torch.long, device=dev) if aa else None
        sim = AirSimBlk if coherence else AirSim
        self.sim = sim([cfgs[i] for i in aa], gen, L) if aa else None
        q8 = [bool(c.get("q8", False)) for c in cfgs]
        self.q8 = torch.tensor(q8, device=dev) if any(q8) else None   # devices see the 8-bit downlink query
        assert all(c["mode"] in ("exact", "digital", "aa") for c in cfgs)

    def combine(self, l, Adev, Bdev, ctx=None):
        A, B = Adev.sum(-2), Bdev.sum(-1)
        if self.aa is not None:  # one round of the over-the-air schemes (over_the_air.AirSim.round)
            i = self.aa
            A[i], B[i] = self.sim.round(l, Adev[i], Bdev[i], ctx["mr"][i], ctx["l0"][i], ctx["qn"][i], ctx["remote"],
                                        ctx["temp"][i], ctx["s"][i] if "s" in ctx else None)
        for i in self.dig:
            qmax, a = 2 ** (self.cfgs[i]["bits"] - 1) - 1, Adev[i]
            s = mantissa11(a.abs().amax(-1, keepdim=True)).clamp_min(1e-38)
            A[i] = (torch.round(a / s * qmax) / qmax * s).sum(-2)
            B[i] = mantissa11(Bdev[i]).sum(-1)
        if not self.full:
            lm = self.lmask[:, l]
            A, B = A * _bc(lm, A), B * _bc(lm, B)
        return A, B

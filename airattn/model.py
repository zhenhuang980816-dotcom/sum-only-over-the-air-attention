# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Qwen2 decoder (Qwen2.5-Instruct) with a server KV cache and device-held KV caches (Section II).

Weights and the large matrix products are fp16; the residual stream, the norms, RoPE, the keys, the values and the
attention are fp32. The attention over the device caches keeps the softmax numerator and denominator of every device
apart (eq. (2)), so that an aggregator (aggregation.Agg) sums them exactly, over the air with noise, or after
quantization (eq. (3)), and the server merges the two sums with its own attention by eq. (4).
"""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


def quant8(q):
    """8-bit query with a max-abs scale per (head, token) vector, as broadcast on the downlink (Section II-C)."""
    s = q.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127.0
    return torch.round(q / s) * s


class Remote:
    """Device-held KV caches: K[l], V[l] of shape [Hkv, R, dh] (after RoPE); device n holds the contiguous token
    segment segs[n]. APE context adjustment (eqs. (1) and (4)): the logits of the context tokens are divided by the
    temperature `temp` and the total device LSE is multiplied by `s` (floats, or tensors [C] with one value per server
    trajectory)."""

    def __init__(self, K, V, segs, temp=1.0, s=1.0):
        self.K, self.V, self.segs = K, V, segs
        self.temp, self.s = temp, s


class Qwen2:
    def __init__(self, path, device="cuda:0", dtype=torch.float16, lora=None):
        cfg = json.loads((Path(path) / "config.json").read_text())
        self.cfg = cfg
        self.L, self.H, self.Hkv = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.D = cfg["hidden_size"]
        self.dh, self.G = self.D // self.H, self.H // self.Hkv
        self.eps, self.dev, self.dtype = cfg["rms_norm_eps"], torch.device(device), dtype
        self.scale = 1.0 / math.sqrt(self.dh)
        w = {}
        for f in sorted(Path(path).glob("*.safetensors")):
            with safe_open(str(f), framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    w[k] = fh.get_tensor(k).to(self.dev, dtype)
        self.embed = w.pop("model.embed_tokens.weight")
        self.lm_head = w.pop("lm_head.weight", self.embed)
        self.norm = w.pop("model.norm.weight")
        names = {"ln1": "input_layernorm.weight", "ln2": "post_attention_layernorm.weight",
                 "wq": "self_attn.q_proj.weight", "bq": "self_attn.q_proj.bias",
                 "wk": "self_attn.k_proj.weight", "bk": "self_attn.k_proj.bias",
                 "wv": "self_attn.v_proj.weight", "bv": "self_attn.v_proj.bias", "wo": "self_attn.o_proj.weight",
                 "wg": "mlp.gate_proj.weight", "wu": "mlp.up_proj.weight", "wd": "mlp.down_proj.weight"}
        self.layers = [{s: w.pop(f"model.layers.{i}.{n}") for s, n in names.items()} for i in range(self.L)]
        assert not w, f"unused weights {list(w)[:4]}"
        if lora is not None:  # merge the LoRA factors of scripts/finetune_lora.py: W += s B A (fp32, stored in dtype)
            st = torch.load(lora, map_location="cpu", weights_only=True)
            for W, d in zip(self.layers, st["p"]):
                for t, (A, Bm) in d.items():
                    W[t] = (W[t].float() + st["s"] * (Bm.float() @ A.float()).to(self.dev)).to(dtype)
        self.inv_freq = (1.0 / (cfg["rope_theta"] ** (torch.arange(0, self.dh, 2, dtype=torch.float64) / self.dh))
                         ).float().to(self.dev)

    # ---- pieces -------------------------------------------------------------------------------------------
    def rms(self, x, w):
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)).to(self.dtype) * w

    def rope(self, x, pos):
        """x [B, h, T, dh] fp32, pos [B, T]."""
        f = pos.to(torch.float32)[..., None] * self.inv_freq
        emb = torch.cat([f, f], -1)[:, None]
        h = self.dh // 2
        return x * emb.cos() + torch.cat([-x[..., h:], x[..., :h]], -1) * emb.sin()

    def logits(self, x):
        return F.linear(self.rms(x, self.norm), self.lm_head).float()

    # ---- attention ----------------------------------------------------------------------------------------
    def attend(self, l, q, K, V, mask, remote, agg, probe):
        B, H, T, dh = q.shape
        qg = q.view(B, self.Hkv, self.G, T, dh)
        z = torch.einsum("bkgtd,bksd->bkgts", qg, K) * self.scale
        z = z.masked_fill(~mask[:, None, None], float("-inf"))
        if remote is None:
            out = torch.einsum("bkgts,bksd->bkgtd", torch.softmax(z, -1), V)
            return out.reshape(B, H, T, dh)
        t = remote.temp if isinstance(remote.temp, float) else remote.temp.view(-1, 1, 1, 1, 1)
        qd = qg  # the query that the devices use: the 8-bit downlink query for the trajectories with q8
        if getattr(agg, "q8", None) is not None:
            qd = torch.where(agg.q8.view(-1, 1, 1, 1, 1), quant8(qg), qg)
        zr = torch.einsum("bkgtd,krd->bkgtr", qd, remote.K[l]) * self.scale / t                    # eq. (1)
        # server part with its own maximum, device parts with the common device offset (maximum over device tokens)
        ml, mr = z.amax(-1), zr.amax(-1)
        el, er = torch.exp(z - ml[..., None]), torch.exp(zr - mr[..., None])
        Al, Bl = torch.einsum("bkgts,bksd->bkgtd", el, V), el.sum(-1)
        Vr = remote.V[l]
        # eq. (2): numerator and denominator of every device, relative to the offset mr
        Adev = torch.stack([torch.einsum("bkgtr,krd->bkgtd", er[..., s:e], Vr[:, s:e]) for s, e in remote.segs], -2)
        Bdev = torch.stack([er[..., s:e].sum(-1) for s, e in remote.segs], -1)
        if hasattr(agg, "observe"):  # calibration statistics (scripts/collect_attention_stats.py)
            agg.observe(l, qg, ml, Bl, mr, Adev, Bdev)
        tv = torch.full((B,), remote.temp, device=q.device) if isinstance(remote.temp, float) else remote.temp
        sv = torch.full((B,), remote.s, device=q.device) if isinstance(remote.s, float) else remote.s
        ctx = {"mr": mr, "l0": torch.log(Bl) + ml, "qn": qd.norm(dim=-1), "remote": remote, "temp": tv, "s": sv}
        Ar, Br = agg.combine(l, Adev, Bdev, ctx)                                                   # eq. (3)
        out = self.mix(Al, Bl, ml, Ar, Br, mr, remote.s)
        if probe is not None:  # injected error of this layer: same inputs, exact sums (Fig. 5(b))
            ex = self.mix(Al, Bl, ml, Adev.sum(-2), Bdev.sum(-1), mr, remote.s)
            probe["err"][:, l] += (out - ex).pow(2).sum((1, 2, 3, 4))
            probe["ref"][:, l] += ex.pow(2).sum((1, 2, 3, 4))
        return out.reshape(B, H, T, dh)

    @staticmethod
    def mix(Al, Bl, ml, Ar, Br, mr, s=1.0):
        """Merge of eq. (4): the server part Al/Bl and the device part Ar/Br weighted by their masses
        e^(log Bl + ml) = e^(l0) and e^(s (log Br + mr)); s = 1 is one softmax over all tokens. Bl >= 1, Br >= 0
        (0 = no device mass)."""
        pos = Br > 0
        s = s if isinstance(s, float) else s.view(-1, 1, 1, 1)
        lr = torch.where(pos, s * (torch.log(Br.clamp_min(1e-38)) + mr), float("-inf"))
        lam = torch.sigmoid(lr - torch.log(Bl) - ml)
        rem = torch.where(pos[..., None], Ar / Br.clamp_min(1e-38)[..., None], 0.0)
        return (1 - lam)[..., None] * (Al / Bl[..., None]) + lam[..., None] * rem

    # ---- one forward over new tokens ----------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, ids, pos, kvalid, cache, remote=None, agg=None, probe=None, want="last"):
        """ids, pos [B, T]; kvalid [B, S+T] bool (valid keys of the cache and the new tokens); cache: list of (K, V)
        [B, Hkv, S, dh] or None. Causal among the new tokens. Returns (logits [B, V] of the last position, or the
        hidden states [B, T, D] with want="hidden", and the new cache)."""
        B, T = ids.shape
        S = 0 if cache is None else cache[0][0].shape[2]
        keys, rows = torch.arange(S + T, device=self.dev)[None, :], (S + torch.arange(T, device=self.dev))[:, None]
        # every query sees itself, so padding rows stay finite (their keys are masked for the real tokens)
        mask = (kvalid[:, None, :] & (keys <= rows)[None]) | (keys == rows)[None]
        x = F.embedding(ids, self.embed).float()
        new_cache = []
        for l, W in enumerate(self.layers):
            h = self.rms(x, W["ln1"])
            q = F.linear(h, W["wq"], W["bq"]).view(B, T, self.H, self.dh).transpose(1, 2).float()
            k = F.linear(h, W["wk"], W["bk"]).view(B, T, self.Hkv, self.dh).transpose(1, 2).float()
            v = F.linear(h, W["wv"], W["bv"]).view(B, T, self.Hkv, self.dh).transpose(1, 2).float()
            q, k = self.rope(q, pos), self.rope(k, pos)
            if cache is not None:
                k, v = torch.cat([cache[l][0], k], 2), torch.cat([cache[l][1], v], 2)
            new_cache.append((k, v))
            a = self.attend(l, q, k, v, mask, remote, agg, probe)
            x = x + F.linear(a.transpose(1, 2).reshape(B, T, self.D).to(self.dtype), W["wo"]).float()
            h = self.rms(x, W["ln2"])
            x = x + F.linear(F.silu(F.linear(h, W["wg"])) * F.linear(h, W["wu"]), W["wd"]).float()
        if want == "hidden":
            return x, new_cache
        return self.logits(x[:, -1]), new_cache

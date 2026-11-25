# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Block encoding on the devices and server decoding with remote attention (Sections II-A and II-B), and plain greedy
generation for the answer-fusion baseline. Segments are tokenized separately and concatenated."""
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .aggregation import Agg
from .model import Qwen2, Remote

EOS = (151645, 151643)
PAD = 151643


class Engine:
    def __init__(self, model_path, device, dtype=torch.float16, lora=None):
        self.m = Qwen2(model_path, device, dtype, lora)
        self.tok = Tokenizer.from_file(str(Path(model_path) / "tokenizer.json"))
        self.dev = self.m.dev

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False).ids

    def dec(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    def _t(self, x, dtype=torch.long):
        return torch.tensor(x, dtype=dtype, device=self.dev)

    # ---- plain greedy generation, batched with left padding (answer fusion) ------------------------------
    @torch.no_grad()
    def generate(self, prompts, max_new):
        """prompts: token lists; max_new: int or per-prompt list. Returns (texts, token counts)."""
        B = len(prompts)
        caps = [max_new] * B if isinstance(max_new, int) else list(max_new)
        T = max(len(p) for p in prompts)
        ids = torch.full((B, T), PAD, dtype=torch.long, device=self.dev)
        valid = torch.zeros((B, T), dtype=torch.bool, device=self.dev)
        for b, p in enumerate(prompts):
            ids[b, T - len(p):] = self._t(p)
            valid[b, T - len(p):] = True
        pos = (valid.long().cumsum(1) - 1).clamp_min(0)
        logits, cache = self.m.forward(ids, pos, valid, None)
        out, done = [[] for _ in range(B)], [False] * B
        cur = pos[:, -1:]
        for step in range(max(caps)):
            nxt = logits.argmax(-1)
            for b, t in enumerate(nxt.tolist()):
                if not done[b]:
                    if t in EOS or len(out[b]) >= caps[b]:
                        done[b] = True
                    else:
                        out[b].append(t)
                        done[b] = len(out[b]) >= caps[b]
            if all(done):
                break
            cur = cur + 1
            valid = torch.cat([valid, torch.ones((B, 1), dtype=torch.bool, device=self.dev)], 1)
            logits, cache = self.m.forward(nxt[:, None], cur, valid, cache)
        return [self.dec(o) for o in out], [len(o) for o in out]

    # ---- block encoding on the devices (Section II-A) -----------------------------------------------------
    @torch.no_grad()
    def encode_devices(self, pre, blks, temp=1.0, s=1.0):
        """pre: prefix tokens (shared by the server and all devices); blks: the context tokens of every device. Each
        device encodes its context after the prefix at the positions P, P+1, ... and sees no other context, so all
        contexts share the same positions. Returns (prefix cache, Remote, first suffix position)."""
        m, P, N = self.m, len(pre), len(blks)
        _, pcache = m.forward(self._t([pre]), self._t([list(range(P))]),
                              torch.ones((1, P), dtype=torch.bool, device=self.dev), None, want="hidden")
        # devices in chunks whose fp32 scores [n, H, Tb_c, P + Tb_c] stay below 2^28 entries (one batch when they fit);
        # a chunk is padded to its own longest context and its keys are copied out before the next chunk, so neither
        # the scores nor the padded caches of all N devices are held at once (N = 50); the devices do not see each
        # other, so chunking changes only the memory
        Ks, Vs, segs, c = [[] for _ in range(m.L)], [[] for _ in range(m.L)], [], 0
        while c < N:
            n, Tc = 0, 0
            while c + n < N:
                t = max(Tc, len(blks[c + n]))
                if n and (n + 1) * m.H * t * (P + t) > 2 ** 28:
                    break
                n, Tc = n + 1, t
            ids = torch.full((n, Tc), PAD, dtype=torch.long, device=self.dev)
            newv = torch.zeros((n, Tc), dtype=torch.bool, device=self.dev)
            for j, b in enumerate(blks[c:c + n]):
                ids[j, :len(b)] = self._t(b)
                newv[j, :len(b)] = True
            pos = (P + torch.arange(Tc, device=self.dev))[None].expand(n, -1)
            kvalid = torch.cat([torch.ones((n, P), dtype=torch.bool, device=self.dev), newv], 1)
            cache = [(K.expand(n, -1, -1, -1), V.expand(n, -1, -1, -1)) for K, V in pcache]
            _, dc = m.forward(ids, pos, kvalid, cache, want="hidden")
            for j, b in enumerate(blks[c:c + n]):
                for l in range(m.L):
                    Ks[l].append(dc[l][0][j, :, P:P + len(b)].clone())
                    Vs[l].append(dc[l][1][j, :, P:P + len(b)].clone())
                segs.append((sum(len(x) for x in blks[:c + j]), sum(len(x) for x in blks[:c + j + 1])))
            del dc, cache
            c += n
        Tb = max(len(b) for b in blks)
        remote = Remote([torch.cat(k, 1) for k in Ks], [torch.cat(v, 1) for v in Vs], segs, temp, s)
        return pcache, remote, P + Tb

    # ---- server decoding with remote attention, one trajectory per aggregation configuration ----------------
    @torch.no_grad()
    def decode_remote(self, pcache, remote, suf, start, cfgs, max_new, seed, probe=False, agg=None):
        """Greedy decoding of up to max_new tokens for every configuration of cfgs in one batch; the random
        generator of the channel and the noise starts from `seed`. With probe, the injected error of every layer
        (Fig. 5(b)) is recorded. Returns (texts, token lists, per-layer NMSE or None)."""
        m, C, Ts = self.m, len(cfgs), len(suf)
        gen = torch.Generator(device=self.dev).manual_seed(seed)
        agg = Agg(cfgs, m.L, gen) if agg is None else agg
        self.last_agg = agg
        P = pcache[0][0].shape[2]
        cache = [(K.expand(C, -1, -1, -1), V.expand(C, -1, -1, -1)) for K, V in pcache]
        ids = self._t([suf] * C)
        pos = (start + torch.arange(Ts, device=self.dev))[None].expand(C, -1)
        valid = torch.ones((C, P + Ts), dtype=torch.bool, device=self.dev)
        pr = {"err": torch.zeros((C, m.L), device=self.dev), "ref": torch.zeros((C, m.L), device=self.dev)} \
            if probe else None
        logits, cache = m.forward(ids, pos, valid, cache, remote, agg, pr)
        out, done, cur = [[] for _ in range(C)], [False] * C, pos[:, -1:]
        self.nonfinite = [0] * C
        for step in range(max_new):
            for b, ok in enumerate(torch.isfinite(logits).all(-1).tolist()):
                self.nonfinite[b] += (not ok) and not done[b]
            nxt = logits.argmax(-1)
            for b, t in enumerate(nxt.tolist()):
                if not done[b]:
                    if t in EOS:
                        done[b] = True
                    else:
                        out[b].append(t)
                        done[b] = len(out[b]) >= max_new
            if all(done):
                break
            cur = cur + 1
            valid = torch.cat([valid, torch.ones((C, 1), dtype=torch.bool, device=self.dev)], 1)
            logits, cache = m.forward(nxt[:, None], cur, valid, cache, remote, agg, pr)
        nmse = (pr["err"] / pr["ref"].clamp_min(1e-30)).tolist() if probe else None
        return [self.dec(o) for o in out], out, nmse

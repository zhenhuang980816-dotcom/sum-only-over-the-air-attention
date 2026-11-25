# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""AirAttn with one channel per coherence patch (Table IV, row "One channel per coherence patch").

AirSimBlk is over_the_air.AirSim for the schemes 3a and 3s with one server antenna. A configuration with "blk": True
draws its channels per coherence patch instead of once per answer: in every layer, the level bins of every head (the
offset code of the block), the data block of every head, and the scaling code of the round each lie in their own
coherence patch, independent Rayleigh across patches (and across the patches of the first round), static over the
answer; with Md device antennas every patch gets its own maximum-ratio transmission from the device's own estimate. The
device estimates every patch anew in every round (CN(0, se2) error, as the per-round estimate of AirSim). Detection,
the per-bin reading (nd) and the back-off are per patch; the scaling that a device supports is
eta_n = D / sum_h (E_{n,h} / |e^_{n,h}|^2) (the per-patch form of eq. (16)), and every block is inverted from its own
estimate. The patch channels come from a separate generator, so the draws of configurations without blk are exactly
those of AirSim, and a batch without blk gives the numbers of AirSim.
"""
import math

import torch

from .over_the_air import (DET_SNR, ND_QMAX, TB_ETA, TB_TARGET, LEVEL_EDGES, LEVEL_TOP, AirSim, backoff, cn, level_bins,
                           scaling_grid)


class AirSimBlk(AirSim):
    def __init__(self, cfgs, gen, L):
        super().__init__(cfgs, gen, L)
        assert all(c["scheme"] in ("3a", "3s") and int(c.get("M", 4)) == 1 and not c.get("perre", False)
                   and c.get("levels", 1) == 1 and c.get("fade", "static") == "static" for c in cfgs), \
            "AirSimBlk: 3a/3s, one server antenna, static channel"
        self.blk = torch.tensor([bool(c.get("blk", False)) for c in cfgs], device=self.dev)
        self.blk_any = bool(self.blk.any())
        assert not self.blk_any or self.paired, "blk only with paired draws"
        self.gen_blk = torch.Generator(device=self.dev).manual_seed(gen.initial_seed() + 104729) \
            if self.blk_any else None
        self.bch = {}

    def _blk_draw(self, shape):
        """effective channel [C, *shape] of every patch, one draw shared by the configurations (paired), with the
        maximum-ratio transmission of each configuration's own antenna count and estimation error"""
        C, dev = len(self.cfgs), self.dev
        out = torch.zeros((C, *shape), dtype=torch.complex64, device=dev)
        base = {}
        for i, md in enumerate(self.Md):
            if md not in base:
                base[md] = (cn(self.gen_blk, (md, *shape), dev), cn(self.gen_blk, (md, *shape), dev))
            hd = base[md][0]
            if md == 1:
                out[i] = hd[0]
            else:
                hh = hd + base[md][1] * self.se2[i].sqrt()
                w = hh.conj() / hh.norm(dim=0, keepdim=True).clamp_min(1e-30)
                out[i] = (hd * w).sum(0)
        return out

    def _blk_channels(self, l, nb, N):
        key = (l, nb)
        if key not in self.bch:  # bins of every head, data block of every head, scaling code of the round
            self.bch[key] = (self._blk_draw((nb, N)), self._blk_draw((nb, N)), self._blk_draw((N,)))
        return self.bch[key]

    def _est(self, e):
        return e + cn(self.gen_blk, e.shape, self.dev) * self.se2.sqrt().view(-1, *([1] * (e.dim() - 1)))

    # ---- one round (AirSim.round for 3a and 3s, with the channel per coherence patch) ------------------------------
    def round(self, l, a, b, mr, l0, qn, remote, temp, sape=None):
        C, Hkv, G, T, N, dh = a.shape
        dev, nb = a.device, Hkv * G * T
        if self.static is None:
            self.static = {"rmsv": [v.pow(2).mean((1, 2)).sqrt() for v in remote.V],
                           "vinf_d": [v.abs().amax(1) for v in remote.V],
                           "rmax": [k.norm(dim=-1).amax(-1) for k in remote.K],
                           "lmax": math.log(max(e - s for s, e in remote.segs))}
        if self.H is None:
            self.H, self.Hs = self._draw(N)
        per_blk = lambda x: x.view(1, Hkv, 1, 1).expand(C, Hkv, G, T).reshape(C, nb)
        rv = per_blk(self.static["rmsv"][l])
        gam = dh ** self.gexp
        A = a.reshape(C, nb, N, dh) / rv[..., None, None]
        Bv = b.reshape(C, nb, N)
        mr, l0, qn = mr.reshape(C, nb), l0.reshape(C, nb), qn.reshape(C, nb)
        sape = torch.ones(C, device=dev) if sape is None else sape.to(dev).float()
        lrel = l0 / sape.view(-1, 1)
        ln = torch.log(Bv.clamp_min(1e-38)) + mr[..., None]
        lq = l0[..., None] + (ln - l0[..., None]).clamp(-6e4, 6e4).half().float()
        pi2 = torch.softmax(lq, -1)
        st = self.state[l]
        has_pred = st is not None and T == 1
        # flat channel: exactly AirSim's quantities and random draws
        if self._mub is None or self._mub[0] is not self.Hs:
            self._mub = (self.Hs, self._beam(self.Hs, torch.ones((C, N), device=dev)))
        a_mu = self._mub[1]
        e_mu = torch.einsum("cm,cmn->cn", a_mu.conj(), self.H)
        ed_mu = e_mu + cn(self.gen, e_mu.shape, dev) * self.se2.sqrt().view(-1, 1)
        pt = TB_TARGET / self.snr.view(-1, 1)
        rx_snr = self.snr.view(-1, 1) * e_mu.abs() ** 2 * torch.clamp(pt / ed_mu.abs().pow(2).clamp_min(1e-30), max=1.0)
        det_f = rx_snr >= DET_SNR
        rot = e_mu / torch.where(ed_mu.abs() > 1e-12, ed_mu, torch.full_like(ed_mu, 1e-12))
        amp_f = rx_snr.clamp_min(0.0).sqrt() * torch.polar(torch.ones_like(rx_snr), torch.angle(rot))
        b3 = self.blk.view(-1, 1, 1)
        b2 = self.blk.view(-1, 1)
        if self.blk_any:  # per coherence patch: bins, data blocks [C, nb, N], scaling code [C, N]
            eb, edat, eeta = self._blk_channels(l, nb, N)
            edb, eddat, edeta = self._est(eb), self._est(edat), self._est(eeta)

            def recv(e, ed):
                snr = self.snr.view(-1, *([1] * (e.dim() - 1)))
                ptx = TB_TARGET / snr
                r = snr * e.abs() ** 2 * torch.clamp(ptx / ed.abs().pow(2).clamp_min(1e-30), max=1.0)
                ro = e / torch.where(ed.abs() > 1e-12, ed, torch.full_like(ed, 1e-12))
                return r >= DET_SNR, r.clamp_min(0.0).sqrt() * torch.polar(torch.ones_like(r), torch.angle(ro))

            det_bk, amp_bk = recv(eb, edb)
            det_ek, amp_ek = recv(eeta, edeta)
            det = torch.where(b3, det_bk, det_f[:, None, :].expand(C, nb, N))
            amp = torch.where(b3, amp_bk, amp_f[:, None, :].expand(C, nb, N))
            det_eta = torch.where(b2, det_ek, det_f)
            amp_eta = torch.where(b2, amp_ek, amp_f)
            ed_eta = torch.where(b2, edeta, ed_mu)
        else:
            det = det_f[:, None, :].expand(C, nb, N)
            amp, det_eta, amp_eta, ed_eta = amp_f[:, None, :].expand(C, nb, N), det_f, amp_f, ed_mu
        det_any = det.any(-1)                                                    # [C, nb]
        ref = torch.maximum(lrel + st[0], lrel) if has_pred else lrel
        edges = LEVEL_EDGES.to(dev)
        upper = torch.cat([edges[1:], torch.tensor([LEVEL_TOP], device=dev)])
        d = ln - ref[..., None]
        k = level_bins(d)
        kseen = torch.where(det, k, torch.full_like(k, -2))
        top = kseen.amax(-1)
        above = top >= 64
        lseen = torch.where(det, ln, torch.full_like(ln, -1e30)).amax(-1)
        c_in = ref + upper[top.clamp(0, 63)]
        c_below = ref + edges[0]
        lost = (top < 0) & (ref > lrel + 1e-4) & det_any
        c7 = torch.where(above | lost, lseen, torch.where(top >= 0, c_in, c_below))
        ovf7 = (above | lost).any(-1).float()
        if self.nd_any:
            phr = torch.randn((1 if self.paired else C, k.shape[1], N), generator=self.gen_nd, device=dev)
            phr = phr.expand(C, -1, -1) * self.theta.view(-1, 1, 1)
            topn = self._run_read(amp * torch.polar(torch.ones_like(phr), phr), k.clamp(-1, 64), 65)
            above_n = topn >= 64
            lost_n = (topn < 0) & (ref > lrel + 1e-4) & det_any
            c_n = torch.where(above_n | lost_n, lseen, torch.where(topn >= 0, ref + upper[topn.clamp(0, 63)], c_below))
            ndm = self.nd.view(-1, 1)
            self.diag["nd_up"] += ((c_n > c7 + 1e-6) & ndm).float().mean(-1)
            self.diag["nd_down"] += ((c_n < c7 - 1e-6) & ndm).float().mean(-1)
            c7 = torch.where(ndm, c_n, c7)
            above, lost = torch.where(ndm, above_n, above), torch.where(ndm, lost_n, lost)
            ovf7 = (above | lost).any(-1).float()
        own7 = torch.where(k >= 64, ln, torch.where(k < 0, ref[..., None] + edges[0],
                                                    ref[..., None] + upper[k.clamp(0, 63)]))
        own7 = torch.where((above | lost)[..., None], ln, own7)
        c = c7
        delta = (c - mr).clamp(-30.0, 80.0)
        s = torch.exp(-delta)
        Ap, Bp = A * s[..., None, None], Bv * s[..., None]
        fl = torch.ones_like(Bp)
        Eb = fl.double().pow(2) * (Ap.double().pow(2).sum(-1) + (gam.double() ** 2).view(-1, 1, 1) * Bp.double().pow(2))
        Ehb = Eb
        Ehat = Ehb.sum(1)
        Dc = (torch.where(self.iqm, 65.0, 129.0) * nb).double()
        _ = cn(self.gen, (C, N), dev)            # AirSim draws the estimate of its unused receive-beam channel here
        e, ed = e_mu, ed_mu
        Ecode = Ehat
        Ecode_b = Ehb
        if bool(self.cons.any()):
            Eown_b = Eb * torch.exp(2.0 * ((mr + delta)[..., None] - own7).double())
            Eown = Eown_b.sum(1)
            Ecode = torch.where(self.cons.view(-1, 1), Eown, Ehat)
            Ecode_b = torch.where(self.cons.view(-1, 1, 1), Eown_b, Ehb)
        eta_n = Dc.view(-1, 1) * ed.abs().double() ** 2 / Ecode.clamp_min(1e-300)
        if self.blk_any:   # per-patch form of eq. (16): D / sum_h E_{n,h} / |e^_{n,h}|^2
            inv_b = 1.0 / eddat.abs().double().pow(2).clamp_min(1e-300)
            eta_bk = Dc.view(-1, 1) / (Ecode_b * inv_b).sum(1).clamp_min(1e-300)
            eta_n = torch.where(b2, eta_bk, eta_n)
        part = det_eta & (ed_eta.abs() ** 2 >= self.gth.view(-1, 1))
        part = torch.where(part.any(-1, keepdim=True), part, torch.where(det_eta.any(-1, keepdim=True), det_eta,
                                                                       torch.ones_like(det_eta)))
        eta7 = torch.where(part, eta_n, torch.full_like(eta_n, float("inf"))).amin(-1)
        eta7 = scaling_grid(eta7)
        if self.nd_any:
            ndc = self.nd
            tx = ed_eta.abs() ** 2 >= self.gth.view(-1, 1)
            tx = torch.where(tx.any(-1, keepdim=True), tx, torch.ones_like(tx))
            qn_ = torch.floor(torch.log10(eta_n.clamp_min(1e-300)) / TB_ETA)
            qtop = torch.where(tx, qn_, torch.full_like(qn_, -1e9)).amax(-1, keepdim=True)
            rel = torch.where(tx, (qtop - qn_).clamp(max=ND_QMAX - 1), torch.full_like(qn_, -1.0)).long()
            nq = min(int(rel.max().item()) + 13, ND_QMAX)
            phq = torch.randn((1 if self.paired else C, N), generator=self.gen_nd, device=dev)
            phq = phq.expand(C, N) * self.theta.view(-1, 1)
            ampq = (amp_eta * torch.polar(torch.ones_like(phq), phq))[:, None, :]
            topq = self._run_read(ampq, rel[:, None, :], nq)[:, 0]
            eta_nd = torch.where(topq >= 0, 10.0 ** ((qtop[:, 0] - topq.double()) * TB_ETA), eta7)
            self.diag["nd_eta_up"] += ((eta_nd > eta7 * (1 + 1e-9)) & ndc).float()
            self.diag["nd_eta_down"] += ((eta_nd < eta7 * (1 - 1e-9)) & ndc).float()
            self.diag["nd_eta_empty"] += ((topq < 0) & ndc).float()
            eta7 = torch.where(ndc, eta_nd, eta7)
        eta = eta7
        slack = Dc.view(-1, 1) * ed.abs().double() ** 2 / (eta.view(-1, 1) * Ehat.clamp_min(1e-300))
        eps = e / torch.where(ed.abs() > 1e-12, ed, torch.full_like(ed, 1e-12))
        eps_b = eps[:, None, :].expand(C, nb, N)
        if self.blk_any:   # every block inverted from its own estimate, the budget spread over the blocks
            slack_bk = Dc.view(-1, 1) / (eta.view(-1, 1) * (Ehb * inv_b).sum(1).clamp_min(1e-300))
            slack = torch.where(b2, slack_bk, slack)
            eps_bk = edat / torch.where(eddat.abs() > 1e-12, eddat, torch.full_like(eddat, 1e-12))
            eps_b = torch.where(b3, eps_bk, eps_b)
        ratio = torch.where(Eb > 0, Ehb / Eb.clamp_min(1e-300), torch.ones_like(Eb))
        kap = backoff(slack, ratio)
        sig = (1.0 / (2.0 * self.snr.double() * eta)).sqrt().float()
        ph = torch.randn((C, nb, N, 1), generator=self.gen, device=dev) * self.theta.view(-1, 1, 1, 1)
        z = (kap[..., None] * eps_b[..., None]) * torch.polar(torch.ones_like(ph), ph)
        zr, zi = z.real, z.imag

        def rx(Xa, Xb):
            ya = None
            if self.any_iq:
                aI, aQ = Xa[..., 0::2], Xa[..., 1::2]
                rn, im = zr[..., :dh // 2], zi[..., :dh // 2]
                ya = torch.stack([(rn * aI - im * aQ).sum(2), (im * aI + rn * aQ).sum(2)], -1).reshape(C, nb, dh)
            if self.any_pam:
                yp = (zr[..., :1] * Xa).sum(2)
                ya = yp if ya is None else torch.where(self.iqm.view(-1, 1, 1), ya, yp)
            yb = (zr[..., -1] * Xb * gam.view(-1, 1, 1)).sum(2)
            ya = ya + torch.randn(ya.shape, generator=self.gen, device=dev) * sig.view(-1, 1, 1)
            yb = yb + torch.randn(yb.shape, generator=self.gen, device=dev) * sig.view(-1, 1)
            return ya, yb / gam.view(-1, 1)

        m0 = torch.ones_like(Bp)
        Ar, Br = rx(Ap * m0[..., None], Bp * m0)
        sigb = (sig / gam).view(-1, 1).expand(C, nb)
        Br = torch.maximum(Br, sigb)
        if bool((self.code == 8).any()):  # 3s: exact masked sum of common-grid values, a range per value dimension
            bits = self.bits.view(-1, 1, 1)
            vd = self.static["vinf_d"][l].view(1, Hkv, 1, 1, dh).expand(C, Hkv, G, T, dh).reshape(C, nb, 1, dh)
            ra = vd / rv.view(C, nb, 1, 1)
            da, db = 2 * ra / (2 ** bits[..., None] - 1), 1.0 / (2 ** bits - 1)
            fit = torch.maximum(Bp, (Ap.abs() / ra).amax(-1))
            ks = (1.0 / fit.clamp_min(1e-30)).clamp(max=1.0)
            qa = (torch.round((Ap * ks[..., None]).clamp(-ra, ra) / da) * da).sum(2)
            qb = (torch.round((Bp * ks).clamp(0, 1) / db) * db).sum(-1)
            sa = (self.code.view(-1, 1) == 8)
            Ar = torch.where(sa[..., None], qa, Ar)
            Br = torch.where(sa, torch.maximum(qb, db.view(-1, 1) / 2), Br)
        if has_pred:
            rel_ = c + torch.log(Br) - lrel
            self.state[l] = (rel_.view(C, Hkv * G, T)[..., -1], st[1])
        else:
            rel_ = c + torch.log(Br) - lrel
            self.state[l] = (rel_.view(C, Hkv * G, T)[..., -1], pi2.view(C, Hkv * G, T, N)[..., -1, :])
        tot = (Bp * fl).sum(-1)
        self.diag["rounds"] += 1
        self.diag["snr_db"] += (20 * torch.log10((tot / sigb).clamp_min(1e-30))).median(-1).values
        share = Bv / Bv.sum(-1, keepdim=True).clamp_min(1e-38)
        self.diag["backoff"] += ((kap < 0.99).float() * share).sum(-1).mean(-1)
        self.diag["backoff9"] += ((kap < 0.9).float() * share).sum(-1).mean(-1)
        self.diag["lev1"] += ovf7
        uns = ((~det_f).float() * share.mean(1)).sum(-1)
        if self.blk_any:
            uns = torch.where(self.blk, ((~det).float() * share).sum(-1).mean(-1), uns)
        self.diag["unseen"] += uns
        Bg = Br.double() / s.double()
        Ag = Ar.double() * rv[..., None].double() / s[..., None].double()
        f = torch.where(Bg > 1e34, 1e34 / Bg, torch.ones_like(Bg))
        Ag, Bg = (Ag * f[..., None]).clamp(-3e38, 3e38).float(), (Bg * f).float()
        return Ag.view(C, Hkv, G, T, dh), Bg.view(C, Hkv, G, T)

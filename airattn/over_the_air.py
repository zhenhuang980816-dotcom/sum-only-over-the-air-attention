# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""AirAttn over the fading multiple-access channel: anonymous scale exchange (Section III) and over-the-air sum
(Section IV), together with the scale-acquisition baselines of Table III and the secure aggregation that shares the
anonymous scale exchange (Section V-A).

One round = one layer of one forward: the first round carries all suffix tokens, a decoding round one token (Section
II-B). The device parts arrive relative to the largest device logit mr of the head (which no device knows) and the
received sums are returned in the same units, so model.Qwen2.mix applies unchanged.

Schemes (cfg["scheme"]):
  3a     AirAttn. Scale exchange by thermometer codes over level bins relative to the reference r of eq. (10), with
         the relevance level l0 / S of eq. (9) in the first round: 48 bins of 0.5 nat on [-12, 12), 16 bins of 1 nat on
         [12, 28) and a flag bin (eq. (11)). A device occupies the bins up to its level, so the server learns the
         largest level and noisy counts, never who. Detection (eq. (12)): a device pre-equalizes its bins to the
         received SNR Gamma = 10 (full power if its channel is too weak) and is detected when its received SNR reaches
         vartheta = 3; without bin errors (the default) the occupied bins are those of the detected devices, so the
         offset is the upper edge of the highest bin of a detected device (eqs. (13) and (14)); above the range, or
         with an empty run while r > l*, the further exchange returns the largest LSE of the detected devices.
         Scaling code (eq. (16)): every device codes its supportable scaling D |e^_n|^2 / E_n on a 0.5 dB grid with
         its conservative energy at the upper edge of its own bin ("cons"); the server takes the lowest occupied bin.
         With "nd", detection is per bin (Table II, per-bin column): the devices that occupy a bin add up with their
         pre-equalized amplitudes, phase errors of their own estimates and residual phases, CN(0, 1) noise is added,
         a bin is occupied when its energy reaches vartheta, and the runs are read as in eq. (13); the further
         exchange keeps the rule on the mean SNR. Sum exchange (Section IV-A): numerators divided by the value RMS of
         the head, denominators multiplied by the gain gamma = dh^(1/4) (eq. (19)), I/Q packing (two reals per RE),
         maximum-ratio transmission from the device's own estimate, channel inversion with the common scaling, and
         the per-device back-off of eq. (17). The receive beam is mass-unaware (none for one server antenna).
  3s     secure aggregation (Section V-A): the scale exchange of 3a, then every device quantizes its scaled numerator
         and denominator on a common uniform grid of `bits` bits whose range is the public largest |value| of each
         value dimension (1 for the denominator); the masked sum is exact, so the error is the sum of the N
         quantization errors. A device whose block does not fit the grid (an undetected device) scales its numerator
         and denominator down together.
  1r     one exchange per decoding layer (Table III, 1R): the offset is the reference (l0, or l0 / S with "rel") plus
         the previous round's gap between the received total LSE and the reference; the power scaling assumes that
         every device keeps its share of the first round, which runs with the true powers, with headroom e^mu; with
         levels = 2 an overflow copy of the resource grid with scale e^-kd carries the blocks whose mass exceeds e^mu.
  bound  one exchange (Bound): offset from the norm bound |q| max|k| / (sqrt(dh) T), power scaling as if every device
         could hold the whole mass.
  pm     two exchanges (PM): an over-the-air power mean estimates the total LSE from sum_n exp(l_n - U), U = norm bound
         plus log(longest context), then as bound.
  local  one exchange (Local): offset = the reference (l0, or l0 / S with "rel"), power scaling with headroom e^mu.
  2r     two exchanges with the per-device powers known to the server. Reference trajectory of the runs v4t* only (it
         keeps their random draws); it is not admissible under the sum-only constraint and not reported.
Channel (Section II-C): M server antennas (M = 1 for 3a and 3s), Rayleigh h_n ~ CN(0, I), static over the answer
("static") or redrawn at every forward ("step"). With "paired" all configurations with the same antenna counts share
one draw of the channels and of the estimation errors (scaled by their own SNR and pilots). With Md device antennas
(M = 1 only) the device transmits by maximum-ratio transmission from its own estimate, so the single-antenna server
still receives one sum and the effective channel is the scalar e_n = h_n^T w_n. Estimation errors (eq. (6)): CN(0, se2)
with se2 = 1 / (Lp rho) (Lp = None: perfect estimates), drawn anew in every round. Residual phase N(0, theta^2) per
device and block ("perre": per RE). "iq": False sends one real per RE (PAM).
"""
import math

import torch

# scheme codes; the over-the-air branches below test these numbers
SCHEMES = {"2r": 0, "1r": 1, "bound": 2, "pm": 3, "local": 4, "3a": 7, "3s": 8}
DET_SNR, TB_TARGET = 3.0, 10.0          # detection threshold vartheta and pre-equalized SNR Gamma (linear, eq. (11))
# level bins relative to the reference: 48 of 0.5 nat on [-12, 12), 16 of 1 nat on [12, 28) (lower edges nu_0..nu_63)
LEVEL_EDGES = torch.cat([torch.arange(-12.0, 12.0, 0.5), torch.arange(12.0, 28.0, 1.0)])
LEVEL_TOP = 28.0                            # nu_64
TB_ETA = 0.05                            # scaling grid: 0.5 dB, in log10 units of the power scaling eta
ND_QMAX = 200                            # per-bin reading of the scaling code: longest run read (100 dB)


def cn(gen, shape, dev):
    """CN(0, 1) samples."""
    return torch.complex(torch.randn(shape, generator=gen, device=dev),
                         torch.randn(shape, generator=gen, device=dev)) / math.sqrt(2.0)


def level_bins(d):
    """Level k_n of eq. (11) from the LSE relative to the reference, d = l_n - r: -1 below the range, 0 to 63 inside,
    64 (flag bin) above."""
    k = torch.bucketize(d.contiguous(), LEVEL_EDGES.to(d.device), right=True) - 1
    return torch.where(d >= LEVEL_TOP, torch.full_like(k, 64), k)


def run_top(occ):
    """eq. (13): top bin of the run of occupied bins occ [..., nbin] read from bin 0 upward; the run bridges a single
    empty bin and ends at the first two consecutive empty bins (bins beyond the last count as empty). -1 marks an
    empty run."""
    lead, nbin, dev = occ.shape[:-1], occ.shape[-1], occ.device
    emp = torch.cat([~occ, torch.ones((*lead, 1), dtype=torch.bool, device=dev)], -1)
    end2 = emp[..., :-1] & emp[..., 1:]                                          # bins j and j + 1 empty
    j0 = torch.where(end2.any(-1), end2.float().argmax(-1), torch.full(lead, nbin, dtype=torch.long, device=dev))
    pos = torch.arange(nbin, device=dev).expand(*lead, nbin)
    return torch.where(occ & (pos < j0[..., None]), pos, torch.full_like(pos, -1)).amax(-1)


def scaling_grid(eta):
    """eq. (16): a power scaling rounded down to the 0.5 dB grid, 10^(floor(20 log10 eta) / 20)."""
    return 10.0 ** (torch.floor(torch.log10(eta) / TB_ETA) * TB_ETA)


def backoff(slack, ratio):
    """eq. (17): back-off factor of every block, min{1, sqrt(D |e^_n|^2 / (eta E_n))}; slack [C, N] =
    D |e^_n|^2 / (eta E^_n) with the energy E^_n that the server assumes, ratio [C, nb, N] = assumed over true block
    energy (1 for 3a and 3s)."""
    return torch.clamp((slack[:, None, :] * ratio).sqrt(), max=1.0).float()


class AirSim:
    def __init__(self, cfgs, gen, L):
        self.cfgs, self.gen, self.L = cfgs, gen, L
        self.dev = gen.device
        f = lambda k, d: torch.tensor([float(c.get(k, d)) for c in cfgs], device=self.dev)
        self.snr = 10.0 ** (f("snr_db", 20.0) / 10.0)
        self.se2 = torch.tensor([0.0 if c.get("Lp") is None else 1.0 / (c["Lp"] * 10.0 ** (c["snr_db"] / 10.0))
                                 for c in cfgs], device=self.dev)
        self.theta, self.gth, self.mu, self.pif, self.kd = f("theta", 0.0), f("gth", 0.0), f("mu", 1.0), \
            f("pif", 0.0), f("kd", 2.0)
        self.lev2 = torch.tensor([c.get("levels", 1) == 2 for c in cfgs], device=self.dev)
        self.bits = f("bits", 8)
        self.iqm = torch.tensor([bool(c.get("iq", True)) for c in cfgs], device=self.dev)
        self.any_iq, self.any_pam = bool(self.iqm.any()), not bool(self.iqm.all())
        assert all(c.get("iq", True) or not c.get("perre", False) for c in cfgs), "per-RE phase only with I/Q"
        self.perre = any(c.get("perre", False) for c in cfgs)
        self.perre_m = torch.tensor([c.get("perre", False) for c in cfgs], device=self.dev)
        self.code = torch.tensor([SCHEMES[c["scheme"]] for c in cfgs], device=self.dev)
        self.Mt = [int(c.get("M", 4)) for c in cfgs]
        self.Mx = max(self.Mt)
        self.Md = [int(c.get("Md", 1)) for c in cfgs]
        self.gexp = f("gexp", 0.25)      # denominator gain gamma = dh^gexp (eq. (19); Fig. 5(b) varies it)
        # 1r, local: reference at the relevance level l0 / S instead of l0
        self.rel = torch.tensor([bool(c.get("rel", False)) for c in cfgs], device=self.dev)
        self.cons = torch.tensor([bool(c.get("cons", False)) for c in cfgs], device=self.dev)
        self.paired = any(c.get("paired", False) for c in cfgs)
        # nd: per-bin detection; its bin noise and phases come from a separate generator, so configurations without nd
        # draw exactly as they would without it
        self.nd = torch.tensor([bool(c.get("nd", False)) for c in cfgs], device=self.dev)
        self.nd_any = bool(self.nd.any())
        self.gen_nd = torch.Generator(device=self.dev).manual_seed(gen.initial_seed() + 7919) if self.nd_any else None
        assert all(md == 1 or m == 1 for md, m in zip(self.Md, self.Mt)), "device antennas only with M = 1"
        self.fade = [c.get("fade", "static") for c in cfgs]
        self.H = None
        self.state = [None] * L          # per layer: gap of the received total LSE to the reference, first-round shares
        self.diag = {k: torch.zeros(len(cfgs), device=self.dev) for k in ("rounds", "snr_db", "backoff", "backoff9",
                                                                           "lev1", "unseen")}
        self.nd_keys = ("nd_up", "nd_down", "nd_eta_up", "nd_eta_down", "nd_eta_empty") if self.nd_any else ()
        for k in self.nd_keys:  # offset above or below the reading without bin errors (share of blocks), scaling
            self.diag[k] = torch.zeros(len(cfgs), device=self.dev)
        self.static = None
        self._mug = None
        self._mub = None

    # ---- channel -----------------------------------------------------------------------------------------------
    def _draw(self, N):
        """Channels of one answer (or of one forward with "step"): H [C, M, N] true and Hs the server-side estimate.
        With Md > 1, the device's estimate of its channel vector is drawn here once, and the maximum-ratio precoder
        w_n chosen from it stays fixed while the channel is static; H[i, 0] is then the effective scalar channel
        e_n = h_n^T w_n. The estimate of e_n that a device inverts is drawn in round() with a fresh CN(0, se2) error in
        every round."""
        C, M = len(self.cfgs), self.Mx
        R = 1 if self.paired else C                                        # paired: one draw for all configurations
        H = cn(self.gen, (R, M, N), self.dev).expand(C, M, N).clone()
        for i, m in enumerate(self.Mt):
            H[i, m:] = 0
        E = cn(self.gen, (R, M, N), self.dev).expand(C, M, N) * self.se2.sqrt().view(-1, 1, 1)
        for i, m in enumerate(self.Mt):
            E[i, m:] = 0
        Hs = H + E
        base = {}
        for i, md in enumerate(self.Md):  # maximum-ratio transmission from the device's estimate (downlink pilots)
            if md > 1:
                if not self.paired or md not in base:
                    base[md] = (cn(self.gen, (md, N), self.dev), cn(self.gen, (md, N), self.dev))
                hd = base[md][0]
                hh = hd + base[md][1] * self.se2[i].sqrt()
                w = hh.conj() / hh.norm(dim=0, keepdim=True).clamp_min(1e-30)
                H[i, 0] = (hd * w).sum(0)
                Hs[i, 0] = hh.norm(dim=0).to(H.dtype)
        return H, Hs

    def _run_read(self, amp, top, nbin):
        """Per-bin reading of a thermometer code (nd): device n puts amp_n of amp [C, B, N] on the bins 0..top_n
        (top_n = -1: none) of nbin bins, every bin gets CN(0, 1) noise and is occupied when its energy reaches
        DET_SNR (eq. (12)), and the run is read by eq. (13). Returns its top bin [C, B], -1 for an empty run; the
        configurations share the noise when the draws are paired."""
        C, B, N = amp.shape
        dev = amp.device
        idx = (top.clamp(-1, nbin - 1) + 1).long()                                  # bucket 0 sends nothing
        br = torch.zeros((C, B, nbin + 1), device=dev).scatter_add_(-1, idx, amp.real.float().contiguous())
        bi = torch.zeros((C, B, nbin + 1), device=dev).scatter_add_(-1, idx, amp.imag.float().contiguous())
        yr = br[..., 1:].flip(-1).cumsum(-1).flip(-1)                               # bin j: devices with top >= j
        yi = bi[..., 1:].flip(-1).cumsum(-1).flip(-1)
        w = cn(self.gen_nd, (1 if self.paired else C, B, nbin), dev).expand(C, B, nbin)
        occ = (yr + w.real) ** 2 + (yi + w.imag) ** 2 >= DET_SNR
        return run_top(occ)

    def _beam(self, Hs, P):
        """max-min of |a^H hs_n|^2 / P_n over unit a: reweighted principal eigenvector, best of 6 rounds."""
        W = 1.0 / P.clamp_min(1e-30)
        W = W / W.amax(-1, keepdim=True)
        best, bval, w = None, None, torch.ones_like(W)
        for it in range(6):
            R = torch.einsum("cn,cmn,ckn->cmk", (w * W).to(Hs.dtype), Hs, Hs.conj())
            a = R[..., 0] if best is None else best.clone()
            a = a + 1e-6
            for _ in range(12):
                a = torch.einsum("cmk,ck->cm", R, a)
                a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-30)
            g = (torch.einsum("cm,cmn->cn", a.conj(), Hs).abs() ** 2) * W
            v = g.amin(-1)
            if best is None:
                best, bval = a, v
            else:
                up = v > bval
                best, bval = torch.where(up[:, None], a, best), torch.where(up, v, bval)
            w = (v[:, None] / g.clamp_min(1e-30)).clamp(max=1.0) * w + 1e-3
        return best

    # ---- one round ---------------------------------------------------------------------------------------------
    def round(self, l, a, b, mr, l0, qn, remote, temp, sape=None):
        """a [C, Hkv, G, T, N, dh], b [C, Hkv, G, T, N] (eq. (2) relative to mr), mr, l0, qn [C, Hkv, G, T], temp and
        sape (the APE factor S) [C] -> the received sums (A, B) relative to mr."""
        C, Hkv, G, T, N, dh = a.shape
        dev, nb = a.device, Hkv * G * T
        if self.static is None:  # per-question public statistics of the device caches (shared once after encoding)
            self.static = {"rmsv": [v.pow(2).mean((1, 2)).sqrt() for v in remote.V],     # v_rms of every head
                           "vinf_d": [v.abs().amax(1) for v in remote.V],      # [Hkv, dh], public bound per dimension
                           "rmax": [k.norm(dim=-1).amax(-1) for k in remote.K],
                           "lmax": math.log(max(e - s for s, e in remote.segs))}
        first = self.H is None
        if first or (l == 0 and any(f == "step" for f in self.fade)):
            Hn, Hsn = self._draw(N)
            if first:
                self.H, self.Hs = Hn, Hsn
            else:
                st = torch.tensor([f == "step" for f in self.fade], device=dev).view(-1, 1, 1)
                self.H, self.Hs = torch.where(st, Hn, self.H), torch.where(st, Hsn, self.Hs)
        per_blk = lambda x: x.view(1, Hkv, 1, 1).expand(C, Hkv, G, T).reshape(C, nb)
        rv = per_blk(self.static["rmsv"][l])                               # numerator scale per head (public)
        gam = dh ** self.gexp                                              # [C] denominator gain (eq. (19))
        unit = (dh + gam ** 2).double().view(-1, 1, 1)                     # block energy at unit mass
        A = a.reshape(C, nb, N, dh) / rv[..., None, None]
        Bv = b.reshape(C, nb, N)
        mr, l0, qn = mr.reshape(C, nb), l0.reshape(C, nb), qn.reshape(C, nb)
        sape = torch.ones(C, device=dev) if sape is None else sape.to(dev).float()
        # relevance level of eq. (9): the total device LSE whose part weighs as much as the server part in eq. (4),
        # S (log B_r + m_r) = log B_l + m_l; the context logits carry 1/T, so it is l0 / S, not l0
        lrel = l0 / sape.view(-1, 1)
        ln = torch.log(Bv.clamp_min(1e-38)) + mr[..., None]                # LSE l_n of every device (absolute)
        # first round of 1r (and 2r): each device's LSE relative to l0 as fp16
        lq = l0[..., None] + (ln - l0[..., None]).clamp(-6e4, 6e4).half().float()
        c2 = torch.logsumexp(lq, -1)
        pi2 = torch.softmax(lq, -1)
        bnd = qn * per_blk(self.static["rmax"][l]) / (math.sqrt(dh) * temp.view(-1, 1))  # norm bound on the logits
        st = self.state[l]
        has_pred = st is not None and T == 1                              # decoding round after the first round
        ref1 = torch.where(self.rel.view(-1, 1), lrel, l0)                # 1r, local: l0, or l0 / S with rel
        c1 = (ref1 + st[0]) if has_pred else c2                           # 1r: previous gap to the reference
        code = self.code.view(-1, 1)
        cpm = c2
        if bool((self.code == 3).any()):  # power-mean scale round (pm): u_n = exp(l_n - U) <= 1, one real per block
            U = bnd + self.static["lmax"]
            u = torch.exp((ln - U[..., None]).clamp(max=0.0))
            su = (1.0 / (2.0 * self.snr * self._gains_mass_unaware(N))).sqrt()
            us = u.sum(-1) + torch.randn(u.shape[:-1], generator=self.gen, device=dev) * su.view(-1, 1)
            cpm = U + torch.log(torch.maximum(us, su.view(-1, 1)))
        anon = (self.code == 7) | (self.code == 8)
        c7, ovf7, det = c2, torch.zeros(C, device=dev), torch.ones((C, N), dtype=torch.bool, device=dev)
        own7 = None                                                        # cons: offset each device codes at
        amp_dev = None                                                     # nd: received amplitude of each device
        if bool(anon.any()):  # anonymous scale exchange of 3a and 3s (Section III)
            if self._mub is None or self._mub[0] is not self.Hs:
                self._mub = (self.Hs, self._beam(self.Hs, torch.ones((C, N), device=dev)))
            a_mu = self._mub[1]
            e_mu = torch.einsum("cm,cmn->cn", a_mu.conj(), self.H)
            ed_mu = e_mu + cn(self.gen, e_mu.shape, dev) * self.se2.sqrt().view(-1, 1)   # estimate of this round
            pt = TB_TARGET / self.snr.view(-1, 1)
            rx_snr = self.snr.view(-1, 1) * e_mu.abs() ** 2 * torch.clamp(pt / ed_mu.abs().pow(2).clamp_min(1e-30), max=1.0)
            det = rx_snr >= DET_SNR                                            # [C, N] detected devices (eq. (12))
            # reference of eq. (10): the previous round's gap to the relevance level, never below the relevance level
            ref = torch.maximum(lrel + st[0], lrel) if has_pred else lrel
            edges = LEVEL_EDGES.to(dev)
            upper = torch.cat([edges[1:], torch.tensor([LEVEL_TOP], device=dev)])
            d = ln - ref[..., None]
            k = level_bins(d)                                                    # eq. (11)
            kseen = torch.where(det[:, None, :], k, torch.full_like(k, -2))
            top = kseen.amax(-1)
            above = top >= 64                                                    # needs the further exchange
            lseen = torch.where(det[:, None, :], ln, torch.full_like(ln, -1e30)).amax(-1)
            c_in = ref + upper[top.clamp(0, 63)]                                 # upper edge of the highest bin
            c_below = ref + edges[0]                                             # nobody in range: bottom edge
            # eq. (14): below the range the bottom edge is used when r = l*; when the device part was predicted to
            # count (r > l*), the further exchange fetches the largest detected LSE, as above the range. When no device
            # is detected at all, the code takes the bottom edge r - 12 without a further exchange, also for r > l*.
            # The further exchange is modeled by its outcome (the largest LSE of the detected devices); the moves of
            # the reference by 40 nats are not simulated
            lost = (top < 0) & (ref > lrel + 1e-4) & det.any(-1, keepdim=True)
            c7 = torch.where(above | lost, lseen, torch.where(top >= 0, c_in, c_below))
            ovf7 = (above | lost).any(-1).float()
            if self.nd_any and bool((self.nd & anon).any()):  # nd: per-bin detection of the offset code
                # every device reaches the server with its pre-equalized SNR, the phase error of its own estimate and
                # a residual phase per head; the flag bin is bin 64 of the same run
                rot = e_mu / torch.where(ed_mu.abs() > 1e-12, ed_mu, torch.full_like(ed_mu, 1e-12))
                amp_dev = rx_snr.clamp_min(0.0).sqrt() * torch.polar(torch.ones_like(rx_snr), torch.angle(rot))
                phr = torch.randn((1 if self.paired else C, k.shape[1], N), generator=self.gen_nd, device=dev)
                phr = phr.expand(C, -1, -1) * self.theta.view(-1, 1, 1)
                topn = self._run_read(amp_dev[:, None, :] * torch.polar(torch.ones_like(phr), phr), k.clamp(-1, 64), 65)
                above_n = topn >= 64
                lost_n = (topn < 0) & (ref > lrel + 1e-4) & det.any(-1, keepdim=True)
                c_n = torch.where(above_n | lost_n, lseen, torch.where(topn >= 0, ref + upper[topn.clamp(0, 63)], c_below))
                ndm = (self.nd & anon).view(-1, 1)
                self.diag["nd_up"] += ((c_n > c7 + 1e-6) & ndm).float().mean(-1)
                self.diag["nd_down"] += ((c_n < c7 - 1e-6) & ndm).float().mean(-1)
                c7 = torch.where(ndm, c_n, c7)
                above, lost = torch.where(ndm, above_n, above), torch.where(ndm, lost_n, lost)
                ovf7 = (above | lost).any(-1).float()
            # cons (Section III-B): the upper edge of the device's own bin, the bottom edge below the range, and its
            # own LSE above the range or in a head with a further exchange; never above the offset that the server
            # sets for a detected device, so the energy there bounds the energy at that offset
            own7 = torch.where(k >= 64, ln, torch.where(k < 0, ref[..., None] + edges[0],
                                                        ref[..., None] + upper[k.clamp(0, 63)]))
            own7 = torch.where((above | lost)[..., None], ln, own7)
        c = torch.where(code == 0, c2, torch.where(code == 1, c1, torch.where(code == 2, bnd, torch.where(
            code == 3, cpm, torch.where(code == 4, ref1, c7)))))              # 3a, 3s: offset of eq. (14)
        delta = (c - mr).clamp(-30.0, 80.0)
        s = torch.exp(-delta)                                              # units of mr -> units of the offset c
        Ap, Bp = A * s[..., None, None], Bv * s[..., None]
        two = (self.lev2 & (self.code == 1)) if has_pred else torch.zeros_like(self.lev2)  # overflow grid this round
        lev1 = two.view(-1, 1, 1) & (Bp > torch.exp(self.mu).view(-1, 1, 1))
        fl = torch.where(lev1, torch.exp(-self.kd).view(-1, 1, 1).expand_as(Bp), torch.ones_like(Bp))
        Eb = fl.double().pow(2) * (Ap.double().pow(2).sum(-1) + (gam.double() ** 2).view(-1, 1, 1) * Bp.double().pow(2))
        # block energy that the server assumes when it sets the common scaling
        ones = torch.ones((C, nb, N), device=dev, dtype=torch.float64)
        Ehb = torch.where(code.view(-1, 1, 1) == 4, torch.exp(2 * self.mu).double().view(-1, 1, 1) * ones, ones) * unit
        if has_pred:
            p1 = torch.exp(2 * self.mu).view(-1, 1, 1) * torch.maximum(st[1], self.pif.view(-1, 1, 1)).pow(2)
            Ehb = torch.where(code.view(-1, 1, 1) == 1, p1.double() * unit, Ehb)
        else:
            Ehb = torch.where(code.view(-1, 1, 1) == 1, Eb, Ehb)
        Ehb = torch.where((code.view(-1, 1, 1) == 0) | anon.view(-1, 1, 1), Eb, Ehb)
        Ehat = Ehb.sum(1)                                                  # [C, N]
        Dc = (torch.where(self.iqm, 65.0, 129.0) * nb * torch.where(two, 2.0, 1.0)).double()  # REs D of the round
        # beamforming, effective channels, scaling and per-device back-off
        abf = self._beam(self.Hs, torch.where(anon.view(-1, 1), torch.ones_like(Ehat), Ehat).float())
        e = torch.einsum("cm,cmn->cn", abf.conj(), self.H)                 # true effective channel
        ghat = (torch.einsum("cm,cmn->cn", abf.conj(), self.Hs).abs() ** 2).double()  # server's view
        ed = e + cn(self.gen, e.shape, dev) * self.se2.sqrt().view(-1, 1)  # device's estimate (eq. (6))
        if bool(anon.any()):  # 3a and 3s use the mass-unaware beam and channel estimate of their scale exchange
            e, ed = torch.where(anon.view(-1, 1), e_mu, e), torch.where(anon.view(-1, 1), ed_mu, ed)
        act = ghat >= self.gth.double().view(-1, 1)
        act = torch.where(act.any(-1, keepdim=True), act, torch.ones_like(act))
        eta = torch.where(act, Dc.view(-1, 1) * ghat / Ehat.clamp_min(1e-300), torch.full_like(ghat, float("inf")))
        eta = eta.amin(-1)                                                 # [C]
        if bool(anon.any()):  # scaling code (eq. (16)): lowest supportable scaling of the detected devices, 0.5 dB grid
            # (the grid is not clipped to the 160 bins from -40 to 40 dB; the per-bin reading below reads up to
            # ND_QMAX bins under the top bin)
            Ecode = Ehat
            if bool((self.cons & anon).any()):  # conservative energy at the own offsets (Eb is at the offset mr + delta)
                Eown = (Eb * torch.exp(2.0 * ((mr + delta)[..., None] - own7).double())).sum(1)
                Ecode = torch.where((self.cons & anon).view(-1, 1), Eown, Ehat)
            eta_n = Dc.view(-1, 1) * ed.abs().double() ** 2 / Ecode.clamp_min(1e-300)
            part = det & (ed.abs() ** 2 >= self.gth.view(-1, 1))
            part = torch.where(part.any(-1, keepdim=True), part, torch.where(det.any(-1, keepdim=True), det,
                                                                           torch.ones_like(det)))
            eta7 = torch.where(part, eta_n, torch.full_like(eta_n, float("inf"))).amin(-1)
            eta7 = scaling_grid(eta7)
            if amp_dev is not None:  # nd: the scaling code, each device on its own bin and every bin above it, read
                # from the top bin downward as the offset code; an empty run keeps the minimum without bin errors
                ndc = self.nd & anon
                tx = ed.abs() ** 2 >= self.gth.view(-1, 1)                          # devices that send a bin
                tx = torch.where(tx.any(-1, keepdim=True), tx, torch.ones_like(tx))
                qn = torch.floor(torch.log10(eta_n.clamp_min(1e-300)) / TB_ETA)      # [C, N] own bin
                qtop = torch.where(tx, qn, torch.full_like(qn, -1e9)).amax(-1, keepdim=True)
                rel = torch.where(tx, (qtop - qn).clamp(max=ND_QMAX - 1), torch.full_like(qn, -1.0)).long()
                nq = min(int(rel.max().item()) + 13, ND_QMAX)
                phq = torch.randn((1 if self.paired else C, N), generator=self.gen_nd, device=dev)
                phq = phq.expand(C, N) * self.theta.view(-1, 1)
                ampq = (amp_dev * torch.polar(torch.ones_like(phq), phq))[:, None, :]
                topq = self._run_read(ampq, rel[:, None, :], nq)[:, 0]               # bins below the top bin
                eta_nd = torch.where(topq >= 0, 10.0 ** ((qtop[:, 0] - topq.double()) * TB_ETA), eta7)
                self.diag["nd_eta_up"] += ((eta_nd > eta7 * (1 + 1e-9)) & ndc).float()
                self.diag["nd_eta_down"] += ((eta_nd < eta7 * (1 - 1e-9)) & ndc).float()
                self.diag["nd_eta_empty"] += ((topq < 0) & ndc).float()
                eta7 = torch.where(ndc, eta_nd, eta7)
            eta = torch.where(anon, eta7, eta)
        slack = Dc.view(-1, 1) * ed.abs().double() ** 2 / (eta.view(-1, 1) * Ehat.clamp_min(1e-300))  # >= ~1
        ratio = torch.where(Eb > 0, Ehb / Eb.clamp_min(1e-300), torch.ones_like(Eb))       # a silent block needs none
        kap = backoff(slack, ratio)                                        # [C, nb, N] (eq. (17))
        eps = e / torch.where(ed.abs() > 1e-12, ed, torch.full_like(ed, 1e-12))
        sig = (1.0 / (2.0 * self.snr.double() * eta)).sqrt().float()       # real noise std per entry, offset units
        # residual phase per device and block, or per RE (perre, I/Q only)
        R = 65 if self.perre else 1
        ph = torch.randn((C, nb, N, R), generator=self.gen, device=dev) * self.theta.view(-1, 1, 1, 1)
        if self.perre:
            ph = torch.where(self.perre_m.view(-1, 1, 1, 1), ph, ph[..., :1].expand_as(ph))
        z = (kap[..., None] * eps.view(C, 1, N, 1)) * torch.polar(torch.ones_like(ph), ph)  # [C, nb, N, R]
        zr, zi = z.real, z.imag

        def rx(Xa, Xb):  # eq. (20) on one resource grid: numerator [C, nb, N, dh], denominator [C, nb, N]
            ya = None
            if self.any_iq:  # two reals per RE: a numerator pair on I and Q, the denominator on I
                aI, aQ = Xa[..., 0::2], Xa[..., 1::2]
                rn, im = zr[..., :dh // 2], zi[..., :dh // 2]
                ya = torch.stack([(rn * aI - im * aQ).sum(2), (im * aI + rn * aQ).sum(2)], -1).reshape(C, nb, dh)
            if self.any_pam:  # one real per RE (the Q branch is discarded)
                yp = (zr[..., :1] * Xa).sum(2)
                ya = yp if ya is None else torch.where(self.iqm.view(-1, 1, 1), ya, yp)
            yb = (zr[..., -1] * Xb * gam.view(-1, 1, 1)).sum(2)
            ya = ya + torch.randn(ya.shape, generator=self.gen, device=dev) * sig.view(-1, 1, 1)
            yb = yb + torch.randn(yb.shape, generator=self.gen, device=dev) * sig.view(-1, 1)
            return ya, yb / gam.view(-1, 1)

        m0 = (~lev1).float()
        Ar, Br = rx(Ap * m0[..., None], Bp * m0)
        sigb = (sig / gam).view(-1, 1).expand(C, nb)
        if bool(lev1.any()):
            occ = lev1.any(-1)                                              # [C, nb] blocks with overflow traffic
            m1 = lev1.float() * fl
            y1a, y1b = rx(Ap * m1[..., None], Bp * m1)
            k = torch.exp(self.kd).view(-1, 1)
            Ar = Ar + torch.where(occ[..., None], y1a * k[..., None], torch.zeros_like(y1a))
            Br = Br + torch.where(occ, y1b * k, torch.zeros_like(y1b))
            sigb = torch.where(occ, sigb * torch.sqrt(1 + k ** 2), sigb)
        Br = torch.maximum(Br, sigb)                                       # eq. (21): floor at the noise std
        if bool((self.code == 8).any()):  # 3s: exact masked sum of common-grid values, a range per value dimension
            bits = self.bits.view(-1, 1, 1)
            vd = self.static["vinf_d"][l].view(1, Hkv, 1, 1, dh).expand(C, Hkv, G, T, dh).reshape(C, nb, 1, dh)
            ra = vd / rv.view(C, nb, 1, 1)                                          # numerator range (RMS units)
            da, db = 2 * ra / (2 ** bits[..., None] - 1), 1.0 / (2 ** bits - 1)     # grid steps
            # a device whose block does not fit the grid (it was not detected in the scale exchange) scales its
            # numerator and denominator down together, as the back-off of 3a, instead of clipping entries
            fit = torch.maximum(Bp, (Ap.abs() / ra).amax(-1))
            ks = (1.0 / fit.clamp_min(1e-30)).clamp(max=1.0)
            qa = (torch.round((Ap * ks[..., None]).clamp(-ra, ra) / da) * da).sum(2)
            qb = (torch.round((Bp * ks).clamp(0, 1) / db) * db).sum(-1)
            sa = self.code.view(-1, 1) == 8
            Ar = torch.where(sa[..., None], qa, Ar)
            Br = torch.where(sa, torch.maximum(qb, db.view(-1, 1) / 2), Br)
        # state of this layer for the next round: gap of the received total LSE of the last token to the reference
        # (eq. (10)) and, after the first round, the device shares of 1r
        if has_pred:
            rel = torch.where(anon.view(-1, 1), c + torch.log(Br) - lrel, c + torch.log(Br) - ref1)
            self.state[l] = (rel.view(C, Hkv * G, T)[..., -1], st[1])
        else:
            rel = torch.where(anon.view(-1, 1), c + torch.log(Br) - lrel, c2 - ref1)
            self.state[l] = (rel.view(C, Hkv * G, T)[..., -1], pi2.view(C, Hkv * G, T, N)[..., -1, :])
        # diagnostics: median denominator SNR, mass-weighted back-off rate, rounds with a further exchange (3a, 3s)
        # or blocks with overflow traffic (1r), mass-weighted undetected devices
        tot = (Bp * fl).sum(-1)
        self.diag["rounds"] += 1
        self.diag["snr_db"] += (20 * torch.log10((tot / sigb).clamp_min(1e-30))).median(-1).values
        share = Bv / Bv.sum(-1, keepdim=True).clamp_min(1e-38)
        self.diag["backoff"] += ((kap < 0.99).float() * share).sum(-1).mean(-1)
        self.diag["backoff9"] += ((kap < 0.9).float() * share).sum(-1).mean(-1)
        self.diag["lev1"] += torch.where(anon, ovf7, lev1.any(-1).float().mean(-1))
        self.diag["unseen"] += ((~det).float() * share.mean(1)).sum(-1)
        # back to the units of mr in fp64: when every device is undetected and the offset lies far above the true
        # largest logit, the noise-dominated sums times 1/s exceed the fp32 range; B is capped at 1e34 with A scaled
        # alike, so the ratio A / B is kept
        Bg = Br.double() / s.double()
        Ag = Ar.double() * rv[..., None].double() / s[..., None].double()
        f = torch.where(Bg > 1e34, 1e34 / Bg, torch.ones_like(Bg))
        Ag, Bg = (Ag * f[..., None]).clamp(-3e38, 3e38).float(), (Bg * f).float()
        return Ag.view(C, Hkv, G, T, dh), Bg.view(C, Hkv, G, T)

    def _gains_mass_unaware(self, N):
        """Smallest server-side effective gain under a mass-unaware beamformer (pm scale round); it depends only on
        the channel estimate, so it is cached until the channel is redrawn."""
        if self._mug is None or self._mug[0] is not self.Hs:
            abf = self._beam(self.Hs, torch.ones((len(self.cfgs), N), device=self.dev))
            g = (torch.einsum("cm,cmn->cn", abf.conj(), self.Hs).abs() ** 2).amin(-1).clamp_min(1e-30)
            self._mug = (self.Hs, g)
        return self._mug[1]

    def report(self):
        n = self.diag["rounds"].clamp_min(1)
        return {k: (self.diag[k] / n).tolist() for k in ("snr_db", "backoff", "backoff9", "lev1", "unseen") + self.nd_keys}

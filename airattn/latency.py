# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Per-token latency of AirAttn (eq. (26)) and of digital secure aggregation (SA, eq. (27)), Section V-A.

OFDM with 30 kHz subcarriers (51 resource blocks at 20 MHz, 273 at 100 MHz), beta = 4 bits per downlink RE, 8-bit
queries with a 16-bit scale and a 16-bit reference per head, Lp = 4 pilots per round, tau0 = 0.1 ms per uplink
exchange (Section VI-A). The pilots are counted with the sum exchange, which gives the same total as eq. (26).

SA shares the anonymous scale exchange and uploads its masked blocks with b + ceil(log2 N) bits per entry to a
four-antenna server; it takes the faster of the orthogonal upload and every grouped zero-forcing upload of K devices
with s in {1, 2} streams per device (two device antennas), averaged over Rayleigh channel draws at 20 dB.
"""
import functools
import math

import numpy as np

L, H, DH = 28, 28, 128          # Qwen2.5-7B: layers, query heads, head dimension
QBITS, DL_SE = 8, 4.0           # 8-bit query on the downlink, beta = 4 bits per RE
SE_MAX = 7.41                   # NR 256QAM, highest MCS (bits per RE), cap of the spectral efficiency xi_n
T_SYM = 35.714e-6               # OFDM symbol at 30 kHz subcarrier spacing, normal cyclic prefix
SUBC = {20: 612, 100: 3276}     # subcarriers of 51 and 273 resource blocks
LP = 4                          # downlink pilots per round
RBITS = 32                      # 16-bit reference and 16-bit query scale of every head on the downlink
TAU0 = 1e-4                     # overhead of one uplink exchange (s)
MD = 2                          # device antennas of the SA upload
NDRAW = {4: 4000, 8: 4000, 16: 2000}   # channel draws of the zero-forcing upload per server antenna count


def re_rate(bw):
    """REs per second R at bandwidth bw (MHz)."""
    return SUBC[bw] / T_SYM


def airattn_layer(bw, tau0, frac, T=1, rbits=RBITS):
    """Seconds per layer of AirAttn for T query tokens (eq. (26) divided by L): downlink of the queries and references,
    scale exchange (64 level bins and a flag bin per head, 160 scaling bins), tau0, downlink of the offsets and the
    scaling, sum exchange (d_h / 2 + 1 = 65 REs per head) with the pilots, tau0, and the further exchange in the
    fraction `frac` (p_o) of the rounds. It does not depend on the number of devices."""
    r = re_rate(bw)
    t_dl = T * H * (DH * QBITS + rbits) / DL_SE / r
    air = (T * H * 65 + LP) / r
    scale_dn = (T * H * 16 + 32) / DL_SE / r
    tb = (T * H * 65 + 160) / r
    return t_dl + tb + tau0 + scale_dn + air + tau0 + frac * (tau0 + tb)


def airattn_token(bw, frac, tau0=TAU0, T=1):
    """Per-token latency T_A of eq. (26) in seconds."""
    return L * airattn_layer(bw, tau0, frac, T=T)


def airattn_res_per_token(bw, frac):
    """REs per token of AirAttn (uplink and downlink), i.e. the latency without the per-exchange overhead."""
    return airattn_token(bw, frac, tau0=0.0) * re_rate(bw)


def se_draws(N, snr_db, M, n, seed, md=1):
    """[n, N] spectral efficiency of the orthogonal upload of every device to an M-antenna server."""
    rho = 10.0 ** (snr_db / 10.0)
    if md == 1:
        g = np.random.default_rng(seed).gamma(M, 1.0, size=(n, N))     # |h|^2 after combining over M antennas
        return np.minimum(np.log2(1.0 + rho * g), SE_MAX)
    # md device antennas: eigen-beamforming with min(md, M) streams, equal power, each stream capped at SE_MAX
    rng = np.random.default_rng(seed)
    Hm = (rng.standard_normal((n, N, M, md)) + 1j * rng.standard_normal((n, N, M, md))) / np.sqrt(2.0)
    lam = np.linalg.eigvalsh(np.conj(np.swapaxes(Hm, -1, -2)) @ Hm)               # [n, N, md]
    return np.minimum(np.log2(1.0 + rho / md * lam), SE_MAX).sum(-1)


def zf_se(K, s, M, snr_db, n, seed):
    """[n, K] spectral efficiency (bits per RE, all streams of a device) under zero-forcing of a group of K devices:
    every device sends s streams on its top s right singular vectors with power rho / s per stream, and the SINR of
    stream k is (rho / s) / [(G^H G)^{-1}]_kk with G the effective M x Ks channel of the group."""
    rho = 10.0 ** (snr_db / 10.0)
    rng = np.random.default_rng(seed)
    Hc = (rng.standard_normal((n, K, M, MD)) + 1j * rng.standard_normal((n, K, M, MD))) / np.sqrt(2.0)
    _, _, Vh = np.linalg.svd(Hc)                                  # Vh [n, K, MD, MD], rows = right singular vectors
    W = np.conj(np.swapaxes(Vh[:, :, :s, :], -1, -2))             # [n, K, MD, s]
    G = np.einsum("nkmd,nkds->nmks", Hc, W).reshape(n, M, K * s)  # effective channel of the group's streams
    Gi = np.linalg.inv(np.conj(np.swapaxes(G, -1, -2)) @ G)
    d = np.real(np.diagonal(Gi, axis1=-2, axis2=-1))              # [n, K s]
    se = np.minimum(np.log2(1.0 + (rho / s) / d), SE_MAX)
    return se.reshape(n, K, s).sum(-1)


@functools.lru_cache(maxsize=None)
def up_zf(N, bw, bits_dev, M, s, K, snr_db=20.0, n=None, seed=20261111):
    """Seconds per layer of the grouped zero-forcing upload of N devices with bits_dev bits per device and layer: the
    devices form ceil(N / K) groups (the last one holds the remainder), and a group lasts as long as its slowest device
    (eq. (27))."""
    n = n or NDRAW[M]
    r = re_rate(bw)
    G = math.ceil(N / K)
    last = N - (G - 1) * K
    t = 0.0
    for size, mult in ((K, G - 1), (last, 1)):
        if mult == 0 or size == 0:
            continue
        se = zf_se(size, s, M, snr_db, n, seed + 1000 * M + 100 * s + size)
        t += mult * (bits_dev / se).max(-1).mean()
    return t / r


@functools.lru_cache(maxsize=None)
def up_orth(N, bw, bits_dev, M, snr_db=20.0, n=10000, seed=20261103):
    """Seconds per layer of the orthogonal upload: the sum of the device times."""
    se = se_draws(N, snr_db, M, n, seed, MD)
    return (bits_dev / se).sum(-1).mean() / re_rate(bw)


def sa_bits(N, b, T=1):
    """Bits per device and layer of SA: b bits plus ceil(log2 N) overflow bits for every entry of every block."""
    return T * H * (DH + 1) * (b + math.ceil(math.log2(max(N, 2))))


def sa_rest(N, bw, tau0, o, rbits=RBITS, T=1):
    """Every term of the SA latency per layer except the upload of the masked blocks: downlink of the queries, the
    shared scale exchange, the downlink of the offsets and the scaling, two overheads and the further exchange in the
    fraction o of the rounds (no pilots, which favors SA)."""
    r = re_rate(bw)
    t_dl = T * H * (DH * QBITS + rbits) / DL_SE / r
    tb = (T * H * 65 + 160) / r
    scale_dn = (T * H * 16 + 32) / DL_SE / r
    return t_dl + tb + tau0 + scale_dn + tau0 + o * (tau0 + tb)


def sa_token(N, bw, b, o, tau0=TAU0, T=1, M=4):
    """Per-token latency of SA (eq. (26) with t_u replaced by eq. (27)) in seconds and the chosen upload: the faster of
    the orthogonal upload and every grouped zero-forcing upload with s in {1, 2} streams and K <= M / s devices per
    group."""
    bits = sa_bits(N, b, T)
    rest = sa_rest(N, bw, tau0, o, RBITS, T)
    cand = {"orth": up_orth(N, bw, bits, M)}
    for s in (1, 2):
        for K in range(1, M // s + 1):
            if K > N:
                break
            cand[f"zf_s{s}_K{K}"] = up_zf(N, bw, bits, M, s, K)
    out = {k: L * (rest + v) for k, v in cand.items()}
    best = min(out, key=out.get)
    return out[best], best


def sa_res_per_token(N, b, o, bw=100):
    """REs per token of SA: its latency without the per-exchange overhead times the REs per second."""
    return sa_token(N, bw, b, o, tau0=0.0)[0] * re_rate(bw)

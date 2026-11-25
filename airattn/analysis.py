# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Closed-form quantities of Sections III and IV: bin-error probabilities (eq. (18)), the error factor of the
denominator gain (eq. (23)), the bounds of Proposition 1, and the undetected probability (eq. (25))."""
import math

DET = 3.0        # detection threshold vartheta (eq. (12))
GAMMA = 10.0     # pre-equalized received SNR Gamma of a bin (eq. (11))
RHO = 100.0      # default SNR rho, 20 dB


def p_undetected(md, rho=RHO, det=DET):
    """eq. (25): probability that a device with md antennas and maximum-ratio transmission is undetected,
    P(rho |e_n|^2 < vartheta) with |e_n|^2 ~ Gamma(md, 1)."""
    x = det / rho
    return 1 - math.exp(-x) * sum(x ** k / math.factorial(k) for k in range(md))


def p_any_undetected(md, N, rho=RHO):
    """Probability that at least one of N devices is undetected, 1 - (1 - p_u)^N."""
    return 1 - (1 - p_undetected(md, rho)) ** N


def p_false_alarm(det=DET):
    """eq. (18): an empty bin reads as occupied, P(rho |y_k|^2 >= vartheta) = e^-vartheta."""
    return math.exp(-det)


def p_miss(gamma=GAMMA, det=DET):
    """eq. (18): a bin that one device holds alone at the received SNR Gamma reads as empty,
    1 - Q_1(sqrt(2 Gamma), sqrt(2 vartheta)) = P(X < 2 vartheta) with X noncentral chi-squared, 2 degrees of freedom,
    noncentrality 2 Gamma."""
    from scipy.stats import ncx2
    return float(ncx2.cdf(2 * det, 2, 2 * gamma))


def p_weak_detected(md, rho=RHO, det=DET, gamma=GAMMA):
    """Share of devices that are detected but cannot pre-equalize their bins to Gamma, vartheta <= rho |e_n|^2 < Gamma
    (Section III-C)."""
    return p_undetected(md, rho, gamma) - p_undetected(md, rho, det)


def error_factor(u, dh=128):
    """eq. (23): epsilon(u) = (1 + u)(d_h + 1/u), u = gamma^2 v_rms^2 / ||o_n||^2."""
    return (1 + u) * (dh + 1 / u)


def gain_excess_db(x, gamma, dh=128):
    """Excess of eq. (23) over its minimum (sqrt(d_h) + 1)^2 for the gain gamma at ||o_n|| / v_rms = x, in dB."""
    return 10 * math.log10(error_factor(gamma ** 2 / x ** 2, dh) / error_factor(dh ** -0.5, dh))


def prop1_ratio_bound(kappa):
    """Proposition 1(b): (sqrt(kappa) - 1) / (sqrt(kappa) + 1)."""
    return (math.sqrt(kappa) - 1) / (math.sqrt(kappa) + 1)


def prop1_weight_bound(S, log_g):
    """Proposition 1(c): S max |log g_n| / 4."""
    return S * abs(log_g) / 4


def lambda_bound(N, S, nat=12.0):
    """Merge weight of devices that all lie more than `nat` nats below the relevance level, at most N^S e^(-nat S)
    (Section III-A)."""
    return N ** S * math.exp(-nat * S)

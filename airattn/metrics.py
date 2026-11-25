# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Answer F1 and EM with the HotpotQA normalization (Section VI-A); yes / no / noanswer must match exactly."""
import collections
import re
import string

_PUNCT = set(string.punctuation)


def normalize(s):
    s = "".join(ch for ch in s.lower() if ch not in _PUNCT)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def clean(pred):
    """First line of a reply without a leading "Answer:"."""
    pred = pred.strip().split("\n")[0].strip()
    return re.sub(r"^answer\s*:\s*", "", pred, flags=re.I).strip()


def f1_one(pred, gold):
    p, g = normalize(pred), normalize(gold)
    if (p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer")) and p != g:
        return 0.0
    pt, gt = p.split(), g.split()
    common = collections.Counter(pt) & collections.Counter(gt)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    pr, rc = ns / len(pt), ns / len(gt)
    return 2 * pr * rc / (pr + rc)


def score(pred, answers):
    """(token F1, exact match) of a reply against the gold answers (best over the answers)."""
    pred = clean(pred)
    return (max(f1_one(pred, a) for a in answers),
            max(float(normalize(pred) == normalize(a)) for a in answers))

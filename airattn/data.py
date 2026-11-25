# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Question splits, passage-to-device assignment and prompts (Section VI-A).

The usable dev questions of each dataset (10 passages for HotpotQA and 2WikiMultihopQA, 20 for MuSiQue, at least two
gold passages) are put in one fixed random order. Positions [0, 100) are the calibration questions, [800, 1100) the
test questions of the paper, and [1100, ...) the pool of the LoRA training questions.
"""
import json
import random
from pathlib import Path

SEED = 20261103
NPARA = {"hotpotqa": 10, "2wiki": 10, "musique": 20}
DATASETS = ("hotpotqa", "2wiki", "musique")

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
HEAD = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
FOOT = "<|im_end|>\n<|im_start|>assistant\n"
INSTR = "Answer the question based on the given passages. Only give me the answer and do not output any other words."
ONLY = "Only give me the answer and do not output any other words."
SHORT = ("with a short phrase of a few words, or with yes or no. If they do not contain the answer, give your best "
         f"guess. {ONLY}")
GUESS = ("Answer the question based on the given passages. If they do not contain the answer, give your best guess. "
         f"{ONLY}")


def ordered(data_dir, dataset):
    """The usable dev questions of `dataset` in the fixed random order of the paper."""
    rows = [json.loads(s) for s in open(Path(data_dir) / f"{dataset}_dev.jsonl", encoding="utf-8")]
    rows = [r for r in rows if len(r["paragraphs"]) == NPARA[dataset] and sum(p["gold"] for p in r["paragraphs"]) >= 2]
    idx = list(range(len(rows)))
    random.Random(f"{SEED}-{dataset}").shuffle(idx)
    return [rows[i] for i in idx]


def calibration(data_dir, dataset, n=100):
    """The calibration questions: positions [0, n) of the fixed order."""
    return ordered(data_dir, dataset)[:n]


def test_questions(data_dir, dataset, lo=800, hi=1100):
    """The test questions of the paper: positions [800, 1100) of the fixed order."""
    return ordered(data_dir, dataset)[lo:hi]


def load_pool(data_dir, dataset):
    """Non-gold passages of the questions from position 400 on (padding when N exceeds the passages of a question)."""
    rows = ordered(data_dir, dataset)
    return [dict(p, gold=False) for r in rows[400:] for p in r["paragraphs"] if not p["gold"]]


def pad(row, pool, total):
    """Append non-gold passages of other questions (fixed seed per question) up to `total` passages."""
    k = total - len(row["paragraphs"])
    if k <= 0:
        return row
    rng = random.Random(f"{SEED}-{row['id']}-pad")
    titles = {p["title"] for p in row["paragraphs"]}
    extra = []
    while len(extra) < k:
        p = pool[rng.randrange(len(pool))]
        if p["title"] not in titles:
            titles.add(p["title"])
            extra.append(p)
    return dict(row, paragraphs=row["paragraphs"] + extra)


def assign(row, N):
    """Passage indices per device: gold passages on distinct devices (round robin when there are more gold passages
    than devices), the rest fill the devices to equal size; the order within a device is random."""
    rng = random.Random(f"{SEED}-{row['id']}-{N}")
    paras = row["paragraphs"]
    assert len(paras) % N == 0
    gold = [i for i, p in enumerate(paras) if p["gold"]]
    other = [i for i, p in enumerate(paras) if not p["gold"]]
    rng.shuffle(gold)
    rng.shuffle(other)
    order = list(range(N))
    rng.shuffle(order)
    dev = [[] for _ in range(N)]
    for j, gi in enumerate(gold):
        dev[order[j % N]].append(gi)
    for oi in other:
        dev[min(range(N), key=lambda d: (len(dev[d]), order.index(d)))].append(oi)
    for d in dev:
        rng.shuffle(d)
    return dev


def passage(p):
    return f"Title: {p['title']}\n{p['text']}\n\n"


def blocks(row, dev):
    """The context D_n of every device: its passages in order."""
    return ["".join(passage(row["paragraphs"][i]) for i in d) for d in dev]


def segments(row, dev):
    """Prefix P (instruction and question, shared by the server and every device), the device contexts, and the
    server suffix S (Section II-A)."""
    q = row["question"]
    pre = HEAD + f"{INSTR}\n\n" + f"Question: {q}\n\n" + "The following are given passages.\n\n"
    suf = f"{INSTR}\n\nQuestion: {q}\n" + "Answer:" + FOOT
    return pre, blocks(row, dev), suf


def local_answer(row, block):
    """Answer fusion, device prompt with an "unknown" exit."""
    return (HEAD + "Answer the question based on the given passages. If the passages do not contain enough "
            f"information to answer it, reply with: unknown. {ONLY}\n\nThe following are given passages.\n\n"
            f"{block}Question: {row['question']}\nAnswer:" + FOOT)


def local_guess(row, block):
    """Answer fusion, device prompt that asks for a best guess instead."""
    return (HEAD + f"{GUESS}\n\nThe following are given passages.\n\n{block}Question: {row['question']}\nAnswer:"
            + FOOT)


def fuse(row, replies, short=False):
    """Answer fusion, server prompt over the device replies; short asks for a short answer and a best guess."""
    q = row["question"]
    intro = ("Several devices each read their own private passages and replied to the question below. "
             "A reply of \"unknown\" means that the passages of that device did not contain the answer.\n\n")
    body = "".join(f"Device {i + 1}: {r}\n" for i, r in enumerate(replies))
    tail = ("\nBased on these replies, answer the question " + SHORT) if short else \
        ("\nBased on these replies, answer the question. " + ONLY)
    return HEAD + intro + body + tail + f"\n\nQuestion: {q}\n" + "Answer:" + FOOT


def refused(t):
    """A device reply that declines to answer."""
    x = t.strip().lower().strip(".")
    return x == "" or x == "unknown" or x.startswith("unknown")

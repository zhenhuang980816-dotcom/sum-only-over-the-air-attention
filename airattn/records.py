# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Reading run records and calibration attention statistics.

A run directory holds shard<i>.jsonl files with one record per question (scripts/run_experiment.py,
scripts/run_supplementary.py). A question that appears in several shards keeps the record of the last shard in sorted
file order and the position of its first appearance; the bootstrap of stats.py resamples by position, so this order is
part of the result. paper_results/ stores the records of every run in this order as records.jsonl.gz.

Attention statistics (scripts/collect_attention_stats.py) are stored as .npz files with the per-round arrays of all
questions concatenated along the first axis and `rounds` giving the rounds of every question.
"""
import gzip
import json
from pathlib import Path

import numpy as np

ROUND_KEYS = ("l0", "qn", "ln", "on")        # [R, L, H] or [R, L, H, N] per question, concatenated over questions
QUESTION_KEYS = ("rmsv", "rmax")             # [L, Hkv] per question


def load_shards(run_dir):
    recs = {}
    for f in sorted(Path(run_dir).glob("shard*.jsonl")):
        for s in open(f, encoding="utf-8"):
            r = json.loads(s)
            recs[r["id"]] = r
    return list(recs.values())


def load_records(path):
    """Records of a run: path/records.jsonl.gz (paper_results), a .jsonl.gz file, or a run directory of shards."""
    path = Path(path)
    gz = path if path.suffix == ".gz" else path / "records.jsonl.gz"
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            return [json.loads(s) for s in f]
    return load_shards(path)


def write_records(path, recs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as g:
        for r in recs:
            g.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))


def save_attention_stats(path, recs):
    """recs: per question a dict with the fp16 tensors (or arrays) of ROUND_KEYS and QUESTION_KEYS that it holds, and
    "id", "dataset", "gold_dev" (devices that hold evidence) and "seglen" (context tokens of every device)."""
    import torch
    arr = lambda x: x.numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    N = len(recs[0]["seglen"])
    out = {"rounds": np.array([arr(r["ln"]).shape[0] for r in recs], dtype=np.int64),
           "ids": np.array([r["id"] for r in recs]), "dataset": np.array([r["dataset"] for r in recs]),
           "seglen": np.array([r["seglen"] for r in recs], dtype=np.int64),
           "gold": np.array([[n in r["gold_dev"] for n in range(N)] for r in recs], dtype=bool)}
    for k in ROUND_KEYS:
        if k in recs[0]:
            out[k] = np.concatenate([arr(r[k]) for r in recs]).astype(np.float16)
    for k in QUESTION_KEYS:
        if k in recs[0]:
            out[k] = np.stack([arr(r[k]) for r in recs]).astype(np.float16)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)


def load_attention_stats(paths):
    """Per question a dict of fp16 torch tensors (the arrays that the files hold), "gold_dev", "seglen", "id" and
    "dataset", in file order and question order."""
    import torch
    out = []
    for p in ([paths] if isinstance(paths, (str, Path)) else paths):
        z = np.load(p, allow_pickle=False)
        rounds = z["rounds"]
        starts = np.concatenate([[0], np.cumsum(rounds)])
        have_r = [k for k in ROUND_KEYS if k in z.files]
        have_q = [k for k in QUESTION_KEYS if k in z.files]
        data = {k: z[k] for k in have_r + have_q}
        for i in range(len(rounds)):
            r = {k: torch.from_numpy(np.ascontiguousarray(data[k][starts[i]:starts[i + 1]])) for k in have_r}
            r.update({k: torch.from_numpy(np.ascontiguousarray(data[k][i])) for k in have_q})
            r["gold_dev"] = [int(n) for n in np.flatnonzero(z["gold"][i])]
            r["seglen"] = [int(x) for x in z["seglen"][i]]
            r["id"], r["dataset"] = str(z["ids"][i]), str(z["dataset"][i])
            out.append(r)
    return out

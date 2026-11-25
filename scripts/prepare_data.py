# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Converts the three multi-hop QA dev sets (run/01_data.sh downloads them) into one JSONL schema:
{"id", "dataset", "question", "answers", "type", "paragraphs": [{"title", "text", "gold"}]}.

  python scripts/prepare_data.py data/raw data
"""
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq


def from_parquet(path, dataset, join):
    t = pq.read_table(path).to_pylist()
    for r in t:
        gold = set(r["supporting_facts"]["title"])
        paras = [{"title": ti, "text": join(ss).strip(), "gold": ti in gold}
                 for ti, ss in zip(r["context"]["title"], r["context"]["sentences"])]
        yield {"id": r["id"], "dataset": dataset, "question": r["question"].strip(), "answers": [r["answer"].strip()],
               "type": r["type"], "paragraphs": paras}


def from_musique(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            paras = [{"title": p["title"], "text": p["paragraph_text"].strip(), "gold": bool(p["is_supporting"])}
                     for p in r["paragraphs"]]
            yield {"id": r["id"], "dataset": "musique", "question": r["question"].strip(),
                   "answers": [r["answer"].strip()] + [a.strip() for a in r.get("answer_aliases", [])],
                   "type": r["id"].split("__")[0], "paragraphs": paras}


def main(raw, out):
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = {"hotpotqa": from_parquet(raw / "hotpot_distractor_validation.parquet", "hotpotqa", "".join),
            "2wiki": from_parquet(raw / "2wiki_validation.parquet", "2wiki", " ".join),
            "musique": from_musique(raw / "musique_ans_v1.0_dev.jsonl")}
    for name, rows in jobs.items():
        n = 0
        with open(out / f"{name}_dev.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
        print(name, n)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Table I: identification of an evidence-holding device by a server that sees per-device statistics, from the
calibration attention statistics with five and ten devices (scripts/collect_attention_stats.py).

  python scripts/identification_attack.py paper_results/attention_stats/n5.npz paper_results/attention_stats/n10.npz
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airattn.calibration import identification  # noqa: E402
from airattn.records import load_attention_stats  # noqa: E402


def main():
    for p in sys.argv[1:]:
        r = identification(load_attention_stats(p))
        print(f"{p}: N = {r['N']}, {r['questions']} questions")
        print(f"  per-device, all heads:     top-1 {r['top1_all']:.1f}%, AUC {r['auc_all']:.3f}")
        print(f"  per-device, 16 best heads: top-1 {r['top1_best16']:.1f}%, AUC {r['auc_best16']:.3f} on the "
              f"{r['heldout']} held-out questions (chance {r['chance_heldout']:.1f}%, evidence on "
              f"{r['evidence_devices_heldout'][0]} to {r['evidence_devices_heldout'][1]} devices)")
        print(f"  sums only (AirAttn):       top-1 {r['chance']:.1f}% (chance level of Theorem 1(b)), AUC 0.500")


if __name__ == "__main__":
    main()

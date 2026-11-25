# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""AirAttn: block-encoded edge LLM inference over private device contexts with sum-only over-the-air attention.

Modules
  model          Qwen2 decoder with a server KV cache and device-held KV caches (Section II)
  engine         block encoding on the devices and server decoding with remote attention (Section II-A, II-B)
  aggregation    exact, digital and over-the-air aggregation of the device statistics (eqs. (3) and (4))
  over_the_air   anonymous scale exchange and over-the-air sum over the fading channel (Sections III and IV)
  coherence      the same with one channel per coherence patch (Table IV, last row)
  data           question splits, passage-to-device assignment and prompts (Section VI-A)
  metrics        answer F1 and EM
  latency        per-token latency of AirAttn and of secure aggregation (eqs. (26) and (27))
  calibration    calibration attention statistics: identification attack, scale and gain statistics
  stats          macro F1 and paired bootstrap intervals
  records        reading run records and attention statistics
"""

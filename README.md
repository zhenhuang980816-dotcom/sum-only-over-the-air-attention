# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference

**Author:** Huang Zhen | **Last modified:** 2026-11-25

This repository contains the code, the result records and the scripts that reproduce every number, table and result figure of the paper. In AirAttn, an edge server runs Qwen2.5-7B-Instruct and answers questions with evidence from private contexts on N devices. Every device encodes its own context into a key-value (KV) cache that stays on the device (block encoding), and for every layer of every generated token the devices return only the numerator and the denominator of their local softmax. The multiple-access channel sums these statistics, so that the server learns only the two cross-device sums. AirAttn consists of three parts, each building on the previous one:

| Part | Paper | Code |
| --- | --- | --- |
| Anonymous scale exchange: thermometer codes over level bins give the common offset of every head and a power scaling of the layer that every detected device supports | Section III, eqs. (9) to (18) | `airattn/over_the_air.py` (`AirSim.round`, `level_bins`, `run_top`, `scaling_grid`, `backoff`) |
| Over-the-air sum: normalization, I/Q packing of a head into one coherence patch, maximum-ratio precoding at the devices, single-antenna reception | Section IV, eqs. (19) to (25), Proposition 1 | `airattn/over_the_air.py`, `airattn/coherence.py`, `airattn/analysis.py` |
| Per-token schedule: both exchanges of every layer on resources shared by all devices, per-token latency | Section V-A, eqs. (26) and (27) | `airattn/latency.py` |

Block encoding, the layer-wise statistics and the merge of eq. (4) are in `airattn/model.py` (own Qwen2 forward with the server KV cache and the device caches), `airattn/engine.py` and `airattn/aggregation.py`. The runs decode real answers with Qwen2.5-7B-Instruct (and Qwen2.5-3B-Instruct in Section VI-C) while the channel, the estimation errors, the residual phases and the noise are simulated for every layer of every token.

## Contents

| Path | Content |
| --- | --- |
| `airattn/model.py` | Qwen2 decoder with a server KV cache and device-held KV caches; per-device numerators and denominators (eq. (2)), the merge of eq. (4), the 8-bit downlink query |
| `airattn/engine.py` | Block encoding on the devices (Section II-A), server decoding with one trajectory per aggregation configuration, plain greedy generation |
| `airattn/aggregation.py` | Exact aggregation, the over-the-air schemes, the closed book (no device cache) |
| `airattn/over_the_air.py` | Channel model (Section II-C), anonymous scale exchange (Section III), over-the-air sum (Section IV), secure aggregation with the same scale exchange, the scale-acquisition baselines 1R, Bound, PM and Local |
| `airattn/coherence.py` | The same with one channel per coherence patch (Table IV, last row) |
| `airattn/latency.py` | Per-token latency of AirAttn (eq. (26)) and of secure aggregation with orthogonal and zero-forcing uploads (eq. (27)) |
| `airattn/analysis.py` | Closed forms: bin-error probabilities (eq. (18)), error factor (eq. (23)), Proposition 1, undetected probability (eq. (25)) |
| `airattn/calibration.py` | Calibration statistics: identification attack (Table I), scale statistics (Sections III-A and VI-D), gain statistics (Section IV-B), Fig. 5(b) analysis |
| `airattn/data.py`, `airattn/metrics.py`, `airattn/stats.py`, `airattn/records.py` | Question splits, passage assignment and prompts; answer F1; macro F1 and bootstrap intervals; record files |
| `scripts/` | `prepare_data.py`, `run_experiment.py` (all runs of Tables II to V and Figs. 3 to 5), `run_supplementary.py` (coherence patches, answer fusion, Qwen2.5-3B), `collect_attention_stats.py`, `identification_attack.py`, `finetune_lora.py` |
| `run/` | The commands of every experiment, numbered in the order in which they run |
| `paper_tools/` | `paper_numbers.py` (every number of the paper with its location, and the rows of Tables I to V), `figures.py` (Figs. 3 to 5), `paper_common.py`, `paper_style.py` |
| `paper_results/` | The records of every run that the paper uses (see `paper_results/README.md`) |
| `tests/` | Unit tests on the CPU without model weights |

## Installation

The runs of the paper used Python 3.10 on 32 GB NVIDIA V100 GPUs with the PyTorch build 2.4.0a0 of the NVIDIA NGC PyTorch container 24.06 (`torch==2.4.0` is the closest public release), transformers 4.46.3, tokenizers 0.20.3 and safetensors 0.4.5.

```bash
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121   # the wheel of your CUDA version
pip install -r requirements.txt
```

The model weights, the datasets and the LoRA adapter are not part of this repository. `run/01_setup.sh` downloads the three dev sets from the Hugging Face Hub, checks their SHA-256, converts them with `scripts/prepare_data.py` (the converted files are checked against the SHA-256 of the files behind the paper) and downloads the models:

| File | Source | SHA-256 |
| --- | --- | --- |
| `hotpot_distractor_validation.parquet` | [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa), `distractor/validation-00000-of-00001.parquet` | `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6` |
| `2wiki_validation.parquet` | [framolfese/2WikiMultihopQA](https://huggingface.co/datasets/framolfese/2WikiMultihopQA), `data/validation-00000-of-00001.parquet` | `408e2dbb28edc6c8b9ca3ba0c94d4fc7bf17ffb923766593a3a7f546ab4cba59` |
| `musique_ans_v1.0_dev.jsonl` | [bdsaglam/musique](https://huggingface.co/datasets/bdsaglam/musique) | `15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b` |

Models: [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) and [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) into `weights/`. The LoRA adapter of Section VI-F is trained by `run/03_lora.sh`.

## Reproducing the numbers, tables and figures

`paper_tools/` needs NumPy, SciPy, Matplotlib and PyTorch (CPU) and runs in a few minutes on a CPU:

```bash
bash run/paper.sh            # paper_tools/out/numbers.txt, numbers.json, tables.tex; Figs. 3 to 5 in paper_tools/figures/
```

`paper_numbers.py` prints every number of the paper with a label, its location and its kind (measured result, closed form, selection, or a statement of the text with the values behind it), and writes the rows of Tables I to V as LaTeX. `figures.py` writes the six panels `latency_a`, `latency_b` (Fig. 3), `antenna_a`, `antenna_b` (Fig. 4), `robust_a`, `robust_b` (Fig. 5) as PDF and 600-dpi EPS. The figures of the paper were drawn with Matplotlib 3.10.9 and Times New Roman; with another font or version, the plotted data are the same and the rendering differs slightly. With `RESULTS=runs bash run/paper.sh`, both scripts read the runs of the steps below instead of `paper_results/`.

| Paper item | Computed by | From `paper_results/` |
| --- | --- | --- |
| Table I, footnote 1, Section VI-B | `airattn/calibration.py` `identification` (also `scripts/identification_attack.py`) | `attention_stats/n5.npz`, `attention_stats/n10.npz` |
| Table II (F1, loss, b\*, latency) and the numbers of the abstract, Section VI-C and the conclusion | `paper_common.summary`, `sa_latency` | `secure_aggregation_n{2,5,10,20,50}`, `airattn_n{N}_draw{1,2,3}`, `secure_aggregation_n50_low_bits` |
| Table II, per-bin column; Section VI-C (9.7% and 1.1%) | `paper_common.nd_stats` | `per_bin_detection_n{2,5,10,20,50}` |
| Fig. 3 | `figures.fig_latency` | as Table II |
| Table III, Section VI-D | `paper_numbers.py` | `scale_acquisition_n5`, `scale_acquisition_relevance_n5`, `closed_book_training_free`, `channel_variants_n5_draw1`, `answer_fusion_n5` |
| Table IV, Section VI-E | `paper_numbers.py` | `scale_acquisition_n5` with `channel_variants_n5_draw1`; `coherence_patch_n5` (last row) |
| Fig. 4, Sections I-A and VI-E (13.4%, 3.6%, 1.4%) | `figures.fig_antenna`, `paper_common.unseen_split` | `airattn_n{2,5,10,20}_draw{1,2,3}` |
| Fig. 5(a) | `figures.fig_robust`, `paper_common.snr_losses` | `channel_variants_n5_draw1`, `snr_n5_draw2`, `snr_n5_draw3` |
| Fig. 5(b) | `paper_common.gain_measured`, `calibration.gain_prediction` | `denominator_gain_base`, `denominator_gain` (100 questions per dataset), `attention_stats/n5.npz` |
| Table V, Section VI-F | `paper_numbers.py` | `fine_tuned_sa_n{N}`, `fine_tuned_airattn_n{N}`, `closed_book_fine_tuned`, `closed_book_training_free`, `lora/meta.json` |
| Section VI-C, Qwen2.5-3B (T = S = 0.8, 0.21%, 0.19%) | `airattn/stats.py` `select_temperature`, `paper_numbers.py` | `qwen3b_calibration`, `qwen3b_n5`, `qwen3b_n20` |
| Sections III-A (-6.2 and 4.5 nats), IV-B (7.7, 0.20 and 0.98 dB), VI-D (10.5%, 61%, 59.5 nats) | `calibration.scale_statistics`, `calibration.gain_statistics` | `attention_stats/n5.npz` |
| Closed forms of Sections III to V (2.96%, 0.044%, 13.9%, 0.22%, p_f, p_m, 9.7%, 0.42%, 6.56%, Proposition 1) | `airattn/analysis.py` | |

How the runs combine (`paper_tools/paper_common.py`):

- Every loss is the paired difference to the exact aggregation of the same run, with the paired bootstrap of `airattn/stats.py` (10^4 resamples of the questions within each dataset, fixed seed). Table II, Fig. 4 and Fig. 5(a) average three independent channel draws per question (`draw1` to `draw3`, two-level bootstrap over the questions and their draws); the other results use one draw.
- The AirAttn and exact trajectories of the runs `v4t*`, `x5`, `xg` and `xl*` are replaced by those of `c4t*`, `c5`, `cg` and `cl*`, which run the protocol of the paper (the scaling coded at the upper edges of the devices' own bins, channel draws shared by the configurations of a question). The bits b\* of secure aggregation are the smallest of {3, 4, 5, 6, 8, 10, 12} within 1% of the exact aggregation of the run that holds secure aggregation (`v4t*`, `s50` for N = 50, `xl*` for Table V).
- All losses of Table III are against the exact aggregation of `c5` (43.89%), including the rows of `x5`, `x5b`, `xq0` and answer fusion, on the same 900 questions. The last row of Table IV is a separate run against its own exact aggregation (43.77%, table note). The per-bin column of Table II is against the exact aggregation of each run `cn*`.
- For answer fusion, 1R and Local, the best prompts or parameters on the test questions are reported (Section VI-A): the best of `e5a`, `e5a_s`, `e5b`, `e5b_s`; of `1r2`, `1r2_rel_m1`, `1r2_rel_m2`; and of `local_m2`, `local_rel_m2`, `local_rel_m4`, `local_rel_m8`.
- Table I takes the 16 (layer, head) pairs with the most top-1 hits on the selection half by `torch.topk`. Several pairs tie at the 16th place (six pairs for two places at N = 5, four pairs for three places at N = 10), and `torch.topk` orders tied pairs differently on different platforms. The values of the paper (86.7% and 0.795 at N = 5, 84.0% and 0.810 at N = 10) come from macOS; on Linux the same code gives 84.7% and 0.795, and 84.0% and 0.806. Over all choices from the tied pairs, the top-1 rate lies between 84.0% and 88.0% at N = 5 and between 84.0% and 84.7% at N = 10.

## Running the experiments

```bash
NGPU=8 bash run/01_setup.sh
NGPU=8 bash run/02_attention_stats.sh
...
```

The scripts read `WEIGHTS`, `DATA`, `RUNS` (defaults `weights/`, `data/`, `runs/`) and `NGPU`. Every run is split into the shards of the runs behind the paper; the shards go to the GPUs in waves, and a shard that is run again skips the questions it already holds. The order of the records follows the shards and enters the bootstrap, so other shard counts give the same F1 values with slightly different intervals.

| Step | Experiment | Runs (results in `runs/<run>/`) | Paper |
| --- | --- | --- | --- |
| `00_tests.sh` | Unit tests (CPU) | | |
| `01_setup.sh` | Data and models | `data/*.jsonl`, `weights/` | |
| `02_attention_stats.sh` | Calibration attention statistics, identification attack | `attention_stats_n5.npz`, `attention_stats_n10.npz` | Table I, Sections III-A, IV-B, VI-D, Fig. 5(b) |
| `03_lora.sh` | LoRA fine-tuning of the block encoding (three GPUs in the paper) | `lora_r16/` | Section VI-F |
| `04_main.sh` | N = 2 to 50 | `v4t*`, `c4t*`, `r1t*`, `r2t*`, `s50` | Table II, Figs. 3 and 4 |
| `05_per_bin.sh` | Per-bin detection | `cn*` | Table II, Section VI-C |
| `06_variants.sh` | N = 5: scale acquisition, channel variants, SNR, denominator gain | `x5`, `x5b`, `xq0`, `c5`, `r1s5`, `r2s5`, `xg`, `cg` | Tables III and IV, Fig. 5 |
| `07_fine_tuned.sh` | Fine-tuned block encoding | `xl*`, `cl*`, `xq1` | Table V |
| `08_supplementary.sh` | Coherence patches, answer fusion, Qwen2.5-3B | `e1t5`, `e5c_5`, `q3cal`, `q3t5`, `q3t20` | Tables III and IV, Section VI-C |
| `paper.sh` | Numbers, tables and figures | | all |

A single configuration can also be run directly, e.g. on a few questions:

```bash
python scripts/run_experiment.py --config c4t5 --shard 0 --n-shards 3 --gpu 0
python scripts/run_experiment.py --config x5 --ids 5ac3a76e554299741d48a2be --out x5_one.jsonl
```

The random generator of every question starts from `seed_of(run name, question id, batch)`, so the run names below are part of the results. The runs that the paper does not report as such (`v4t*` AirAttn trajectories, `x5` variants, `xg`) are run as they were, because the trajectories of a batch share its random draws. Rerunning `x5` and `v4t5`, the two earliest runs, reproduces their exact aggregation, secure aggregation and digital trajectories bit for bit, while their channel-dependent trajectories differ slightly from the second layer on; repeated reruns are identical, and all other runs tested reproduce bit for bit. Of these trajectories, the paper uses Local, Bound and PM of `x5` (Table III).

| Run | N | Content |
| --- | --- | --- |
| `v4t2`, `v4t5`, `v4t10`, `v4t20`, `v4t50` | 2 to 50 | Secure aggregation with 3 to 12 bits (`v4t50`: 8 and 12) and the exact sums of the same run (for b\*); AirAttn trajectories with the scaling at the final offsets, replaced by `c4t*`; reference trajectories |
| `c4t2` to `c4t50` | 2 to 50 | Exact aggregation, AirAttn with Md = 2, 4 (not at N = 50) and 1 device antennas, protocol of the paper, channel draw 1 (`c4t5` also with exact aggregation of 8-bit queries) |
| `r1t2` to `r1t50`, `r2t2` to `r2t50` | 2 to 50 | The same, channel draws 2 and 3 |
| `s50` | 50 | Secure aggregation with 3 to 8 bits and its exact aggregation |
| `cn2` to `cn50` | 2 to 50 | AirAttn (Md = 2) with the reading without bin errors and with per-bin detection, at 20 and 10 dB |
| `x5` | 5 | 1R, Bound, PM, Local (Table III); the channel variants of an earlier protocol, replaced by `c5`; remote access in half of the layers (not reported); closed book of the block-encoded prompt |
| `c5` | 5 | AirAttn with Md = 1, 2, 4 at 0 to 30 dB, pilots, residual phases, per-RE phase, PAM, channel redrawn per token (Table IV, Fig. 5(a), draw 1) |
| `r1s5`, `r2s5` | 5 | The SNR sweep of `c5`, draws 2 and 3 (Fig. 5(a)) |
| `x5b` | 5 | 1R and Local referenced at the relevance level l0 / S (Table III) |
| `xq0`, `xq1` | 5 | Closed book from the question only, training-free and fine-tuned (Tables III and V) |
| `xg`, `cg` | 5 | Denominator gain gamma = dh^g, g in {0, 1/8, 1/4, 3/8, 1/2}, at 10 dB (and 0, 1/4 at 20 dB) with ideal estimates and no residual phase, 100 questions per dataset; `cg` replaces the trajectories of `xg` (Fig. 5(b)) |
| `xl2` to `xl20` | 2 to 20 | Fine-tuned block encoding (T = S = 1): secure aggregation with 3 to 8 bits and the exact sums of the run; AirAttn and exact replaced by `cl*` (Table V) |
| `cl2` to `cl20` | 2 to 20 | Fine-tuned block encoding: exact aggregation and AirAttn (Table V) |
| `e1t5` | 5 | Exact aggregation, AirAttn, and AirAttn with one channel per coherence patch (Table IV, last row) |
| `e5c_5` | 5 | Answer fusion (Table III) |
| `q3cal` | 5 | Qwen2.5-3B, 300 calibration questions, exact aggregation for 16 pairs (T, S) |
| `q3t5`, `q3t20` | 5, 20 | Qwen2.5-3B with the selected T = S = 0.8: exact aggregation, AirAttn, per-bin detection, secure aggregation (Section VI-C) |

Trajectory names in the records:

| Name | Meaning |
| --- | --- |
| `exact`, `exact_q8` | Exact aggregation, with the full-precision and with the 8-bit downlink query |
| `exact_sa` | (paper tools) the exact aggregation of the run that holds secure aggregation |
| `3a_md1`, `3a_md2`, `3a_md4` | AirAttn with 1, 2 (default) or 4 device antennas |
| `3s<b>_md2` | Secure aggregation with b bits per entry |
| `@snr<x>`, `@Lp<n>`, `@LpNone`, `@th<x>` | SNR of x dB, n pilots, ideal estimates, residual phase of x rad |
| `@perre`, `@pam`, `@step`, `@blk` | Phase error per RE, one real per RE, channel redrawn at every token, one channel per coherence patch |
| `@nd` | Per-bin detection of the scale exchange |
| `@ideal<x>_g<g>` | Ideal estimates and no residual phase at x dB, denominator gain dh^g |
| `1r2`, `1r2_rel_m<mu>` | 1R (one exchange per layer with an overflow copy), referenced at l0 or at l0 / S, headroom e^mu |
| `local_m2`, `local_rel_m<mu>` | Local, referenced at l0 or at l0 / S, headroom e^mu |
| `bound`, `pm` | Bound and PM |
| `closed`, `closed_q` | Closed book with the block-encoded prompt, and from the question only |
| `e5a`, `e5a_s`, `e5b`, `e5b_s` | Answer fusion: device prompt with an "unknown" exit (a) or a best guess (b), server instruction long or short (`_s`) |
| `g_par_1_<T>_<S>` | Exact aggregation with APE temperature T and factor S |
| `2r_ref`, `dig4_ref`, `lay_last`, `3a_md2@last`, `3a_md2@snr10` etc. in `v4t5` | Reference trajectories of the batches, not reported |

Keys of an aggregation configuration (`scripts/run_experiment.py`): `mode` (exact, aa, digital), `scheme` (3a AirAttn, 3s secure aggregation, 1r, bound, pm, local, 2r), `snr_db`, `M` (server antennas), `Md` (device antennas), `Lp` (pilots, None for ideal estimates), `theta` (residual phase in rad), `fade` (static or step), `iq` (I/Q packing), `q8` (8-bit downlink query), `gth`, `cons` (scaling coded at the own bin edges), `paired` (shared channel draws), `nd`, `blk`, `bits`, `mu`, `pif`, `levels`, `kd`, `rel`, `gexp` (denominator gain exponent), `layers`, `qonly`.

## Simulation model

The simulation follows Sections II to V with these modeling choices:

- The channel is Rayleigh and static over an answer (`fade: step` redraws it at every token). With two or four device antennas, the maximum-ratio precoder is chosen once per answer from the device's first estimate of its channel vector; the estimate of the effective channel that a device inverts is drawn with a fresh CN(0, 1/(L_p rho)) error in every round.
- By default, the scale exchange is read without bin errors: a device is detected when its own received SNR reaches vartheta, and the occupied bins are those of the detected devices (Section VI-A). Per-bin detection (`nd`) adds the bins of all devices with their amplitudes and phases and CN(0, 1) noise and reads the runs by eq. (13).
- The further exchange is modeled by its outcome, the largest LSE of the detected devices; the moves of the reference by 40 nats are not simulated (`paper_numbers.py` replays them on the calibration statistics). When no device is detected at all, the offset is the bottom edge r - 12 without a further exchange.
- The scaling code is rounded down to the 0.5 dB grid without clipping to the 160 bins from -40 to 40 dB.
- The latency of Section V-A counts the pilots with the sum exchange, which gives the same total as eq. (26), and evaluates secure aggregation at 20 dB over Rayleigh draws with two device antennas.

## Tests

```bash
bash run/00_tests.sh       # python -m unittest discover -s tests -v
```

The tests check the run reading of the thermometer codes (a single empty bin is bridged, two empty bins end the run), the offset of eq. (14) with the range property of eq. (15), the scaling code of eq. (16) and the back-off of eq. (17), the server estimates of eq. (21) at high SNR, the back-off of an undetected device, Proposition 1 (a) to (c), eq. (25) and eq. (18) against Monte Carlo draws, the per-token latency of eq. (26) (9.13 ms at N = 50 and 100 MHz with the stored p_o) and of eq. (27), the merge of eq. (4) with T = S = 1 against one softmax attention, the Qwen2 forward and block encoding against transformers on a tiny random model, the answer F1, the bootstrap, and the record files.

## License

This code is released under the [MIT License](LICENSE). The Qwen2.5 weights and the HotpotQA, 2WikiMultihopQA and MuSiQue datasets are subject to their own terms of use.

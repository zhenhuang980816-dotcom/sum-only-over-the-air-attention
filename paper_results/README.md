# Results

**Author:** Huang Zhen | **Last modified:** 2026-11-25

The records of every run behind the numbers, tables and figures of the paper, read by `paper_tools/` and the tests. Each folder holds `records.jsonl.gz`, one JSON line per question in the order in which the paper tools read the run (the order of the shards; the bootstrap resamples by position). A record keeps, for the trajectories that the paper uses: `id`, `dataset`, the gold `answers`, the predicted answer `pred` and its token F1 `f1` of every trajectory (the F1 can be recomputed from the text with `airattn/metrics.py`), and where the paper needs them the diagnostics `air_diag` (per trajectory, averaged over the rounds of the answer: `lev1` fraction of rounds with a further exchange (AirAttn) or with an overflow (1R), `unseen` mass-weighted share of undetected devices, `snr_db` median denominator SNR, `nd_up`/`nd_down` share of blocks whose offset moves up or down under per-bin detection, `nd_eta_up`/`nd_eta_down`/`nd_eta_empty` the same for the scaling), the per-layer injected error `nmse` (Fig. 5(b)) and the evidence-holding devices `gold_dev`. Values are those of the runs, unchanged. The run IDs are explained in the main README; the scripts write the same fields (and more) to `runs/<run id>/shard<i>.jsonl`.

| Folder | Run | Trajectories kept | Paper |
| --- | --- | --- | --- |
| `secure_aggregation_n{2,5,10,20,50}` | `v4t{N}` | `exact` (the exact sums of the run), `3s<b>_md2`; `air_diag.lev1` | Table II (b\*, p_o of SA), Fig. 3 |
| `secure_aggregation_n50_low_bits` | `s50` | `exact`, `3s3_md2` to `3s8_md2`; `air_diag.lev1` | Table II (b\* and p_o at N = 50) |
| `airattn_n{N}_draw1`, `_draw2`, `_draw3` | `c4t{N}`, `r1t{N}`, `r2t{N}` | `exact`, `exact_q8` (N = 5), `3a_md2`, `3a_md4` (not N = 50), `3a_md1`; `air_diag.unseen`, `lev1`, `snr_db`; `gold_dev` (draw 1) | Table II, Figs. 3 and 4, Sections I-A, VI-C, VI-E |
| `per_bin_detection_n{N}` | `cn{N}` | `exact`, `3a_md2`, `3a_md2@nd`, `3a_md2@snr10`, `3a_md2@nd@snr10`; `air_diag.lev1`, `nd_*` | Table II (per-bin column), Section VI-C |
| `scale_acquisition_n5` | `x5` | `exact`, `1r2`, `bound`, `pm`, `local_m2` | Table III (the AirAttn rows of Tables III and IV come from `channel_variants_n5_draw1`) |
| `scale_acquisition_relevance_n5` | `x5b` | `1r2_rel_m1`, `1r2_rel_m2`, `local_rel_m2`, `local_rel_m4`, `local_rel_m8` | Table III |
| `channel_variants_n5_draw1` | `c5` | all (exact, AirAttn with Md = 1, 2, 4 at 0 to 30 dB and the channel variants) | Tables III and IV, Fig. 5(a) |
| `snr_n5_draw2`, `snr_n5_draw3` | `r1s5`, `r2s5` | all (exact and the SNR sweep) | Fig. 5(a) |
| `closed_book_training_free`, `closed_book_fine_tuned` | `xq0`, `xq1` | `closed_q` | Tables III and V, Section VI-F |
| `denominator_gain_base`, `denominator_gain` | `xg`, `cg` | `exact` (base), all (gain sweep); `nmse`; 100 questions per dataset | Fig. 5(b) |
| `fine_tuned_sa_n{2,5,10,20}` | `xl{N}` | `exact` (the exact sums of the run), `3s3_md2` to `3s8_md2` | Table V (b\*) |
| `fine_tuned_airattn_n{2,5,10,20}` | `cl{N}` | `exact`, `3a_md2` | Table V |
| `coherence_patch_n5` | `e1t5` | `exact`, `3a_md2@blk` | Table IV, last row and note |
| `answer_fusion_n5` | `e5c_5` | `e5a`, `e5a_s`, `e5b`, `e5b_s` | Table III |
| `qwen3b_calibration` | `q3cal` | `g_par_1_<T>_<S>` (16 pairs), 100 calibration questions per dataset | Section VI-C (T = S = 0.8) |
| `qwen3b_n5`, `qwen3b_n20` | `q3t5`, `q3t20` | `exact`, `3a_md2` | Section VI-C |
| `attention_stats/n5.npz` | calibration statistics, N = 5 | per round, layer and head (last token of the round): server LSE `l0`, device LSEs `ln`, device output norms `on`, query norms `qn`; per question `rmsv`, `rmax`; `gold`, `seglen`, `ids`, `dataset` | Table I, Sections III-A, IV-B, VI-D, Fig. 5(b) |
| `attention_stats/n10.npz` | calibration statistics, N = 10 | `l0`, `ln` and the per-question fields | Table I |
| `lora/meta.json` | LoRA fine-tuning | rank, scaling, learning rate, accumulation, token limit, number of training questions, processes, target matrices, N of the examples | Section VI-F |

The attention statistics are fp16 arrays (as recorded) with the rounds of all questions concatenated; `rounds` gives the rounds of every question (`airattn/records.py` reads them back per question). The 300 calibration questions are the first 100 of each dataset in the fixed question order of `airattn/data.py`; the 900 test questions are the positions 800 to 1099 of the same order.

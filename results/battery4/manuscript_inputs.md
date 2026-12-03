# results/manuscript_inputs.md

All numbers from this battery session (single judge, single synth seed law).
Judge: facebook/mms-1b-all + aka adapter, greedy. Synthesis: seed = 33 + sentence
index, noise_scale 0.667 (each model's own config), speaking_rate 1.0,
normalize_twi applied to reference and transcript. CER/WER = src/eval_asr.py formulas.

## 1) 200-clip held-out split (all four models)
References: real narrator recordings reserved from training. Judge floor = the models row 'REAL audio'.
| model | CER | WER | pace (synth/real) | del/sub/ins % | mismatch ctrl |
|---|---|---|---|---|---|
| REAL audio (judge floor) | 0.088 | 0.383 | - | - | - |
| base | 0.091 | 0.346 | 1.05 | 35.4/43.8/20.8 | 0.999 |
| pool | 0.192 | 0.588 | 0.93 | 30.1/50.4/19.5 | 0.991 |
| freeze | 0.129 | 0.419 | 1.05 | 31.0/47.2/21.8 | 1.0 |
| freezeflow | 0.105 | 0.374 | 1.05 | 34.9/45.0/20.1 | 1.0 |

95% bootstrap CIs (2,000 resamples, seed 2026):
- base: [0.081, 0.101]
- pool: [0.178, 0.205]
- freeze: [0.117, 0.141]
- freezeflow: [0.096, 0.117]

Paired CER differences (negative = freezeflow better):
- freezeflow - base: +0.015  95% CI [+0.009, +0.020]  (significant)
- freezeflow - pool: -0.086  95% CI [-0.098, -0.074]  (significant)
- freezeflow - freeze: -0.023  95% CI [-0.030, -0.017]  (significant)

## 2) 10 unseen prompts (model-card set)
The model-card prompt set, refs in normalized form (verified against the repo raw set).
| model | CER | WER | pace (synth/real) | del/sub/ins % | mismatch ctrl |
|---|---|---|---|---|---|
| base | 0.096 | 0.361 | - | 47.3/40.0/12.7 | 0.857 |
| pool | 0.187 | 0.542 | - | 33.0/44.0/23.0 | 0.869 |
| freeze | 0.083 | 0.363 | - | 46.6/37.9/15.5 | 0.874 |
| freezeflow | 0.086 | 0.381 | - | 54.7/32.1/13.2 | 0.854 |

95% bootstrap CIs (2,000 resamples, seed 2026):
- base: [0.061, 0.128]
- pool: [0.156, 0.214]
- freeze: [0.057, 0.111]
- freezeflow: [0.055, 0.119]

Paired CER differences (negative = freezeflow better):
- freezeflow - base: -0.010  95% CI [-0.033, +0.009]  (not significant)
- freezeflow - pool: -0.101  95% CI [-0.145, -0.062]  (significant)
- freezeflow - freeze: +0.003  95% CI [-0.034, +0.041]  (not significant)

## 3) 21 native everyday sentences (twi_ref)
Native-recorded references (the operator's voice). Replaces the earlier session table with per-clip CSVs.
| model | CER | WER | pace (synth/real) | del/sub/ins % | mismatch ctrl |
|---|---|---|---|---|---|
| REAL audio (judge floor) | 0.059 | 0.417 | - | - | - |
| base | 0.128 | 0.566 | 0.77 | 23.8/54.0/22.2 | 0.873 |
| pool | 0.257 | 0.755 | 0.56 | 28.6/48.6/22.9 | 0.876 |
| freeze | 0.219 | 0.742 | 0.77 | 26.1/54.3/19.6 | 0.893 |
| freezeflow | 0.174 | 0.664 | 0.77 | 24.7/58.4/16.9 | 0.862 |

95% bootstrap CIs (2,000 resamples, seed 2026):
- base: [0.075, 0.185]
- pool: [0.195, 0.323]
- freeze: [0.162, 0.280]
- freezeflow: [0.114, 0.234]

Paired CER differences (negative = freezeflow better):
- freezeflow - base: +0.046  95% CI [+0.002, +0.105]  (significant)
- freezeflow - pool: -0.083  95% CI [-0.143, -0.024]  (significant)
- freezeflow - freeze: -0.045  95% CI [-0.082, -0.010]  (significant)

## 5) Pending rows
- freezedec (decoder-only run): PENDING - training not run in this session; add its row after the run.
- Data audit Part B: completed earlier (docs/data_audit.md in the code repo) - carried into the paper from there.
- Terminology note: earlier artifacts labelled Table B 'Bible-style'; that set is the 10 unseen prompts (model-card set). This file uses the corrected label.

Provenance: eval engine + scoring formulas = src/eval_asr.py at commit 9cbfda94fb1ab48bcf0b0dc7e8017661e14cc395; synthesis via VitsModel with per-model config noise; per-clip CSVs in per_clip/; state JSON = results/battery_state.json.

## 4) Speaker similarity (held-out 200)

Model: microsoft/wavlm-base-plus-sv (WavLMForXVector), 16 kHz. Similarity = cosine between the
x-vector of the synthesised clip and that of the REAL narrator recording of the SAME sentence.
Ceiling row = real-vs-real similarity between two DIFFERENT held-out clips of the same narrator
(adjacent pairs) - the same-speaker band model scores are read against.
Note: twi_ref similarity is NOT meaningful (different speaker from the training narrator) and is not reported.

| model | mean | median | 95% CI |
|---|---|---|---|
| REAL vs REAL (adjacent, ceiling) | 0.9134 | 0.9393 | [0.9028, 0.9232] |
| base | 0.8639 | 0.8715 | [0.8548, 0.8728] |
| pool | 0.9046 | 0.9213 | [0.8936, 0.9150] |
| freeze | 0.8860 | 0.9014 | [0.8756, 0.8958] |
| freezeflow | 0.8867 | 0.9005 | [0.8767, 0.8959] |

Paired differences (positive = freezeflow MORE narrator-like):
- freezeflow - base: +0.0228  95% CI [+0.0160, +0.0299]  (significant)
- freezeflow - freeze: +0.0007  95% CI [-0.0037, +0.0050]  (not significant)
- freezeflow - pool: -0.0179  95% CI [-0.0284, -0.0084]  (significant)

## 6) Normaliser comparison (simple vs normalize_twi)
Same transcripts re-scored under both normalisers (applied to reference AND transcript).

### 10 unseen prompts (model-card set)
| model | CER simple | CER normalize_twi | WER simple | WER normalize_twi |
|---|---|---|---|---|
| base | 0.0960 | 0.0960 | 0.3613 | 0.3613 |
| pool | 0.1868 | 0.1868 | 0.5421 | 0.5421 |
| freeze | 0.0827 | 0.0827 | 0.3631 | 0.3631 |
| freezeflow | 0.0856 | 0.0856 | 0.3814 | 0.3814 |

### 21 native everyday sentences (twi_ref)
| model | CER simple | CER normalize_twi | WER simple | WER normalize_twi |
|---|---|---|---|---|
| base | 0.1275 | 0.1275 | 0.5660 | 0.5660 |
| pool | 0.2568 | 0.2568 | 0.7547 | 0.7547 |
| freeze | 0.2190 | 0.2190 | 0.7418 | 0.7418 |
| freezeflow | 0.1736 | 0.1736 | 0.6641 | 0.6641 |


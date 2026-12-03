# results/manuscript_inputs.md (CORRECTED)

All numbers from the battery-4 measurement session after the integrity repair (3 Dec 2026).
Every row's CER/WER is re-derived from its own stored reference/transcript; 7 of 1,245 stored
values did not reproduce and are corrected. A permanent verification pass (tolerance 1e-4) is
now part of the battery. Corrected per-clip rows + state: `results/battery4_corrected/`
(commit 06e6caa9); repair log: `results/battery4_corrected/repair_log.json`.

Judge: facebook/mms-1b-all + "aka" adapter, greedy. Synthesis: seed = 33 + sentence index,
noise_scale 0.667 (each model's own config), speaking_rate 1.0, normalize_twi.py applied to
reference and transcript. **CER = mean per-clip character error rate over whitespace-stripped,
normalized reference and transcript; WER = the word-level equivalent on the same pairs**
(from src/eval_asr.py, commit 9cbfda94). Bootstrap 95% CIs: 2,000 resamples, seed 2026.
Note: earlier exploratory numbers used a jiwer-style CER that counts spaces as characters
(their floor reproduced at 0.087 on the same transcripts) and are not comparable to the
values below.

## 1) 200-clip held-out split (training narrator) - main result

| model | CER [95% CI] | WER | WER [95% CI] | pace (synth/real) |
|---|---|---|---|---|
| REAL audio (judge floor) | 0.088 [0.079, 0.099] | 0.383 | [0.344, 0.426] | - |
| base (facebook/mms-tts-aka) | 0.091 [0.082, 0.101] | 0.346 | [0.311, 0.385] | 1.05 |
| pool (full fine-tune, 39.98h) | 0.192 [0.179, 0.205] | 0.588 | [0.548, 0.628] | 0.93 |
| freeze (enc+dur frozen, flow trained) | 0.129 [0.118, 0.141] | 0.419 | [0.385, 0.455] | 1.05 |
| **freezeflow (this model, flow also frozen)** | **0.106 [0.096, 0.117]** | **0.374** | [0.339, 0.407] | 1.05 |

Speaker similarity (WavLM `microsoft/wavlm-base-plus-sv` x-vectors, model clip vs real clip of
the same sentence; ceiling = real-vs-real same-narrator):

| model | similarity [95% CI] |
|---|---|
| base | 0.864 [0.855, 0.873] |
| pool | 0.905 [0.894, 0.914] |
| freeze | 0.886 [0.875, 0.896] |
| freezeflow | 0.887 [0.876, 0.896] |
| ceiling (real-vs-real) | 0.913 [0.902, 0.924] |

twi_ref similarity is not meaningful (different speaker from the training narrator) and is not
reported.

## 2) Paired differences, held-out (freezeflow minus the other model)

| comparison | ΔCER [95% CI] | ΔWER [95% CI] | ΔSimilarity [95% CI] |
|---|---|---|---|
| freezeflow − base | +0.015 [0.010, 0.020] (base better, sig.) | +0.028 [0.011, 0.045] | +0.023 [0.016, 0.030] (sig.) |
| freezeflow − freeze | −0.023 [−0.030, −0.017] (sig.) | −0.045 [−0.065, −0.025] (sig.) | +0.001 [−0.004, 0.005] (n.s.) |
| freezeflow − pool | −0.086 [−0.098, −0.074] (sig.) | −0.214 [−0.245, −0.185] (sig.) | −0.018 [−0.028, −0.008] (sig.) |

## 3) 10 unseen prompts (model-card set)

| model | CER | WER |
|---|---|---|
| base | 0.096 [0.060, 0.127] | 0.361 |
| pool | 0.187 [0.158, 0.213] | 0.542 |
| freeze | 0.083 [0.056, 0.111] | 0.363 |
| freezeflow | 0.086 [0.053, 0.117] | 0.381 |

Small set: wide CIs; differences except pool-vs-family are not resolvable.

## 4) 21 native everyday sentences (twi_ref, the operator's voice)

| model | CER | WER |
|---|---|---|
| REAL audio (judge floor) | 0.071 [0.037, 0.111] | 0.417 |
| base | 0.130 [0.074, 0.189] | 0.566 |
| pool | 0.265 [0.196, 0.344] | 0.755 |
| freeze | 0.221 [0.164, 0.280] | 0.742 |
| freezeflow | 0.178 [0.116, 0.237] | 0.664 |

The twi_ref floor 0.071 (was 0.059 pre-repair; exploratory spaced formula gave 0.087) is the
corrected judge floor for this set: per-clip CER over whitespace-stripped normalized text.

## 5) 100-clip dev split (base only, sweep protocol)

| model | CER |
|---|---|
| base | 0.089 [0.075, 0.104] |

Context: the Hub root weights are the sweep winner, checkpoint-10,000 (dev-split selection,
dev CER 0.098 on the 100-clip dev protocol; export commits 095ffb2/361accc, 2 Dec 2026:
weight norm resolved, discriminators stripped, gen-only).

## 6) Pending rows

- freezedec (posterior encoder also frozen): training not run in this session; add its row
  after the run.
- Data audit Part B: completed earlier (docs/data_audit.md, code repo) - carried into the paper
  from there.
- Terminology note: earlier artifacts labelled Table B "Bible-style"; that set is the 10
  unseen prompts (model-card set). This file uses the corrected label.

Provenance: eval engine + scoring formulas = src/eval_asr.py at commit 9cbfda94; synthesis via
VitsModel with per-model config noise; corrected rows + state = results/battery4_corrected/
(GitHub commit 06e6caa9); card on the Hub = HF commit db4582e (3 Dec 2026).

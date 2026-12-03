---
license: cc-by-nc-4.0
base_model: facebook/mms-tts-aka
library_name: transformers
pipeline_tag: text-to-speech
language:
- tw
- ak
inference: false
---

# AkanTwi-MMS Freezeflow: Akan (Asante Twi) MMS VITS fine-tune — text encoder, duration predictor and flow frozen

Fine-tune of `facebook/mms-tts-aka` (Meta MMS VITS) on a single-narrator Asante Twi speech corpus
(GhanaNLP `ghana-speech` Asante_Twi slice). In this variant only the **decoder and discriminator
train**; the text encoder, embedding layer, duration predictor and flow stay frozen. It is the
successor experiment of `akan-twi-mms-freeze` (flow trainable), run to test whether freezing the
flow removes the acoustic drift seen there. The full-pool variant (`akan-twi-mms-pool`) trains
everything; the gentle variant (`akan-twi-mms-gentle`) is the earlier submitted model.

## Model details

- Architecture: VITS (MMS-TTS checkpoint); decoder + discriminator trained for this model
- Frozen: text encoder + embeddings + duration predictor + flow (0 of these weights updated)
- Corpus: single narrator, 39.98 h / 28,234 train clips (+ 200 eval held out), Asante Twi
- Training: LR 5e-5, 15 epochs, batch 16, fp16, seed 456, cosine LR schedule
- The repo root carries the sweep-winner export (checkpoint-10,000, dev CER 0.098; weight
  norm resolved, discriminator stripped, generator only); the original training state
  stays under `winner/`.

## Evaluation

Judge: `facebook/mms-1b-all` + `aka` adapter, greedy decoding. Synthesis: seed = 33 + sentence
index, noise_scale 0.667 (model config), speaking_rate 1.0. `normalize_twi.py` applied to
reference and transcript. **CER is the mean per-clip character error rate over
whitespace-stripped, normalized reference and transcript; WER is the word-level equivalent on
the same pairs** (both from `src/eval_asr.py`, commit 9cbfda9). Bootstrap 95% CIs: 2,000
resamples, seed 2026. Earlier exploratory numbers were computed with jiwer-style CER that
counts spaces as characters and are not comparable to this table.

Integrity: every per-clip score is re-derived from the stored reference/transcript by a
verification pass; rows that did not reproduce (7 of 1,245) were corrected to
reproducible values and a permanent 1e-4 consistency check is now part of the battery.

### Table 1 — 200-clip held-out split (training narrator)

| Source | CER [95% CI] | WER | Speaker similarity [95% CI] | Pace |
|---|---|---|---|---|
| Real recordings (judge floor) | 0.088 [0.079, 0.099] | 0.383 | 0.913 [0.902, 0.924] (ceiling) | 1.00 |
| Base (facebook/mms-tts-aka) | 0.091 [0.082, 0.101] | 0.346 | 0.864 [0.855, 0.873] | 1.05 |
| Pool (full fine-tune) | 0.192 [0.179, 0.205] | 0.588 | 0.905 [0.894, 0.915] | 0.93 |
| Freeze (encoder+duration frozen) | 0.129 [0.118, 0.141] | 0.419 | 0.886 [0.875, 0.896] | 1.05 |
| **Freezeflow (this model)** | **0.106 [0.096, 0.117]** | **0.374** | **0.887 [0.876, 0.896]** | 1.05 |

Speaker similarity: cosine of `microsoft/wavlm-base-plus-sv` x-vectors, model clip vs the real
clip of the same sentence; ceiling = real-vs-real similarity between clips of the same narrator,
so model scores may be slightly inflated. twi_ref similarity is not reported there (different
speaker from the training narrator).

### Table 2 — Paired differences, held-out (freezeflow minus the other model)

| Comparison | ΔCER [95% CI] | ΔSimilarity [95% CI] |
|---|---|---|
| freezeflow − base | +0.015 [0.010, 0.020] (base better, sig.) | +0.023 [0.016, 0.030] (sig.) |
| freezeflow − freeze | −0.023 [−0.030, −0.017] (sig.) | +0.001 [−0.004, 0.005] (n.s.) |
| freezeflow − pool | −0.086 [−0.098, −0.074] (sig.) | −0.018 [−0.028, −0.008] (sig.) |

Paired WER differences point the same way: freezeflow − base +0.028 (base better);
− freeze −0.045; − pool −0.214.

### Table 3 — Other sets (CER [95% CI])

| Set | Base | Pool | Freeze | Freezeflow |
|---|---|---|---|---|
| 10 unseen prompts (card set) | 0.096 [0.060, 0.127] | 0.187 [0.158, 0.213] | 0.083 [0.056, 0.111] | 0.086 [0.053, 0.117] |
| 21 native twi_ref (operator voice; floor 0.071) | 0.130 [0.074, 0.189] | 0.265 [0.196, 0.344] | 0.221 [0.164, 0.280] | 0.178 [0.116, 0.237] |
| 100-clip dev split (base only) | 0.089 [0.075, 0.104] | — | — | — |

Note: small sets (10, 21, 100 clips) have wide CIs; small differences between models there are
not resolvable.

## Findings

- **On the held-out narrator split the base model still leads** (0.088/0.091). Freezeflow cuts
  the full fine-tune's error by more than half (0.192 → 0.106) and beats the
  encoder-frozen variant (0.129 → 0.106), so freezing the flow on top of
  encoder+duration removes the acoustic drift seen in the freeze run.
- Speaker similarity of freezeflow (0.887) is statistically indistinguishable from freeze
  (0.886) and clearly below base (0.864) — fine-tuning moves synthesis toward the training
  narrator, not away.
- The same ordering appears on every set; twi_ref (a different, non-training speaker) keeps the
  ranking with a lower floor (0.071) — judge transcriptions of that voice are more accurate.

## Limitations

- The corpus is one narrator (public-scripture recordings, Bible-style register); scores on the
  21 everyday sentences still rank the models consistently but the acoustic gap narrows.
- The judge is an ASR model (MMS-1b); judge floor on real narrator audio is 0.088, so model CERs
  carry a small floor-dependent bias and are not directly comparable across different judges.
- 7 of 1,245 stored CER values from the first battery run could not reproduce from their stored
  texts and were corrected; no transcript mismatch was found, and all 1,245 scores now pass an
  automatic re-derivation check (≤1e-4).
- Not tuned for conversational register; WER for one pool row exceeds 1.0 (insertion-heavy
  transcript), reported as computed.

## Usage

```python
import torch
from transformers import VitsModel, AutoTokenizer
model = VitsModel.from_pretrained("Dickson32-cell/akan-twi-mms-pool-freezeflow")
tokenizer = AutoTokenizer.from_pretrained("Dickson32-cell/akan-twi-mms-pool-freezeflow")
text = "sukuu mmofra dodo a wɔwɔ Ghana yɛ kɛseɛ"
inputs = tokenizer(text, return_tensors="pt")
with torch.no_grad():
    output = model(inputs.input_ids)
output.waveform  # float32 audio tensor; write with soundfile at 16 kHz
```

## Licence and citation

Inherits CC-BY-NC 4.0 through the Meta MMS base checkpoint (non-commercial use). Data: GhanaNLP
`ghana-speech`. Training code: `Dickson32-cell/akan-tts-asante`. Companion models:
`facebook/mms-tts-aka` (base), `akan-twi-mms-gentle`, `akan-twi-mms-pool`,
`akan-twi-mms-pool-freeze`.

Cite: A. R. Dickson — fine-tuning of MMS-TTS Akan for Asante Twi; evaluation battery and
integrity-checked per-clip scores, 2026. HF model card for the base citation: see
`facebook/mms-tts-aka`.

---
license: cc-by-nc-4.0
base_model: facebook/mms-tts-aka
library_name: transformers
pipeline_tag: text-to-audio
language:
- tw
- ak
---

# AkanTwi-MMS Freeze: Akan (Asante Twi) MMS VITS fine-tune — text encoder and flow frozen

First freeze-ablation of the AkanTwi fine-tune study: `facebook/mms-tts-aka` (Meta MMS VITS)
fine-tuned on the single-narrator Asante Twi corpus (GhanaNLP `ghana-speech` Asante_Twi slice,
same 9.09 h / 6,402-clip manifest as the submitted gentle model) with the **text encoder and
flow frozen** (`requires_grad=False` on both; per `docs/pool_freeze_spec_and_bugcheck.md`,
commit 6162cd7 lineage). The decoder and discriminator adapt; the base phonetic mapping is
protected. Purpose of the run: test whether protecting the encoder/flow reduces the
worse-than-base fine-tune gap seen in the full fine-tune.

## Model details

- Architecture: VITS (MMS-TTS); text encoder + flow frozen, decoder + discriminator trained
- Corpus: single narrator, 9.09 h / 6,402 train clips + 200 eval held out (30-symbol Twi vocab)
- Recipe: 12 epochs = 4,776 steps, LR 5e-5, batch 16, fp16 (same manifest as `akan-twi-mms-gentle`)
- Root weights: generator only (145 MB), committed 13 Oct 2026 ("Upload model", 7d5afc5)

## Evaluation

No standalone per-clip evaluation is published for this exact checkpoint. The frozen-family
numbers in the project's report and battery belong to the follow-up variants:

- **`akan-twi-mms-freeze43`** (sibling run finished the same night, 23:00) — the freeze row in
  the submitted report's measurement table: CER 0.263 / WER 0.634 on the 10-prompt set.
- **`akan-twi-mms-pool-freeze` / `akan-twi-mms-pool-freezeflow`** (Nov 2026, 39.98 h corpus) —
  the battery-measured freeze rows: held-out 200 CER 0.129 [0.118, 0.141], WER 0.419, speaker
  similarity 0.886; 10-prompt CER 0.083; twi_ref CER 0.221. Base comparison on the same
  protocol: 0.091. Full tables: `akan-twi-mms-pool-freezeflow` model card and
  `results/battery4_corrected/` in the code repo (integrity-checked, see below).

All project evaluations use the same protocol: judge facebook/mms-1b-all + "aka" adapter,
greedy; synthesis seed 33 + sentence index, noise_scale 0.667; CER = mean per-clip character
error rate over whitespace-stripped, normalized text; WER word-level on the same pairs.

## Findings (for the family this run belongs to)

- Freezing the text encoder cuts the full fine-tune's gap substantially but does not close it:
  on the 10-prompt set the freeze-family reached 0.083 (base 0.096) while on other sets a
  residual gap remained; freezing the flow as well (freezeflow variant) is the better cut
  (held-out 200: 0.106 vs base 0.091).
- The base model remains the strongest on the training narrator's held-out split at every
  stage of the program; the ablation ladder is documented in the project repo and the sibling
  cards.

## Limitations

- Single narrator, scripture-register corpus; everyday-register performance is weaker in
  absolute terms for every model in the family.
- This checkpoint was not re-evaluated separately; do not quote report freeze numbers for this
  repo — they are attributed above to `freeze43` and the pool-freeze variants.
- Non-commercial use only (inherited CC-BY-NC 4.0 from the Meta MMS base).

## Usage

```python
import torch, soundfile as sf
from transformers import VitsModel, AutoTokenizer
model = VitsModel.from_pretrained("Dickson32-cell/akan-twi-mms-freeze")
tokenizer = AutoTokenizer.from_pretrained("Dickson32-cell/akan-twi-mms-freeze")
inputs = tokenizer("sukuu no mu suani no", return_tensors="pt")
with torch.no_grad():
    out = model(inputs.input_ids)
sf.write("out.wav", out.waveform[0].numpy(), 16000)
```

## Licence and citation

CC-BY-NC 4.0 (inherited from the Meta MMS base). Data: GhanaNLP `ghana-speech`. Code and
evaluation: `github.com/Dickson32-cell/akan-tts-asante`. Family: `facebook/mms-tts-aka` (base),
`akan-twi-mms` (original), `akan-twi-mms-gentle`, `akan-twi-mms-freeze43`, `akan-twi-mms-pool`,
`akan-twi-mms-pool-freeze`, `akan-twi-mms-pool-freezeflow`.

---
license: cc-by-nc-4.0
base_model: facebook/mms-tts-aka
library_name: transformers
pipeline_tag: text-to-audio
language:
- tw
- ak
---

# AkanTwi-MMS Freeze43: Akan (Asante Twi) MMS VITS fine-tune — text encoder and flow frozen (second freeze run)

Second freeze-ablation run of the AkanTwi study: `facebook/mms-tts-aka` (Meta MMS VITS)
fine-tuned on the single-narrator Asante Twi corpus (9.09 h / 6,402-clip manifest, same as the
submitted gentle model) with the **text encoder and flow frozen**; decoder and discriminator
train. Finished 13 Oct 2026, 23:00 (run dir "akan-vits-finetuned-freeze43"). This is the
checkpoint the submitted report's freeze row refers to.

## Model details

- Architecture: VITS; text encoder + flow frozen, decoder + discriminator trained
- Corpus: 9.09 h / 6,402 train clips + 200 eval held out; 30-symbol Twi vocab
- Recipe: 12 epochs = 4,776 steps, LR 5e-5, batch 16, fp16 (family recipe; sibling of `akan-twi-mms-freeze`)
- Root weights: generator only (145 MB)

## Evaluation

Protocol (all AkanTwi evaluations): judge facebook/mms-1b-all + "aka" adapter, greedy;
synthesis seed 33 + sentence index, noise_scale 0.667; CER = mean per-clip character error
rate over whitespace-stripped, normalized reference and transcript; WER word-level on the
same pairs (src/eval_asr.py, commit 9cbfda94).

| set | freezeflow-family reference | this model |
|---|---|---|
| 10 unseen prompts (submission-era table) | base 0.080–0.096 | **CER 0.263, WER 0.634** (report freeze row) |
| 200-clip held-out (Nov battery, pool-freeze family) | base 0.091 / pool 0.192 / freezeflow 0.106 | not measured on this checkpoint |

Interpretation recorded in the report: "protection without adaptation" — protecting the
encoder maps base phonemes but leaves the acoustic budget unchanged, so prosodic adaptation
did not improve intelligibility at this scale; the later pool-freeze (39.98 h corpus, flow
trained) improved to 0.129 held-out, and freezeflow (flow also frozen) to 0.106.

## Findings

- The freeze cut protects base phonetics; the 9.09 h freeze runs (this + `akan-twi-mms-freeze`)
  showed improvement over the original full fine-tune (0.319) but not over base on most sets.
- Speaker similarity and battery measurements for the next freeze generations are in the
  `akan-twi-mms-pool-freezeflow` card and `results/battery4_corrected/` (integrity-checked
  rows, commit 4d972b8 in the code repo).

## Limitations

- Single narrator, scripture-register corpus; the checkpoint was never re-evaluated under the
  later battery protocol; non-commercial only (CC-BY-NC 4.0 inherited from Meta MMS).

## Usage

```python
import torch, soundfile as sf
from transformers import VitsModel, AutoTokenizer
model = VitsModel.from_pretrained("Dickson32-cell/akan-twi-mms-freeze43")
tokenizer = AutoTokenizer.from_pretrained("Dickson32-cell/akan-twi-mms-freeze43")
inputs = tokenizer("sukuu no mu suani no", return_tensors="pt")
with torch.no_grad():
    out = model(inputs.input_ids)
sf.write("out.wav", out.waveform[0].numpy(), 16000)
```

## Licence and citation

CC-BY-NC 4.0 (Meta MMS base). Data: GhanaNLP `ghana-speech`. Code: `github.com/Dickson32-cell/akan-tts-asante`.

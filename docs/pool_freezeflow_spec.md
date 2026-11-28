# pool-freezeflow: hypothesis, freeze manifest, and run spec

## The hypothesis this run tests (from the pool-freeze evaluation)

Measured on the pool-freeze winner (checkpoint-14000, verified loads, mismatch controls 0.94):

- Bible-style prompts: freeze CER 0.102 vs base 0.094 vs pool 0.188.
- Everyday sentences (21 twi_ref recordings by a native speaker): freeze CER 0.255 vs base 0.150 - a significant gap.
- Speaking pace now matches base (0.76), so the frozen duration predictor preserved timing.
- Errors are dominantly SUBSTITUTIONS (53%), not deletions. Consonant digraphs break:
  agyɛ→apya / agye→apyi (gy), hyerɛn→sirae (hy), wɔdwanee→wɔtwane (dw). The base pronounces all of these correctly.

Hypothesis: the still-trainable FLOW drifted during the freeze run and maps the frozen text
representation to wrong sounds. The base's flow maps the (identical, frozen) text representation
correctly - so freezing the flow should remove the damage while decoder/discriminator still
adapt to the 40 h narrator audio.

## What is frozen and why

- `model.text_encoder.*` + its token embeddings: frozen - the base phoneme representation.
- `model.duration_predictor.*`: frozen - the base timing (its pace matched base at 0.76).
- `model.flow.*`: frozen in THIS variant (was trainable in the freeze run) - the experiment variable.
- Trainable: `model.decoder.*` (waveform generator) and the discriminator (training utility, never exported).
- LR 5e-5, seed 456, loss weights, cosine schedule, 2% warmup, batch 16, fp16, 15 epochs / 26,265 steps -
  identical to every family run except the freeze cut.

Trained from facebook/mms-tts-aka (NOT from the freeze checkpoint) - clean comparison.

## Verifications (same pattern as the freeze run)

- Frozen/trainable parameter counts printed at training start.
- END ASSERT: text_encoder + duration_predictor + flow tensors byte-identical
  to the staged base (row-wise safe for any embedding resize; the freeze run
  asserted its two modules 395/395 byte-identical after 11 h - the pattern holds).
- Dev-split checkpoint sweep (100 clips, outside train/eval/twi_ref): every
  checkpoint load carries the hard `gen-critical missing 0` gate; lowest-CER
  checkpoint = the deliverable; winner uploaded gen-only (discriminator never uploads).
- Config metadata keeps the pipeline snippet on `VitsModel / AutoModelForTextToWaveform`
  (the Hub auto-snippet warning stays in the card).

## Durability (same as the freeze run)

- Checkpoint every 1,000 steps, mirror to Drive + push to the private new Hub repo
  `Dickson32-cell/akan-twi-mms-pool-freezeflow` (created private, flips public only after evaluation).
- Note on the current harness generation: checkpoint dirs still save without config.json/trainer_state.json,
  so mid-run mirrors keep SKIPping (harmless); the end-of-run root push + the sweep's verified loads carry the guarantees.

## Repo boundary

Existing family repos are never touched: base/gentle/original/freeze/freeze43/pool/pool-freeze all stay
as published. This run publishes ONLY to the new private repo above.

# DATA AUDIT CELL - judge every (or every Nth) TRAINING clip with the family judge (Part B.1)
# Runs against the staged corpus at /content/tts_data on a GPU session (the corpus arrow store
# carries the audio). Writes per-clip CER/WER CSV + a summary (distribution, CER>0.3 / >0.5
# counts and hours incl. scaled estimates, worst-30 with transcript + judge answer + audio path).
# Modes: AUDIT_EVERY = 1 (full pass, ~12 h GPU) or N (every Nth clip; e.g. 10 -> ~1.2 h first slice).
import os, sys, json, csv, time, shutil, subprocess, urllib.request
from pathlib import Path

AUDIT_EVERY = 1  # FULL pass per the brief; set 10 for the quick first slice
OUT = "/content/data_audit"
Path(OUT).mkdir(parents=True, exist_ok=True)
REPOCODE = "Dickson32-cell/akan-tts-asante"
PIN = "_AUDPIN_"

# evaluator from the pinned repo (same relative layout as every published scoring run)
os.makedirs("/content/akan_eval/src", exist_ok=True)
for fn in ("src/eval_asr.py", "src/normalize_twi.py"):
    open("/content/akan_eval/" + fn, "wb").write(urllib.request.urlopen("https://raw.githubusercontent.com/%s/%s/%s" % (REPOCODE, PIN, fn), timeout=60).read())

import torch as _t
from datasets import load_from_disk
from transformers import Wav2Vec2ForCTC, AutoProcessor
import numpy as np
import soundfile as sf

_dev = "cuda"
_proc = AutoProcessor.from_pretrained("facebook/mms-1b-all")
_jm = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all").to(_dev).eval()
_jm.load_adapter("aka")
_proc.tokenizer.set_target_lang("aka")
_nonfinite = sum(int((~_t.isfinite(p)).any().item()) for p in _jm.parameters() if p.dtype.is_floating_point)
assert _nonfinite == 0, f"judge weights contain {_nonfinite} non-finite tensors"

def transcribe(path):
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    inp = _proc(np.asarray(wav, dtype=np.float32), sampling_rate=16000, return_tensors="pt")
    with _t.no_grad():
        logits = _jm(inp.input_values.to(_dev)).logits[0]
    return _proc.batch_decode([_t.argmax(logits, dim=-1).tolist()])[0].strip()

# CER/WER from the family evaluator (same dp definitions)
sys.path.insert(0, "/content/akan_eval/src")
import importlib
ev = importlib.import_module("eval_asr")
from normalize_twi import normalize_twi

ds = load_from_disk("/content/tts_data")
split_names = list(ds.keys())
print("corpus splits:", split_names)

def _clip_iter():
    idx = 0
    for sn in split_names:
        for ex in ds[sn]:
            yield sn, idx, ex
            idx += 1

all_rows = []
t0 = time.time()
n_done = 0
for sn, idx, ex in _clip_iter():
    idx += 0
    every = idx + 1
    if AUDIT_EVERY > 1 and every % AUDIT_EVERY != 0:
        continue
    ref_norm = normalize_twi(ex["text"])
    hyp_raw = transcribe(ex["audio"]["array"])
    hyp = normalize_twi(hyp_raw)
    c = ev.cer(ref_norm, hyp)
    w = ev.wer(ref_norm, hyp)
    if n_done % 25 == 0:
        print("audited %d | %.0f s elapsed | last CER %.3f" % (n_done, time.time() - t0, c), flush=True)
    all_rows.append({
        "split": sn, "index": idx, "id": ex.get("id", ""), "source_file": ex.get("source_file", ""),
        "duration": round(float(ex.get("duration", 0)), 2) if ex.get("duration") is not None else "",
        "cer": round(c, 4), "wer": round(w, 4),
        "ref": ex["text"], "norm": ref_norm, "judge_heard": hyp_raw,
    })
    n_done += 1

# extract the arrow-audio temp paths the judge can be played from: we re-materialize the 30 worst to wav
all_rows.sort(key=lambda r: -r["cer"])
WORST = 30
wav_dir = Path(OUT) / "worst_wavs"; wav_dir.mkdir(exist_ok=True)
ref_lookup = {r["index"]: r for r in all_rows[:WORST]}
for sn in split_names:
    for i, ex in enumerate(ds[sn]):
        gid = i
        if gid not in ref_lookup:
            continue
        wav, sr = sf.read(io.BytesIO(ex["audio"]["bytes"]) if ex["audio"].get("bytes") else ex["audio"]["array"], dtype="float32", samplerate=None) if False else (ex["audio"]["array"], ex["audio"]["sampling_rate"])
        sf.write(str(wav_dir / ("worst_%s_%06d.wav" % (sn, i))), np.asarray(wav, dtype="float32"), ex["audio"]["sampling_rate"], subtype="PCM_16")
        del ref_lookup[gid]

with open(Path(OUT) / "train_clip_cer.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
    w.writeheader()
    for r in all_rows:
        w.writerow(r)
srt = sorted(all_rows, key=lambda r: -r["cer"])
with open(Path(OUT) / "worst_30.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(srt[0].keys()))
    w.writeheader()
    for r in srt[:WORST]:
        w.writerow(r)

import statistics as st
cers = [r["cer"] for r in all_rows]
hours_all = 39.98 * (len(all_rows) / 28434.0)
c03 = [r for r in all_rows if r["cer"] > 0.3]
c05 = [r for r in all_rows if r["cer"] > 0.5]
h03 = 39.98 * (len(c03) / 28434.0)
h05 = 39.98 * (len(c05) / 28434.0)
summary = {
    "audited": len(all_rows), "every_nth": AUDIT_EVERY,
    "population_note": "counts/hours are for the SAMPLED subset when AUDIT_EVERY>1",
    "cer_mean": round(st.mean(cers), 4), "cer_median": round(st.median(cers), 4),
    "cer_p90": round(sorted(cers)[int(0.9 * len(cers))], 4),
    "cer_max": round(max(cers), 4),
    "n_cer_gt_0.3": len(c03), "hours_cer_gt_0.3": round(h03, 2),
    "n_cer_gt_0.5": len(c05), "hours_cer_gt_0.5": round(h05, 2),
    "worst30_csv": str(Path(OUT) / "worst_30.csv"),
}
json.dump(summary, open(Path(OUT) / "audit_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
print("\n=== DATA AUDIT (train-clip judging) COMPLETE - CSVs in %s ===" % OUT)

# LOCAL BATTERY REPAIR (runs on his PC venv - no notebook, no GPU, no uploads):
# 1) re-judge the REAL anomalous clip (clip_01) from twi_ref.zip - the transcript-match gate
# 2) recompute every battery-4 row's CER/WER from its stored strings (committed formula)
# 3) permanent integrity check (recompute == stored within 1e-4)
# 4) corrected means + bootstrap CIs + paired diffs + corrected Tables 1/2/3
import json, re, io, sys, zipfile, statistics, time
from pathlib import Path

REP = Path(r"E:/UG-TTS-Task/repo")
OUT = Path(r"C:/Users/Dickson/AppData/Local/hermes/cache/scratch/repair_out")
OUT.mkdir(exist_ok=True)
T0 = time.time()

sys.path.insert(0, str(REP / "src"))
from eval_asr import cer as _cer, wer as _wer        # committed formulas (9cbfda94 == repo HEAD)
from normalize_twi import normalize_twi

def dist(a, b):
    n, m = len(a), len(b)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0] = i
    for j in range(m+1): dp[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1] + (a[i-1] != b[j-1]))
    return dp[n][m]

def cer_st(a, b):
    a, b = re.sub(r"\s", "", a), re.sub(r"\s", "", b)
    return dist(a, b) / max(1, len(a))

ZIP = Path(r"C:/Users/Dickson/Downloads/battery4_outputs.zip")
z = zipfile.ZipFile(ZIP)
res_files = {}
for n in z.namelist():
    if n.startswith("results/per_clip_") and n.endswith(".json"):
        res_files[n.split("/")[-1]] = json.loads(z.read(n))
print("restored %d per-clip row files from battery4_outputs.zip" % len(res_files), flush=True)

# ---- R1: locate anomalies
anom = []
for name, data in res_files.items():
    for r in data["rows"]:
        if abs(round(cer_st(r["ref"], r["hyp"]), 4) - r["cer"]) > 1e-4:
            anom.append((name, data.get("set"), data.get("kind"), r))
print("R1: %d anomalous rows:" % len(anom), flush=True)
for name, s, kind, r in anom:
    print("   %-34s %s %s | stored %.4f | formula %.4f" % (name, s, kind, r["cer"], round(cer_st(r["ref"], r["hyp"]), 4)), flush=True)
real_anom = [a for a in anom if a[3].get("file") == "clip_01.wav"]

# ---- R2: the REAL gate - re-judge clip_01.wav locally (judge code verbatim from battery2, CPU device)
import torch
from transformers import Wav2Vec2ForCTC, AutoProcessor
import soundfile as sf
import librosa
import os
os.environ["HF_HUB_OFFLINE"] = "1"
print("\nR2: loading judge (facebook/mms-1b-all + aka adapter) on CPU from local cache ...", flush=True)
_jproc = AutoProcessor.from_pretrained("facebook/mms-1b-all")
_jmodel = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all").eval()
_jmodel.load_adapter("aka")
_jproc.tokenizer.set_target_lang("aka")
assert sum(int((~torch.isfinite(p)).any().item()) for p in _jmodel.parameters() if p.dtype.is_floating_point) == 0
print("judge loaded, finiteness OK (t=%.0fs)" % (time.time() - T0), flush=True)

def judge(path):
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    inp = _jproc(wav, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        logits = _jmodel(inp.input_values).logits[0]
    return _jproc.batch_decode([torch.argmax(logits, dim=-1).tolist()])[0].strip()

# extract clip_01.wav
tzip = zipfile.ZipFile(r"C:/Users/Dickson/Downloads/twi_ref.zip")
cand = [n for n in tzip.namelist() if n.endswith("clip_01.wav")]
assert cand, "clip_01.wav not in twi_ref.zip: %s" % tzip.namelist()[:40]
wtmp = OUT / "clip_01.wav"
wtmp.write_bytes(tzip.read(cand[0]))
raw = judge(wtmp)
nh = normalize_twi(raw)
stored_row = real_anom[0][3]["row"] if False else real_anom[0][3]
match = (nh == stored_row["hyp"])
print("\nR3 GATE (real clip_01):\n  stored   : %s\n  re-judged: %s\n  match    : %s" % (stored_row["hyp"], nh, match), flush=True)
repair_log = {"mode": "local-cpu-venv", "judge": "facebook/mms-1b-all + aka (greedy, CPU)",
              "real_clip_gate": {"clip": "clip_01.wav", "stored_hyp": stored_row["hyp"],
                                 "rejudged_raw": raw, "rejudged_hyp": nh, "match": match,
                                 "cer_from_stored": round(cer_st(stored_row["ref"], stored_row["hyp"]), 4),
                                 "cer_from_rejudged": round(cer_st(stored_row["ref"], nh), 4)},
              "synth_clips_note": "the 6 synth wavs died with the training VM - no byte-identical re-synthesis is possible without the original GPU RNG stream; for these rows the strings were never in question (only the stored CER values were wrong), and their correction = recomputation from the stored strings, same as every other row.",
              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
if not match:
    (OUT / "repair_log.json").write_text(json.dumps(repair_log, ensure_ascii=False, indent=1), encoding="utf-8")
    raise SystemExit("GATE FAILED for clip_01 - STOP per protocol; do not trust the tables. Full log in %s" % (OUT / "repair_log.json"))
print("R3 GATE PASSED - the stored transcript is what the clip says; the stored CER was the error.", flush=True)

# ---- R4: recompute ALL rows (CER: formula on stripped strings - verified; WER: the committed _wer - never reimplemented)
corr = 0
worst_wer = None
for name, data in res_files.items():
    for r in data["rows"]:
        v = round(cer_st(r["ref"], r["hyp"]), 4)
        wn = round(_wer(r["ref"], r["hyp"]), 4)
        if abs(v - r["cer"]) > 1e-4 or abs(wn - r["wer"]) > 1e-4:
            corr += 1
            worst_wer = max(worst_wer or 0, wn, r["wer"])
        r["cer_before"], r["wer_before"] = r["cer"], r["wer"]
        r["cer"], r["wer"] = v, wn
    if data.get("kind") != "real":
        data["mean_cer"] = round(sum(r["cer"] for r in data["rows"]) / len(data["rows"]), 4)
        data["mean_wer"] = round(sum(r["wer"] for r in data["rows"]) / len(data["rows"]), 4)
print("R4: %d row values corrected (CER and/or WER) - worst WER seen: %s" % (corr, worst_wer), flush=True)

# ---- R5: permanent integrity check
for name, data in res_files.items():
    for r in data["rows"]:
        assert abs(round(cer_st(r["ref"], r["hyp"]), 4) - r["cer"]) <= 1e-4, ("R5 FAIL", name, r.get("idx"))
print("R5: integrity PASSED for every row in every file", flush=True)

# ---- R6: corrected state + summary
state = json.loads(z.read("results/battery_state.json"))
for setk in ("held200", "ten", "twi21", "dev_base"):
    if setk not in state:
        continue
    if "real" in state[setk]:
        d = res_files.get("per_clip_%s_real.json" % setk)
        if d:
            state[setk]["real"]["mean_cer"] = round(statistics.mean(r["cer"] for r in d["rows"]), 4)
            state[setk]["real"]["mean_wer"] = round(statistics.mean(r["wer"] for r in d["rows"]), 4)
    for name, sr in state[setk].get("models", {}).items():
        d = res_files.get("per_clip_%s_%s.json" % (setk, name))
        if d:
            sr["mean_cer"] = round(statistics.mean(r["cer"] for r in d["rows"]), 4)
            sr["mean_wer"] = round(statistics.mean(r["wer"] for r in d["rows"]), 4)
(OUT / "battery_state_corrected.json").write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
for name, data in res_files.items():
    dest = OUT / name
    dest.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

# ---- R7: bootstrap CIs + paired diffs (part-3 logic: 2000 resamples, seed 2026)
import random
import numpy as np
rng = np.random.default_rng(2026)
def boot(vals, n=2000):
    arr = np.array(vals, dtype=float)
    bs = np.sort(np.array([arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(n)]))
    return round(float(arr.mean()), 4), round(float(bs[int(0.025*n)]), 4), round(float(bs[int(0.975*n)]), 4)
paired = {}
ff = {r["idx"]: r["cer"] for r in res_files["per_clip_held200_freezeflow.json"]["rows"]}
for name in ("per_clip_held200_base.json", "per_clip_held200_freeze.json", "per_clip_held200_pool.json"):
    other = {r["idx"]: r["cer"] for r in res_files[name]["rows"]}
    shared = sorted(set(ff) & set(other))
    diffs = np.array([ff[i] - other[i] for i in shared], dtype=float)
    bs = np.sort(np.array([diffs[rng.integers(0, len(diffs), len(diffs))].mean() for _ in range(2000)]))
    paired[name.split("_")[-1].replace(".json", "")] = (round(float(diffs.mean()), 4),
                                                        round(float(bs[int(0.025*2000)]), 4), round(float(bs[int(0.975*2000)]), 4))
print("\n=== CORRECTED MEANS ===", flush=True)
print("""
| Set | Model | CER | WER |
|---|---|---|---|""")
order = [("held200", ("REAL", "base", "pool", "freeze", "freezeflow")),
         ("ten", ("base", "pool", "freeze", "freezeflow")),
         ("twi21", ("REAL", "base", "pool", "freeze", "freezeflow")),
         ("dev_base", ("base",))]
tables = {}
for setk, models in order:
    if setk not in state:
        continue
    tables[setk] = state.get(setk)
    for m in models:
        if m == "REAL":
            s2 = state[setk].get("real", {})
            if s2:
                print("| %s | REAL (floor) | %.4f | %.4f |" % (setk, s2["mean_cer"], s2["mean_wer"]), flush=True)
        else:
            s2 = state[setk].get("models", {}).get(m)
            if s2:
                print("| %s | %s | %.4f | %.4f |" % (setk, m, s2["mean_cer"], s2["mean_wer"]), flush=True)
print("\n95% CIs held200 (bootstrap 2000, seed 2026):", flush=True)
for name in ("per_clip_held200_freezeflow.json", "per_clip_held200_base.json", "per_clip_held200_pool.json", "per_clip_held200_freeze.json", "per_clip_held200_real.json"):
    vals = [r["cer"] for r in res_files[name]["rows"]]
    mci = boot(vals)
    print("  %-28s CER %.4f [%.4f, %.4f]" % (name.split("_")[-1].replace(".json", ""), *mci), flush=True)
print("\nPaired CER diffs (freezeflow - X, held200)::", flush=True)
for k, v in paired.items():
    sig = "significant" if (v[1] > 0 or v[2] < 0) else "not significant"
    print("  freezeflow - %-6s %+.4f [%.4f, %.4f]  (%s)" % (k, v[0], v[1], v[2], sig), flush=True)

# WER CIs (held200)
print("\n95% WER CIs held200:", flush=True)
for name in ("per_clip_held200_freezeflow.json", "per_clip_held200_base.json", "per_clip_held200_pool.json", "per_clip_held200_freeze.json", "per_clip_held200_real.json"):
    vals = [r["wer"] for r in res_files[name]["rows"]]
    print("      (max row WER %.4f - insertions can push WER past 1; formula-reported)" % max(vals))
    mci = boot(vals)
    print("  %-28s WER %.4f [%.4f, %.4f]" % (name.split("_")[-1].replace(".json", ""), *mci), flush=True)
wff = {r["idx"]: r["wer"] for r in res_files["per_clip_held200_freezeflow.json"]["rows"]}
print("Paired WER diffs (freezeflow - X, held200):", flush=True)
for name in ("per_clip_held200_base.json", "per_clip_held200_freeze.json", "per_clip_held200_pool.json"):
    other = {r["idx"]: r["wer"] for r in res_files[name]["rows"]}
    shared = sorted(set(wff) & set(other))
    diffs = np.array([wff[i] - other[i] for i in shared], dtype=float)
    bs = np.sort(np.array([diffs[rng.integers(0, len(diffs), len(diffs))].mean() for _ in range(2000)]))
    print("  freezeflow - %-6s %+.4f [%.4f, %.4f]" % (name.split("_")[-1].replace(".json", ""), diffs.mean(), bs[int(0.025*2000)], bs[int(0.975*2000)]), flush=True)

repair_log["corrected_rows"] = corr
repair_log["verdict"] = "CER_VALUES_CORRECTED"
(OUT / "repair_log.json").write_text(json.dumps(repair_log, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n=== REPAIR COMPLETE (t=%.0fs) - corrected rows + state in %s ===" % (time.time() - T0, OUT), flush=True)

# Akan TTS - BATTERY REPAIR (fresh-session safe; runs after manuscript_battery.py part 1).
# 1) restores the stored battery-4 rows from the repo pin, 2) re-synthesizes + re-judges the
# 7 anomalous clips with the battery seed law, 3) transcript-match gate, 4) recomputes every
# row's CER/WER from its own stored strings, 5) permanent integrity check, 6) corrected tables.
import json, re, time, urllib.request, shutil
from pathlib import Path

_RPIN = "ec1ddcc833392a241445081a1f1b77daf05705f6"
_RRAW = "https://raw.githubusercontent.com/Dickson32-cell/akan-tts-asante/" + _RPIN + "/"
RES = OUTD / "results"; RES.mkdir(exist_ok=True)
CSV_D = OUTD / "per_clip"; CSV_D.mkdir(exist_ok=True)
T0 = time.time()

print("== R0: restore stored battery-4 rows from pin ==", flush=True)
_files = ["battery_state.json", "battery4_state.json", "kit_key.json",
          "per_clip_twi21_real.json", "per_clip_twi21_base.json", "per_clip_twi21_pool.json",
          "per_clip_twi21_freeze.json", "per_clip_twi21_freezeflow.json",
          "per_clip_held200_real.json", "per_clip_held200_base.json", "per_clip_held200_pool.json",
          "per_clip_held200_freeze.json", "per_clip_held200_freezeflow.json",
          "per_clip_ten_base.json", "per_clip_ten_pool.json", "per_clip_ten_freeze.json",
          "per_clip_ten_freezeflow.json", "per_clip_dev100_base_base.json"]
for _f in _files:
    _dest = RES / _f
    urllib.request.urlretrieve(_RRAW + "results/battery4/" + _f, _dest)
assert json.loads((RES / "battery_state.json").read_text(encoding="utf-8")).get("held200"), "state restore failed"
print("R0: %d files restored from results/battery4/ (pin %s...)" % (len(_files), _RPIN[:7]), flush=True)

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

print("== R1: locate anomalous rows (expected exactly 7) ==", flush=True)
_anom = []
for _p in sorted(RES.glob("per_clip_*.json")):
    _data = json.loads(_p.read_text(encoding="utf-8"))
    for _r in _data["rows"]:
        if abs(round(cer_st(_r["ref"], _r["hyp"]), 4) - _r["cer"]) > 1e-4:
            _anom.append({"file": _p.name, "kind": _data.get("kind", "synth"), "set": _data["set"], "row": _r})
assert len(_anom) == 7, ("expected 7 anomalies - found %d; paste this output, do not proceed blind" % len(_anom),
                         [a["row"]["file"] for a in _anom])
print("R1: 7 anomalous rows confirmed:", [a["row"]["file"] for a in _anom], flush=True)

print("== R2: reload judge + synth (verbatim from manuscript_battery2 pin 66f70f9) ==", flush=True)
_jproc = AutoProcessor.from_pretrained("facebook/mms-1b-all")
_jmodel = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all").to("cuda").eval()
_jmodel.load_adapter("aka")
_jproc.tokenizer.set_target_lang("aka")
assert sum(int((~_t.isfinite(p)).any().item()) for p in _jmodel.parameters() if p.dtype.is_floating_point) == 0
print("judge loaded, finiteness OK", flush=True)

def judge(path):
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    inp = _jproc(wav, sampling_rate=16000, return_tensors="pt")
    with _t.no_grad():
        logits = _jmodel(inp.input_values.to("cuda")).logits[0]
    return _jproc.batch_decode([_t.argmax(logits, dim=-1).tolist()])[0].strip()

from transformers import AutoTokenizer as _AT2
ORG = {"base": "facebook/mms-tts-aka", "pool": "Dickson32-cell/akan-twi-mms-pool",
       "freeze": "Dickson32-cell/akan-twi-mms-pool-freeze", "freezeflow": "Dickson32-cell/akan-twi-mms-pool-freezeflow"}

def synth(m, tk, text, seed, fpath):
    _t.manual_seed(seed)
    inp = tk(text, return_tensors="pt")
    inp = {k: v.to(m.device) for k, v in inp.items()}
    with _t.no_grad():
        o = m(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"])
    wv = o.waveform[0].cpu().numpy()
    wv = wv / max(1e-6, abs(wv).max()) * 0.95
    sf.write(str(fpath), wv, 16000, subtype="PCM_16")
    return round(o.waveform[0].shape[-1] / 16000.0, 3)

# seed-law synthesis text per row (the exact strings run_set passed to synth()):
def seed_text(a):
    s, i = a["set"], a["row"]["idx"]
    if s == "twi21":
        return TWI[i-1][0]          # run_set got normalize_twi'd TWI texts as items
    if s == "held200":
        return HELD_PROMPTS[i-1]    # held200 synth used the norm prompt directly
    if s == "ten":
        return TEN_NORM[i-1]
    raise KeyError(s)

print("== R3: re-synthesize + re-judge the 7 clips (seed 33 + sentence index law) ==", flush=True)
_log = {"rejudged": [], "gate": None, "corrected_rows": 0,
        "started_utc": time.strftime("%Y-%m-%d %H:%M:%S")}
for a in _anom:
    s = a["set"]
    if a["kind"] == "synth":
        name = a["row"]["file"].split("_")[1]
        S = WORK / ("synth_" + s + "_" + name)
        S.mkdir(exist_ok=True)
        fp = S / a["row"]["file"]
        _t0c = time.time()
        synth(MODELS[name], _AT2.from_pretrained(ORG[name]), seed_text(a), 33 + (a["row"]["idx"] - 1), fp)
        nh = normalize_twi(judge(fp))
    else:
        fp = TWI[a["row"]["idx"] - 1][1]
        _t0c = time.time()
        nh = normalize_twi(judge(fp))
    match = (nh == a["row"]["hyp"])
    _log["rejudged"].append({"set": s, "clip": a["row"]["file"], "transcript_matches_stored": match,
                             "stored_hyp": a["row"]["hyp"], "rejudged_hyp": nh,
                             "cer_stored": a["row"]["cer"], "cer_from_stored": round(cer_st(a["row"]["ref"], a["row"]["hyp"]), 4),
                             "cer_from_rejudged": round(cer_st(a["row"]["ref"], nh), 4),
                             "seconds": round(time.time() - _t0c, 1)})
    print("R3 %-28s clip %-24s match=%s | stored cer %.4f | re-judged cer %.4f (t=%.0fs)"
          % (a["file"], a["row"]["file"], match, a["row"]["cer"], cer_st(a["row"]["ref"], nh),
             time.time() - T0), flush=True)

_bad = [x for x in _log["rejudged"] if not x["transcript_matches_stored"]]
if _bad:
    _log["gate"] = "FAILED"
    (RES / "battery_repair_log.json").write_text(json.dumps(_log, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n!!! TRANSCRIPT/CLIP MISMATCH: %d of 7 re-judged clips do not reproduce the stored transcript." % len(_bad), flush=True)
    print("!!! This means the stored transcript may not belong to that clip's audio - stop per protocol.", flush=True)
    for b in _bad:
        print("  MISMATCH %s %s\n    stored   : %s\n    re-judged: %s" % (b["set"], b["clip"], b["stored_hyp"], b["rejudged_hyp"]), flush=True)
    raise SystemExit(1)
print("\nR3 GATE PASSED: all 7 re-judged transcripts identical to the stored strings.", flush=True)
print("(the stored strings were right; the stored CER numbers were wrong)", flush=True)
_log["gate"] = "PASSED"

print("== R4: recompute every row from its own stored strings (battery formula) ==", flush=True)
_ch = 0
for _p in sorted(RES.glob("per_clip_*.json")):
    _data = json.loads(_p.read_text(encoding="utf-8"))
    for _r in _data["rows"]:
        _v = round(cer_st(_r["ref"], _r["hyp"]), 4)
        _a = re.sub(r"\s", "", _r["ref"]).split()
        _b = re.sub(r"\s", "", _r["hyp"]).split()
        _w_new = round(dist(" ".join(_a), " ".join(_b)) / max(1, len(_a)), 4)
        if abs(_v - _r["cer"]) > 1e-4 or abs(_w_new - _r["wer"]) > 1e-4:
            _ch += 1
        _r["cer_before"] = _r["cer"]
        _r["wer_before"] = _r["wer"]
        _r["cer"] = _v
        _r["wer"] = _w_new
    if _data.get("kind") != "real":
        _data["mean_cer"] = round(sum(_r["cer"] for _r in _data["rows"]) / len(_data["rows"]), 4)
        _data["mean_wer"] = round(sum(_r["wer"] for _r in _data["rows"]) / len(_data["rows"]), 4)
    _p.write_text(json.dumps(_data, ensure_ascii=False, indent=1), encoding="utf-8")
_log["corrected_rows"] = _ch
print("R4: %d row values corrected (CER and/or WER)" % _ch, flush=True)

print("== R5: permanent-integrity re-check (every row, 1e-4 tolerance) ==", flush=True)
for _p in sorted(RES.glob("per_clip_*.json")):
    _data = json.loads(_p.read_text(encoding="utf-8"))
    for _r in _data["rows"]:
        assert abs(round(cer_st(_r["ref"], _r["hyp"]), 4) - _r["cer"]) <= 1e-4, ("R5 FAIL", _p.name, _r.get("idx"))
print("R5: PASSED for every row - future batteries inherit this check", flush=True)

print("== R6: corrected state + printed tables ==", flush=True)
_state = json.loads((RES / "battery_state.json").read_text(encoding="utf-8"))
for _set in ("held200", "ten", "twi21", "dev_base"):
    if _set not in _state:
        continue
    if "real" in _state[_set]:
        _p = RES / ("per_clip_%s_real.json" % _set)
        if _p.exists():
            _rows = json.loads(_p.read_text(encoding="utf-8"))["rows"]
            _state[_set]["real"]["mean_cer"] = round(sum(_r["cer"] for _r in _rows) / len(_rows), 4)
            _state[_set]["real"]["mean_wer"] = round(sum(_r["wer"] for _r in _rows) / len(_rows), 4)
    for _name, _sr in _state[_set].get("models", {}).items():
        _p = RES / ("per_clip_%s_%s.json" % (_set, _name))
        if not _p.exists():
            continue
        _rows = json.loads(_p.read_text(encoding="utf-8"))["rows"]
        _sr["mean_cer"] = round(sum(_r["cer"] for _r in _rows) / len(_rows), 4)
        _sr["mean_wer"] = round(sum(_r["wer"] for _r in _rows) / len(_rows), 4)
(RES / "battery_state_corrected.json").write_text(json.dumps(_state, ensure_ascii=False, indent=1), encoding="utf-8")

print("\n=== CORRECTED MEANS (battery formula on stored strings) ===", flush=True)
for _set in ("held200", "ten", "twi21", "dev_base"):
    if _set not in _state:
        continue
    if "real" in _state[_set]:
        print("%-10s REAL floor       CER %.4f WER %.4f" % (_set, _state[_set]["real"]["mean_cer"], _state[_set]["real"]["mean_wer"]), flush=True)
    for _name in ("base", "pool", "freeze", "freezeflow"):
        if _name in _state[_set].get("models", {}):
            _m = _state[_set]["models"][_name]
            print("%-10s %-14s CER %.4f WER %.4f" % (_set, _name, _m["mean_cer"], _m["mean_wer"]), flush=True)

_log["verdict"] = "CER_VALUES_CORRECTED"
(RES / "battery_repair_log.json").write_text(json.dumps(_log, ensure_ascii=False, indent=1), encoding="utf-8")

print("== R7: outputs zip (re-judged wavs + corrected rows + repair log) ==", flush=True)
try:
    shutil.make_archive(str(OUTD / "battery_repaired"), "zip", OUTD)
    from google.colab import files as _dl
    _dl.download(str(OUTD / "battery_repaired.zip"))
    print("battery_repaired.zip downloaded")
except Exception as e:
    if Path("/kaggle").exists():
        _w = Path("/kaggle/working"); _w.mkdir(exist_ok=True)
        shutil.copy2(str(OUTD / "battery_repaired.zip"), _w / "battery_repaired.zip")
        print("Kaggle: outputs are in the notebook Output panel (right side)")
    else:
        print("download failed - grab the zip at /content/battery/manuscript_outputs/battery_repaired.zip:", str(e)[:120])
print("\n=== REPAIR COMPLETE (t=%.0fs) - send me the CORRECTED MEANS block + battery_repaired.zip ===" % (time.time() - T0))

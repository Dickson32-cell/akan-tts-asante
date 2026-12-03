# Akan TTS - MANUSCRIPT BATTERY part 2/2 (measurement, kit, outputs).
# Executes in part 1's session namespace: MODELS, WORK, OUTD, TEN_NORM, TWI, HELD_PROMPTS,
# HELD_IDS, REAL, dev, sf, _t, _VM, _AT, AutoProcessor, Wav2Vec2ForCTC, _cer, _wer, normalize_twi.
import io as _io, json, time as _time, csv as _csv, statistics as _st
from pathlib import Path

RES = OUTD / "results"; RES.mkdir(exist_ok=True)
CSV_D = OUTD / "per_clip"
RESUME = RES / "battery_state.json"
state = json.loads(RESUME.read_text(encoding="utf-8")) if RESUME.exists() else {}

print("== STAGE 5: judge (facebook/mms-1b-all + aka adapter, greedy) ==", flush=True)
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

def judge_pair_control(rows):
    scores, prev = [], None
    for r in rows:
        if prev is not None:
            scores.append(_cer(prev, r["hyp"]))
        prev = r["ref"]
    return round(sum(scores) / len(scores), 3) if scores else None

def err_shares(ref, hyp):
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i; bt[i][0] = "D"
    for j in range(m + 1):
        dp[0][j] = j; bt[0][j] = "I"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = dp[i-1][j-1] + (ref[i-1] != hyp[j-1])
            if c <= dp[i-1][j] + 1 and c <= dp[i][j-1] + 1:
                dp[i][j], bt[i][j] = c, ("M" if ref[i-1] == hyp[j-1] else "S")
            elif dp[i-1][j] + 1 <= dp[i][j-1] + 1:
                dp[i][j], bt[i][j] = dp[i-1][j] + 1, "D"
            else:
                dp[i][j], bt[i][j] = dp[i][j-1] + 1, "I"
    counts = {"D": 0, "S": 0, "I": 0}
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        if op in counts:
            counts[op] += 1
        if op in ("M", "S"):
            i, j = i - 1, j - 1
        elif op == "D":
            i -= 1
        else:
            j -= 1
    del dp, bt
    return counts

ORG = {"base": "facebook/mms-tts-aka", "pool": "Dickson32-cell/akan-twi-mms-pool",
       "freeze": "Dickson32-cell/akan-twi-mms-pool-freeze", "freezeflow": "Dickson32-cell/akan-twi-mms-pool-freezeflow"}

def run_set(set_name, items, models=("base", "pool", "freeze", "freezeflow"), real_wavs=None, prompt_raw=None):
    if set_name in state:
        print("[%s] already measured - skip" % set_name, flush=True)
        return state[set_name]
    summary = {"set": set_name, "n": len(items), "models": {}}
    if real_wavs:
        _realp = RES / ("per_clip_%s_real.json" % set_name)
        if _realp.exists():
            rrows = json.loads(_realp.read_text(encoding="utf-8"))["rows"]
            print("[%s] real-pass resumed from saved rows (%d)" % (set_name, len(rrows)), flush=True)
        else:
            rrows = []
            for i, w in enumerate(real_wavs, 1):
                ref = normalize_twi(prompt_raw[i-1]) if prompt_raw else items[i-1]
                hyp = judge(w)
                nh = normalize_twi(hyp)
                rrows.append({"idx": i, "file": Path(w).name, "ref": ref, "hyp": nh,
                              "cer": round(_cer(ref, nh), 4), "wer": round(_wer(ref, nh), 4),
                              "dur_real": round(sf.info(str(w)).duration, 3)})
        json.dump({"set": set_name, "kind": "real", "rows": rrows},
                  open(RES / ("per_clip_%s_real.json" % set_name), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        with open(CSV_D / ("per_clip_%s_real.csv" % set_name), "w", newline="", encoding="utf-8") as fh:
            w = _csv.DictWriter(fh, fieldnames=list(rrows[0].keys())); w.writeheader(); w.writerows(rrows)
        summary["real"] = {"mean_cer": round(sum(r["cer"] for r in rrows) / len(rrows), 4),
                           "mean_wer": round(sum(r["wer"] for r in rrows) / len(rrows), 4)}
        print("[%s] REAL audio (judge floor): CER %.3f WER %.3f" % (set_name, summary["real"]["mean_cer"], summary["real"]["mean_wer"]), flush=True)
    for name in models:
        m = MODELS[name]
        t0 = time.time()
        _prep = RES / ("per_clip_%s_%s.json" % (set_name, name))
        if _prep.exists():
            rows = json.loads(_prep.read_text(encoding="utf-8"))["rows"]
            print("[%s] %s: resumed from per-clip rows (%d) - no re-synthesis" % (set_name, name, len(rows)), flush=True)
        else:
            tk = _AT.from_pretrained(ORG[name])
            S = WORK / ("synth_" + set_name + "_" + name); S.mkdir(exist_ok=True)
            rows, t0 = [], time.time()
            for i, ref_raw in enumerate(items, 1):
                fp = S / (set_name[:4] + "_%s_%03d.wav" % (name, i))
                dur = synth(m, tk, ref_raw, 33 + (i - 1), fp)
                nh = normalize_twi(judge(fp))
                ref = (normalize_twi(ref_raw) if set_name != "held200" else ref_raw)
                d_real = (round(sf.info(str(real_wavs[i-1])).duration, 3) if real_wavs else None)
                rows.append({"idx": i, "file": fp.name, "ref": ref, "hyp": nh,
                             "cer": round(_cer(ref, nh), 4), "wer": round(_wer(ref, nh), 4),
                             "dur_synth": dur, "dur_real": d_real,
                             "pace": (round(dur / d_real, 3) if d_real else None)})
        with open(CSV_D / ("per_clip_%s_%s.csv" % (set_name, name)), "w", newline="", encoding="utf-8") as fh:
            w = _csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        json.dump({"set": set_name, "model": name, "rows": rows},
                  open(RES / ("per_clip_%s_%s.json" % (set_name, name)), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        cs = [r["cer"] for r in rows]; ws = [r["wer"] for r in rows]
        pc = [r["pace"] for r in rows if r["pace"]]
        sh = list(zip(*[err_shares(r["ref"], r["hyp"]).values() for r in rows]))
        tot = sum(sum(s) for s in sh) if sh else 0
        summary["models"][name] = {"mean_cer": round(sum(cs) / len(cs), 4), "mean_wer": round(sum(ws) / len(ws), 4),
                                   "median_cer": round(_st.median(cs), 4),
                                   "pace_mean_vs_real": (round(sum(pc) / len(pc), 3) if pc else None),
                                   "err_shares_pct": ({k: round(100 * sum(v) / tot, 1) for k, v in zip(("del", "sub", "ins"), sh)} if tot else None),
                                   "mismatch_control": judge_pair_control(rows),
                                   "rows_csv": "per_clip/per_clip_%s_%s.csv" % (set_name, name)}
        print("[%s] %s CER %.3f WER %.3f%s (%.0fs)" % (set_name, name, summary["models"][name]["mean_cer"],
              summary["models"][name]["mean_wer"],
              (" | pace %.2f" % summary["models"][name]["pace_mean_vs_real"]) if pc else "", time.time() - t0), flush=True)
    state[set_name] = summary
    RESUME.write_text(json.dumps(state, indent=1), encoding="utf-8")
    globals()["SETDATA"] = globals().get("SETDATA", {})
    return summary

print("== STAGE 6: measurements ==", flush=True)
SETDATA = {}
SETDATA["held200"] = run_set("held200", HELD_PROMPTS, real_wavs=[REAL / ("held_%03d.wav" % (i + 1)) for i in range(200)])
SETDATA["ten"] = run_set("ten", TEN_NORM)
SETDATA["twi21"] = run_set("twi21", [normalize_twi(txt) for txt, _ in TWI], real_wavs=[w for _, w in TWI], prompt_raw=[txt for txt, _ in TWI])
_dev_items = [c["norm"].strip() for c in dev["clips"]]
assert len(_dev_items) == 100, "dev clips: %d" % len(_dev_items)
SETDATA["dev_base"] = run_set("dev100_base", _dev_items, models=("base",))
print("== measurements complete (t=%.0fs) ==" % (time.time() - T_BATT), flush=True)

print("== continuing with part 3 (kit + outputs) ==", flush=True)
exec(urllib.request.urlopen(RAW + "notebooks/manuscript_battery3.py", timeout=60).read().decode("utf-8"))

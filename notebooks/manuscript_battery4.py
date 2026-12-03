# Akan TTS - MANUSCRIPT BATTERY part 4/4: speaker similarity + simple-norm re-score + kit shuffle fix.
# Reuses every artifact from parts 1-3 in the same session namespace:
#   MODELS, WORK, OUTD, RES, CSV_D, TEN_NORM, TWI, HELD_PROMPTS, HELD_IDS, REAL,
#   sf, _t (torch), json, Path, shutil, _cer, _wer, normalize_twi, PIN.
# No synthesis, no model-repo changes; the GitHub commit happens from the operator's PC via the outputs zip.
import io, json, time, re, shutil, random as _random, csv as _csv
from pathlib import Path
import numpy as _np

RES = OUTD / "results"
B4 = RES / "battery4_state.json"
state4 = json.loads(B4.read_text(encoding="utf-8")) if B4.exists() else {}
MD = OUTD / "manuscript_inputs.md"
RNG = _np.random.default_rng(2026)

def _strip_section(text, title):
    i = text.find(title)
    if i < 0:
        return text
    j = text.find("\n## ", i + 1)
    return (text[:i] + (text[j + 1:] if j > 0 else text[i:]))

# ---------- JOB 1: speaker similarity (held-out 200, WavLM x-vector) ----------
if "spk" in state4:
    print("[spk] already measured - skip", flush=True)
else:
    print("== JOB 1: WavLM x-vector speaker similarity (held-out 200) ==", flush=True)
    from transformers import WavLMForXVector, Wav2Vec2FeatureExtractor
    _fe = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    _xv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to("cuda").eval()

    def emb(path):
        wav, sr = sf.read(str(path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        inp = _fe(wav, sampling_rate=16000, return_tensors="pt")
        with _t.no_grad():
            e = _xv(inp.input_values.to("cuda")).embeddings[0]
        e = e / e.norm(p=2)
        return e.cpu().numpy()

    t0 = time.time()
    real_e = [emb(REAL / ("held_%03d.wav" % (i + 1))) for i in range(200)]
    sys_e = {}
    for name in ("base", "pool", "freeze", "freezeflow"):
        S = WORK / ("synth_held200_" + name)
        sys_e[name] = [emb(S / ("held_%s_%03d.wav" % (name, i + 1))) for i in range(200)]
    print("embeddings: %d real + %d synth (%.0fs)" % (len(real_e), sum(len(v) for v in sys_e.values()), time.time() - t0), flush=True)

    def cosv(a, b):
        return float(_np.dot(a, b))

    sims = {n: [cosv(sys_e[n][i], real_e[i]) for i in range(200)] for n in sys_e}
    ceil = [cosv(real_e[i], real_e[(i + 1) % 200]) for i in range(200)]

    def cid_ci(vals):
        a = _np.asarray(vals, dtype=float)
        bs = sorted(float(v) for v in a[RNG.integers(0, len(a), size=(2000, len(a)))].mean(axis=1))
        return round(bs[50], 4), round(bs[1949], 4)

    spk = {"model": "microsoft/wavlm-base-plus-sv (WavLMForXVector)", "n": 200,
           "ceiling_real_vs_real_adjacent": {"mean": round(float(_np.mean(ceil)), 4),
                                             "median": round(float(_np.median(ceil)), 4)}}
    lo, hi = cid_ci(ceil)
    spk["ceiling_real_vs_real_adjacent"]["ci95"] = [lo, hi]
    for n in sims:
        lo, hi = cid_ci(sims[n])
        spk[n] = {"mean": round(float(_np.mean(sims[n])), 4),
                  "median": round(float(_np.median(sims[n])), 4), "ci95": [lo, hi]}
    pairs = []
    for other in ("base", "freeze", "pool"):
        d = [sims["freezeflow"][i] - sims[other][i] for i in range(200)]
        a = _np.asarray(d)
        bs = sorted(float(v) for v in a[RNG.integers(0, len(a), size=(2000, len(a)))].mean(axis=1))
        lo, hi = bs[50], bs[1949]
        mid = float(_np.mean(d))
        pairs.append("freezeflow - %s: %+.4f  95%% CI [%+.4f, %+.4f]  (%s)"
                     % (other, mid, lo, hi, "significant" if (lo > 0 or hi < 0) else "not significant"))
    spk["paired_freezeflow"] = pairs
    for n in sims:
        with open(CSV_D / ("spk_sim_held200_%s.csv" % n), "w", newline="", encoding="utf-8") as fh:
            w = _csv.writer(fh)
            w.writerow(["idx", "clip", "cosine_vs_real_same_sentence"])
            for i in range(200):
                w.writerow([i + 1, "held_%03d.wav" % (i + 1), round(float(sims[n][i]), 4)])
    with open(CSV_D / "spk_sim_held200_ceiling.csv", "w", newline="", encoding="utf-8") as fh:
        w = _csv.writer(fh)
        w.writerow(["pair", "cosine_real_vs_real"])
        for i in range(200):
            w.writerow(["held_%03d vs held_%03d" % (i + 1, (i % 200) + 1 + 0 * 0), round(float(ceil[i]), 4)])
    state4["spk"] = spk
    B4.write_text(json.dumps(state4, indent=1), encoding="utf-8")
    print("spk done:", {k: spk[k]["mean"] for k in ("base", "pool", "freeze", "freezeflow")},
          "| ceiling:", spk["ceiling_real_vs_real_adjacent"]["mean"], flush=True)

# ---------- JOB 2: simple-normaliser re-score from existing transcripts ----------
def simple_norm(s):
    s = s.lower()
    s = re.sub(r"[^\w\sɛɔ']", " ", s)
    return re.sub(r"\s+", " ", s).strip()

if "simple_rescore" in state4:
    print("[simple] already scored - skip", flush=True)
else:
    print("== JOB 2: simple-normaliser re-score (transcripts reused) ==", flush=True)
    simple = {}
    for set_name, items in (("ten", TEN_NORM), ("twi21", [normalize_twi(t) for t, _ in TWI])):
        simple[set_name] = {"models": {}}
        for name in ("base", "pool", "freeze", "freezeflow"):
            rows = json.loads((RES / ("per_clip_%s_%s.json" % (set_name, name))).read_text(encoding="utf-8"))["rows"]
            srows = []
            for r in rows:
                sref, shyp = simple_norm(r["ref"]), simple_norm(r["hyp"])
                srows.append({"idx": r["idx"], "ref": sref, "hyp": shyp,
                              "cer": round(_cer(sref, shyp), 4), "wer": round(_wer(sref, shyp), 4)})
            cs = [r["cer"] for r in srows]; ws = [r["wer"] for r in srows]
            simple[set_name]["models"][name] = {"simple_cer": round(sum(cs) / len(cs), 4),
                                                "simple_wer": round(sum(ws) / len(ws), 4)}
            with open(CSV_D / ("rescore_simple_%s_%s.csv" % (set_name, name)), "w", newline="", encoding="utf-8") as fh:
                w = _csv.DictWriter(fh, fieldnames=list(srows[0].keys())); w.writeheader(); w.writerows(srows)
        simple[set_name]["normalize_twi"] = {n: {"cer": state[set_name]["models"][n]["mean_cer"],
                                                 "wer": state[set_name]["models"][n]["mean_wer"]}
                                             for n in state[set_name]["models"]}
        print("[simple-%s]" % set_name, {n: simple[set_name]["models"][n]["simple_cer"] for n in simple[set_name]["models"]}, flush=True)
    state4["simple_rescore"] = simple
    B4.write_text(json.dumps(state4, indent=1), encoding="utf-8")

# ---------- JOB 3: listening kit rebuild (global shuffle, blind) ----------
print("== JOB 3: kit rebuild (global shuffle) ==", flush=True)
KIT = WORK / "listening_kit2"
shutil.rmtree(KIT, ignore_errors=True)
KIT.mkdir(exist_ok=True)
_seed = 424242
rngpy = _random.Random(_seed)
SYSTEM_DIRS = {"held200": {s: WORK / ("synth_held200_" + s) for s in ("base", "freezeflow")},
               "twi21": {s: WORK / ("synth_twi21_" + s) for s in ("base", "freezeflow")}}
held_pick = sorted(_random.Random(2026).sample(range(200), 20))

def src_wav(set_name, system, idx0):
    if system == "real":
        return (REAL / ("held_%03d.wav" % (idx0 + 1))) if set_name == "held200" else TWI[idx0][1]
    return SYSTEM_DIRS[set_name][system] / (set_name[:4] + "_%s_%03d.wav" % (system, idx0 + 1))

job = []
for i in held_pick:
    job += [("held200", s, i) for s in ("base", "freezeflow", "real")]
for i in range(21):
    job += [("twi21", s, i) for s in ("base", "freezeflow", "real")]
assert len(job) == 123, len(job)
rngpy.shuffle(job)
key_rows, sheet_rows, word_rows = [], [], []
for counter, (set_name, system, idx0) in enumerate(job, 1):
    rid = "L%03d" % counter
    shutil.copy2(src_wav(set_name, system, idx0), KIT / (rid + ".wav"))
    ref_txt = HELD_PROMPTS[idx0] if set_name == "held200" else TWI[idx0][0]
    key_rows.append({"clip_id": rid, "set": set_name, "idx": idx0 + 1, "system": system})
    sheet_rows.append({"clip_id": rid, "naturalness_1_to_5": "", "words_heard_wrong": ""})
    for wi, wd in enumerate(ref_txt.split(), 1):
        word_rows.append({"clip_id": rid, "word_index": wi, "word": wd, "correct": ""})
with open(KIT / "rating_sheet.csv", "w", newline="", encoding="utf-8") as fh:
    w = _csv.DictWriter(fh, fieldnames=list(sheet_rows[0].keys())); w.writeheader(); w.writerows(sheet_rows)
with open(KIT / "word_checklist.csv", "w", newline="", encoding="utf-8") as fh:
    w = _csv.DictWriter(fh, fieldnames=list(word_rows[0].keys())); w.writeheader(); w.writerows(word_rows)
(KIT / "README.txt").write_text(
    "You will hear 123 short clips in Twi.\n"
    "For EACH clip, in rating_sheet.csv: rate how natural it sounds from 1 (unnatural) to 5 (fully natural).\n"
    "Then, in word_checklist.csv, find the clip and mark each word correct (y) or wrong (n).\n"
    "Answer independently; do not discuss the clips with other listeners until everyone has finished.\n",
    encoding="utf-8")
json.dump({"seed": _seed, "note": "shuffled globally; key kept out of the listener zip", "key": key_rows},
          open(OUTD / "kit_key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
shutil.make_archive(str(OUTD / "listening_kit_blind"), "zip", KIT)
print("kit rebuilt: 123 clips, shuffled with seed %d (key OUTSIDE the zip)" % _seed, flush=True)

# ---------- append sections to manuscript_inputs.md ----------
spk_c = spk["ceiling_real_vs_real_adjacent"]
spk_tbl = ("## 4) Speaker similarity (held-out 200)\n\n"
           "Model: microsoft/wavlm-base-plus-sv (WavLMForXVector), 16 kHz. Similarity = cosine between the\n"
           "x-vector of the synthesised clip and that of the REAL narrator recording of the SAME sentence.\n"
           "Ceiling row = real-vs-real similarity between two DIFFERENT held-out clips of the same narrator\n"
           "(adjacent pairs) - the same-speaker band model scores are read against.\n"
           "Note: twi_ref similarity is NOT meaningful (different speaker from the training narrator) and is not reported.\n\n"
           "| model | mean | median | 95%% CI |\n|---|---|---|---|\n"
           "| REAL vs REAL (adjacent, ceiling) | %.4f | %.4f | [%.4f, %.4f] |\n"
           % (spk_c["mean"], spk_c["median"], spk_c["ci95"][0], spk_c["ci95"][1]))
for n in ("base", "pool", "freeze", "freezeflow"):
    d = spk[n]
    spk_tbl += "| %s | %.4f | %.4f | [%.4f, %.4f] |\n" % (n, d["mean"], d["median"], d["ci95"][0], d["ci95"][1])
spk_tbl += ("\nPaired differences (positive = freezeflow MORE narrator-like):\n"
            + "\n".join("- " + p for p in spk["paired_freezeflow"]) + "\n")

sim_tbl = ["## 6) Normaliser comparison (simple vs normalize_twi)",
           "Same transcripts re-scored under both normalisers (applied to reference AND transcript).", ""]
for set_name, label in (("ten", "10 unseen prompts (model-card set)"), ("twi21", "21 native everyday sentences (twi_ref)")):
    s = state4["simple_rescore"][set_name]
    sim_tbl.append("### " + label)
    sim_tbl.append("| model | CER simple | CER normalize_twi | WER simple | WER normalize_twi |")
    sim_tbl.append("|---|---|---|---|---|")
    for n in ("base", "pool", "freeze", "freezeflow"):
        a = s["models"][n]; b = s["normalize_twi"][n]
        sim_tbl.append("| %s | %.4f | %.4f | %.4f | %.4f |" % (n, a["simple_cer"], b["cer"], a["simple_wer"], b["wer"]))
    sim_tbl.append("")
sim_tbl = "\n".join(sim_tbl) + "\n"

md_text = MD.read_text(encoding="utf-8")
md_text = _strip_section(md_text, "## 4) Speaker similarity")
md_text = _strip_section(md_text, "## 6) Normaliser comparison")
md_text = md_text.rstrip() + "\n\n" + spk_tbl + "\n" + sim_tbl
MD.write_text(md_text, encoding="utf-8")
print("manuscript_inputs.md updated: sections 4 + 6 appended", flush=True)

# ---------- outputs zip ----------
shutil.make_archive(str(WORK / "battery4_outputs"), "zip", OUTD)
ZIP4 = str(WORK / "battery4_outputs.zip")
try:
    from google.colab import files as _dl
    _dl.download(ZIP4)
    print("battery4_outputs.zip downloaded")
except Exception as e:
    if Path("/kaggle").exists():
        _w = Path("/kaggle/working"); _w.mkdir(exist_ok=True)
        shutil.copy2(ZIP4, _w / "battery4_outputs.zip")
        shutil.copytree(str(OUTD), str(_w / "battery4_outputs"), dirs_exist_ok=True)
        print("Kaggle: grab battery4_outputs.zip from the Output panel")
    else:
        print("auto-download failed - grab", ZIP4)
print("=== BATTERY PART 4 COMPLETE - sections 4 and 6 appended, kit rebuilt blind ===")

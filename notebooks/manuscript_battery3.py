# Akan TTS - MANUSCRIPT BATTERY part 3/3: listening kit + manuscript_inputs.md + outputs zip.
# Executes after part 2 in the same session namespace.
import random as _random
print("== STAGE 7: listening-test kit ==", flush=True)
_random.seed(2026)
KIT = WORK / "listening_kit"; shutil.rmtree(KIT, ignore_errors=True); KIT.mkdir(exist_ok=True)
held_pick = sorted(_random.sample(range(200), 20))
key_rows, sheet_rows, word_rows = [], [], []
rid_map = {}
counter = 0
for set_name, picks, real_src in (("held200", held_pick, REAL), ("twi21", list(range(21)), WORK / "twi_ref" / "twi_ref" / "clips")):
    for idx0 in picks:
        for system in ("base", "freezeflow", "real"):
            counter += 1
            rid = "L%03d" % counter
            key_rows.append({"clip_id": rid, "set": set_name, "idx": idx0 + 1, "system": system})
rid_map_done = counter
print("(kit clip copy stage)", flush=True)
SYSTEM_DIRS = {"held200": {s: WORK / ("synth_held200_" + s) for s in ("base", "freezeflow")},
               "twi21": {s: WORK / ("synth_twi21_" + s) for s in ("base", "freezeflow")}}
def _src_wav(set_name, system, idx0):
    if system == "real":
        return (REAL / ("held_%03d.wav" % (idx0 + 1))) if set_name == "held200" else TWI[idx0][1]
    return SYSTEM_DIRS[set_name][system] / (set_name[:4] + "_%s_%03d.wav" % (system, idx0 + 1))
order = list(key_rows)
_random.shuffle(order)
clip_rows, wrows = [], []
for kr in order:
    src = _src_wav(kr["set"], kr["system"], kr["idx"] - 1)
    ref_txt = HELD_PROMPTS[kr["idx"] - 1] if kr["set"] == "held200" else TWI[kr["idx"] - 1][0]
    shutil.copy2(src, KIT / (kr["clip_id"] + ".wav"))
    words = ref_txt.split()
    clip_rows.append({"clip_id": kr["clip_id"], "naturalness_1_to_5": "", "words_heard_wrong": ""})
    for wi, wd in enumerate(words, 1):
        wrows.append({"clip_id": kr["clip_id"], "word_index": wi, "word": wd, "correct": ""})
import csv as _csv2
with open(KIT / "rating_sheet.csv", "w", newline="", encoding="utf-8") as fh:
    w = _csv2.DictWriter(fh, fieldnames=list(clip_rows[0].keys())); w.writeheader(); w.writerows(clip_rows)
with open(KIT / "word_checklist.csv", "w", newline="", encoding="utf-8") as fh:
    w = _csv2.DictWriter(fh, fieldnames=list(wrows[0].keys())); w.writeheader(); w.writerows(wrows)
(KIT / "README.txt").write_text(
    "Listening test clips - randomly ordered, systems not identified.\n"
    "For each clip: rate naturalness 1-5 in rating_sheet.csv, then mark each word\n"
    "correct (y) or wrong (n) in word_checklist.csv (the reference text is in the\n"
    "word list order per clip). Do not try to guess which system made which clip.\n", encoding="utf-8")
json.dump(key_rows, open(OUTD / "kit_key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("kit: %d clips, %d rating rows, %d word rows" % (counter, len(clip_rows), len(wrows)), flush=True)

print("== STAGE 8: manuscript_inputs.md ==", flush=True)
def fmt_row(s, name):
    d = s["models"][name]
    return "| %s | %.3f | %.3f | %s | %s | %s |" % (name, d["mean_cer"], d["mean_wer"],
        ("%.2f" % d["pace_mean_vs_real"]) if d.get("pace_mean_vs_real") else "-",
        ("%s/%s/%s" % (d["err_shares_pct"]["del"], d["err_shares_pct"]["sub"], d["err_shares_pct"]["ins"])) if d.get("err_shares_pct") else "-",
        d["mismatch_control"] if d.get("mismatch_control") is not None else "-")

def boot_rows(s):
    import numpy as _np
    out = []
    keys = [r for r in ["base", "pool", "freeze", "freezeflow"] if r in s["models"]]
    pers = {}
    for k in keys:
        j = json.load(open(RES / ("per_clip_%s_%s.json" % (s["set"], k)), encoding="utf-8"))
        pers[k] = {x["idx"]: x["cer"] for x in j["rows"]}
    rng = _np.random.default_rng(2026)
    n = len(s["items"]) if "items" in s else s["n"]
    for k in keys:
        vals = list(pers[k].values())
        bs = sorted(float(rng.choice(vals, size=len(vals), replace=True).mean()) for _ in range(2000))
        out.append((k, bs[int(0.025 * 2000)], bs[int(0.975 * 2000)]))
    # paired: freezeflow vs others (shared idx)
    pairs = []
    if "freezeflow" in keys:
        ff = pers["freezeflow"]
        for k in keys:
            if k in ("base", "freeze", "pool"):
                shared = sorted(set(pers[k]) & set(ff))
                diffs = [ff[i] - pers[k][i] for i in shared]
                _arr = _np.array(diffs)
                _bs = sorted(float(v) for v in _arr[rng.integers(0, len(diffs), size=(2000, len(diffs)))].mean(axis=1))
                lo, hi = _bs[int(0.025 * 2000)], _bs[int(0.975 * 2000)]
                mid = sum(diffs) / len(diffs)
                pairs.append("freezeflow - %s: %+.3f  95%% CI [%+.3f, %+.3f]  (%s)" % (k, mid, lo, hi, "significant" if lo > 0 or hi < 0 else "not significant"))
    return out, pairs

md = ["# results/manuscript_inputs.md", "",
      "All numbers from this battery session (single judge, single synth seed law).",
      "Judge: facebook/mms-1b-all + aka adapter, greedy. Synthesis: seed = 33 + sentence",
      "index, noise_scale 0.667 (each model's own config), speaking_rate 1.0,",
      "normalize_twi applied to reference and transcript. CER/WER = src/eval_asr.py formulas.", ""]
def add_table(title, s, note=None):
    md.append("## " + title)
    if note:
        md.append(note)
    md.append("| model | CER | WER | pace (synth/real) | del/sub/ins % | mismatch ctrl |")
    md.append("|---|---|---|---|---|---|")
    for k in [r for r in ("real", "base", "pool", "freeze", "freezeflow") if r in s.get("models", {}) or r == "real" and "real" in s]:
        if k == "real":
            md.append("| REAL audio (judge floor) | %.3f | %.3f | - | - | - |" % (s["real"]["mean_cer"], s["real"]["mean_wer"]))
        else:
            md.append(fmt_row(s, k))
    cis, pairs = boot_rows(s)
    md.append("")
    md.append("95% bootstrap CIs (2,000 resamples, seed 2026):")
    for k, lo, hi in cis:
        md.append("- %s: [%.3f, %.3f]" % (k, lo, hi))
    if pairs:
        md.append("")
        md.append("Paired CER differences (negative = freezeflow better):")
        md.extend("- " + p for p in pairs)
    md.append("")
    return

for label, key, note in [
    ("1) 200-clip held-out split (all four models)", "held200",
     "References: real narrator recordings reserved from training. Judge floor = the models row 'REAL audio'."),
    ("2) 10 unseen prompts (model-card set)", "ten",
     "The model-card prompt set, refs in normalized form (verified against the repo raw set)."),
    ("3) 21 native everyday sentences (twi_ref)", "twi21",
     "Native-recorded references (the operator's voice). Replaces the earlier session table with per-clip CSVs."),
    ("4) 100-clip dev split - base model only", "dev_base",
     "Comparable with the freezeflow sweep protocol (norm-text refs); base-only per the brief."),
]:
    if key in state:
        add_table(label, state[key], note)
md.append("## 5) Pending rows")
md.append("- freezedec (decoder-only run): " + ("PENDING - training not run in this session; add its row after the run." if "freezedec" not in state else "measured."))
md.append("- Data audit Part B: completed earlier (docs/data_audit.md in the code repo) - carried into the paper from there.")
md.append("- Terminology note: earlier artifacts labelled Table B 'Bible-style'; that set is the 10 unseen prompts (model-card set). This file uses the corrected label.")
md.append("")
md.append("Provenance: eval engine + scoring formulas = src/eval_asr.py at commit "
          + PIN + "; synthesis via VitsModel with per-model config noise; per-clip CSVs in per_clip/; state JSON = results/battery_state.json.")
(OUTD / "manuscript_inputs.md").write_text("\n".join(md), encoding="utf-8")
print("manuscript_inputs.md written", flush=True)

print("== STAGE 9: outputs zip ==", flush=True)
KZIP = KIT  # kit folder stays out of the outputs zip (listeners' blind)
shutil.make_archive(str(OUTD / "listening_kit"), "zip", KIT)
shutil.make_archive(str(WORK / "manuscript_battery_outputs"), "zip", OUTD)
ZIP = str(WORK / "manuscript_battery_outputs.zip")
try:
    from google.colab import files as _dl
    _dl.download(ZIP)
    print("outputs zip downloaded")
except Exception as e:
    if Path("/kaggle").exists():
        from shutil import copy2 as _c2, copytree as _ct
        _w = Path("/kaggle/working"); _w.mkdir(exist_ok=True)
        _ct(str(OUTD), str(_w / "manuscript_outputs"), dirs_exist_ok=True)
        _c2(ZIP, _w / "manuscript_battery_outputs.zip")
        _ct(str(KIT), str(_w / "listening_kit"), dirs_exist_ok=True)
        print("Kaggle: outputs landed in /kaggle/working - use the notebook's Output panel (right side) to download")
    else:
        print("auto-download failed (grab the file from /content):", str(e)[:120])
print("\n=== BATTERY COMPLETE - headline numbers above + manuscript_inputs.md in the zip ===")

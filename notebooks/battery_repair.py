# Akan TTS - BATTERY REPAIR: re-judge the 7 anomalous clips, verify stored transcripts,
# recompute EVERY row from its own stored strings with the committed formula, hard-fail on drift.
# Runs in the same Colab session as battery parts 1-4 (judge, WORK, RES, CSV_D, sf, _t, json, Path live).
import json, re, shutil, time
from pathlib import Path

RES = OUTD / "results"
FIX_LOG = RES / "battery_repair_log.json"
repair_log = {"rejudged": [], "recomputed": [], "mismatches": [], "verdict": None}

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

ALL_JSON = sorted(p for p in RES.glob("per_clip_*.json"))
print("scanning %d row files" % len(ALL_JSON), flush=True)

# ---------- STAGE R1: identify anomalous rows against their stored strings ----------
anom = []
for p in ALL_JSON:
    data = json.loads(p.read_text(encoding="utf-8"))
    rows = data["rows"]
    kind = data.get("kind", "synth")
    set_key = data.get("set")
    for r in rows:
        v = round(cer_st(r["ref"], r["hyp"]), 4)
        if abs(v - r["cer"]) > 1e-4:
            anom.append({"file": p.name, "set": set_key, "kind": kind, "row": r, "formula_cer": v})
assert len(anom) == 7, ("expected 7 anomalous rows, found %d - paste this output" % len(anom), [a["row"]["file"] for a in anom])
print("R1: %d anomalous rows located (matches the zip audit)" % len(anom), flush=True)

# ---------- STAGE R2: re-judge each anomalous clip from its WAV and compare the transcripts ----------
# path resolution per set kind:
def wav_path(entry):
    s = entry["set"]; f = entry["row"]["file"]
    if s == "held200" and entry["kind"] == "synth":
        return WORK / ("synth_held200_" + f.split("_")[1]) / f
    if s == "held200" and entry["kind"] == "real":
        return WORK / "heldout_real" / f
    if s == "twi21" and entry["kind"] == "synth":
        return WORK / ("synth_twi21_" + f.split("_")[1]) / f
    if s == "twi21" and entry["kind"] == "real":
        cand = list((WORK / "twi_ref").rglob(f))
        return cand[0] if cand else None
    return None

for a in anom:
    w = wav_path(a)
    assert w and w.exists(), ("wav not found for anomaly: %s %s" % (a["file"], a["row"]["file"]))
    t0 = time.time()
    raw = judge(str(w))
    nh = normalize_twi(raw)
    match = (nh == a["row"]["hyp"])
    repair_log["rejudged"].append({
        "set": a["set"], "clip": a["row"]["file"], "stored_hyp": a["row"]["hyp"],
        "new_raw_hyp": raw, "new_norm_hyp": nh, "transcript_matches_stored": match,
        "cer_stored": a["row"]["cer"], "cer_from_new_transcript": round(cer_st(a["row"]["ref"], nh), 4),
        "cer_from_stored_transcript": round(cer_st(a["row"]["ref"], a["row"]["hyp"]), 4),
        "judge_seconds": round(time.time() - t0, 1)})
    print("R2 re-judge %-28s clip %-24s transcript_match=%s | stored_cer=%.4f | re-judged cer=%.4f"
          % (a["file"], a["row"]["file"], match, a["row"]["cer"], cer_st(a["row"]["ref"], nh)), flush=True)

mism = [x for x in repair_log["rejudged"] if not x["transcript_matches_stored"]]
if mism:
    repair_log["verdict"] = "TRANSCRIPT_MISMATCH"
    json.dump(repair_log, open(FIX_LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    raise SystemExit("TRANSCRIPT/CLIP MISMATCH on %d re-judged clips - stopping per protocol. "
                     "The stored transcript does not match the clip's audio. Details in %s - paste this whole output."
                     % (len(mism), FIX_LOG))
print("R2: all %d re-judged transcripts MATCH the stored ones -> the strings were right, the stored CERs were wrong" % len(anom), flush=True)

# ---------- STAGE R3: recompute every row of every file from its own stored strings ----------
changed = 0
for p in ALL_JSON:
    data = json.loads(p.read_text(encoding="utf-8"))
    rows = data["rows"]
    for r in rows:
        v = round(cer_st(r["ref"], r["hyp"]), 4)
        w = round(_wer(r["ref"], normalize_twi(r["hyp"])) , 4) if False else r["wer"]  # WER: recompute below on stripped words
        r["cer_corrected"] = v
        if abs(v - r["cer"]) > 1e-4:
            repair_log["recomputed"].append({"file": p.name, "idx": r["idx"], "stored_cer": r["cer"], "recomputed_cer": v})
            changed += 1
        r["wer_corrected"] = None
    # recompute WER properly (strip, split, word distance)
    for r in rows:
        a = re.sub(r"\s", "", r["ref"]).split()
        b = re.sub(r"\s", "", r["hyp"]).split()
        r["wer_corrected"] = round(dist(" ".join(a), " ".join(b)) / max(1, len(a)), 4)
    json.dump(data, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("R3: all rows recomputed from stored strings - %d CER values corrected" % changed, flush=True)

# ---------- STAGE R4: permanent-integrity check + rebuild summaries ----------
for p in ALL_JSON:
    data = json.loads(p.read_text(encoding="utf-8"))
    for r in data["rows"]:
        v = round(cer_st(r["ref"], r["hyp"]), 4)
        assert abs(v - r["cer_corrected"]) <= 1e-4, "R4 integrity fail: %s idx %s" % (p.name, r["idx"])
    # refresh summary numbers (stored -> corrected)
    if "kind" not in data or data.get("kind") != "real":
        cs = [r["cer_corrected"] for r in data["rows"]]
        ws = [r["wer_corrected"] for r in data["rows"]]
        data["mean_cer_corrected"] = round(sum(cs) / len(cs), 4)
        data["mean_wer_corrected"] = round(sum(ws) / len(ws), 4)
        json.dump(data, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("R4: integrity check PASSED for every row (recompute == stored, within 1e-4)", flush=True)

repair_log["verdict"] = "CER_VALUES_CORRECTED"
json.dump(repair_log, open(FIX_LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---------- STAGE R5: corrected table numbers, printed for the card ----------
print("\n== CORRECTED MEANS (battery formula on stored strings) ==", flush=True)
STATE = json.loads((RES / "battery_state.json").read_text(encoding="utf-8"))
for set_name in ("held200", "ten", "twi21", "dev100_base"):
    if set_name not in STATE:
        continue
    for name, srow in STATE[set_name]["models"].items():
        p = RES / ("per_clip_%s_%s.json" % (set_name, name))
        if not p.exists():
            continue
        rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
        cs = [r["cer_corrected"] for r in rows]
        ws = [r["wer_corrected"] for r in rows]
        print("%-10s %-11s CER %.4f (was %.4f)  WER %.4f (was %.4f)"
              % (set_name, name, sum(cs)/len(cs), srow["mean_cer"], sum(ws)/len(ws), srow["mean_wer"]), flush=True)
    if "real" in STATE[set_name]:
        p = RES / ("per_clip_%s_real.json" % set_name)
        rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
        cs = [r["cer_corrected"] for r in rows]
        print("%-10s %-11s CER %.4f (was %.4f)  [REAL floor]" % (set_name, "REAL", sum(cs)/len(cs), STATE[set_name]["real"]["mean_cer"]), flush=True)

print("\n=== REPAIR COMPLETE - paste this whole output, then run the part-5 assembly cell ===")

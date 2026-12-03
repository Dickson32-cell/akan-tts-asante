# Akan TTS - MANUSCRIPT BATTERY part 1/2 (Colab, GPU)
# Produces every missing manuscript input. Part 1: fetches repo artifacts at the pin,
# takes the twi_ref.zip upload, streams the 200 held-out real refs, loads the 4 models.
# Part 2 (fetched at the same pin) runs the measurement, kit and outputs.
import io, os, sys, json, glob, time, shutil, random, zipfile, urllib.request
from pathlib import Path

PIN = "9cbfda94fb1ab48bcf0b0dc7e8017661e14cc395"
RAW = "https://raw.githubusercontent.com/Dickson32-cell/akan-tts-asante/" + PIN + "/"
WORK = Path("/kaggle/tmp/battery" if Path("/kaggle").exists() else "/content/battery")
WORK.mkdir(parents=True, exist_ok=True)
OUTD = WORK / "manuscript_outputs"; OUTD.mkdir(exist_ok=True)
(OUTD / "per_clip").mkdir(exist_ok=True)
T_BATT = time.time()

def fetch(repo_path, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(RAW + repo_path, dest)
    return dest

print("== STAGE 1: fetch repo artifacts ==", flush=True)
sys.path.insert(0, str(WORK))
fetch("src/eval_asr.py", WORK / "eval_asr.py")
fetch("src/normalize_twi.py", WORK / "normalize_twi.py")
from eval_asr import cer as _cer, wer as _wer
from normalize_twi import normalize_twi
fetch("scripts/demo_prompts.txt", WORK / "demo_prompts_raw.txt")
dev = json.loads(fetch("data/dev_split_poolfreeze.json", WORK / "dev_split_poolfreeze.json").read_text(encoding="utf-8"))
fetch("data/tts_data_40h.zip", WORK / "tts_data_40h.zip")
with zipfile.ZipFile(WORK / "tts_data_40h.zip") as _z:
    _z.extractall(WORK / "manifest")
rows = [json.loads(l) for l in (WORK / "manifest" / "selected.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
ev = sorted([r for r in rows if r.get("split") == "eval"], key=lambda r: r["id"])
assert len(ev) == 200, "held-out split: expected 200 rows, got %d" % len(ev)
HELD_PROMPTS = [r["norm"].strip() for r in ev]
HELD_IDS = [r["id"] for r in ev]
assert all(HELD_PROMPTS), "empty norm row in held-out split"

# 10 unseen prompts (model-card set): the operator's normalized forms are the score-time refs
TEN_NORM = [
 "mema wo akye me nuanom wo ho te s\u025bn",
 "y\u025bfr\u025b wo s\u025b aba awurom na adidi nna na w\u0254k\u0254\u0254 adwuma",
 "\u025bda b\u0254ne \u025bny\u025b nea m\u025bs\u0254 hw\u025b na m\u025bb\u0254 mm\u0254den ara",
 "sukuu no mu suani no b\u0254\u0254 mfomso\u0254 enti ne kyere\u025b gyinaa h\u0254",
 "\u0254kraman no suro wia na \u025bnny\u025b nea \u0254hunu no",
 "m\u025btoa so ara na mempam wo fa wo ho so na dwenso",
 "afe mpem mmienu ne aduonu nsia mu no sika a y\u025bde b\u025bboa mp\u0254tam h\u0254fo\u0254 b\u025by\u025b aduonu num s\u025bde\u025b \u025bb\u025by\u025b m\u025b",
 "\u0254panyin no ka kyer\u025b\u025b w\u0254n s\u025b monnye mo ho mfie na y\u025bnk\u0254 y\u025bn adwuma no nyinaa yie",
 "adwuma pa akoma pa na \u025bno na \u025bkyer\u025b obi mu nimde\u025b",
 "ankasa s\u025b wohyira wo dwuma a kwaaman na w\u0254b\u025bka wo ho as\u025bm",
]
_raw10 = [l for l in (WORK / "demo_prompts_raw.txt").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
assert len(_raw10) == 10, "repo demo prompts: %d" % len(_raw10)
_drift = [i for i, (r, n) in enumerate(zip(_raw10, TEN_NORM)) if normalize_twi(r.strip()) != n]
assert not _drift, "10-prompt normalization drift at rows %s - paste this message" % _drift
print("repo artifacts OK (200 held-out rows; 10-prompt normalization verified)", flush=True)

KAGGLE = Path("/kaggle").exists()
print("platform:", "KAGGLE" if KAGGLE else "Colab", flush=True)
if KAGGLE:
    print("== STAGE 2: twi_ref from Kaggle Inputs ==", flush=True)
    _cands = list(Path("/kaggle/input").rglob("twi_ref.zip"))
    assert _cands, ("twi_ref.zip not attached - Add Input (right panel > Add Input > Upload), pick twi_ref.zip, "
                    "then run this part again. It lands under /kaggle/input/.")
    with zipfile.ZipFile(_cands[0]) as _z:
        _z.extractall(WORK / "twi_ref")
else:
    print("== STAGE 2: twi_ref upload ==", flush=True)
    from google.colab import files as _cf
    _up = _cf.upload()
    _zname = next(iter(_up))
    with zipfile.ZipFile(io.BytesIO(_up[_zname])) as _z:
        _z.extractall(WORK / "twi_ref")
_cand = list((WORK / "twi_ref").rglob("heldout.csv"))
assert _cand, "heldout.csv not found inside the uploaded zip"
_csv = _cand[0]
_extroot = WORK / "twi_ref"
csv_lines = _csv.read_text(encoding="utf-8").strip().splitlines()
assert csv_lines[0].lower().startswith("text,ref_wav"), "twi_ref csv header mismatch: " + csv_lines[0]
TWI = []
for l in csv_lines[1:]:
    txt, rel = l.split(",", 1)
    fn = Path(rel.strip()).name          # locate by NAME - immune to any zip folder layout
    _hits = [h for h in _extroot.rglob(fn) if h.suffix.lower() == ".wav"]
    assert _hits, "clip wav not found in the extracted tree: %s" % fn
    TWI.append((txt.strip(), _hits[0]))
assert len(TWI) == 21, "twi_ref entries: %d" % len(TWI)
print("twi_ref: 21 real clips + norms OK", flush=True)

print("== STAGE 3: held-out real refs (streamed from the public dataset) ==", flush=True)
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
REAL = WORK / "heldout_real"; REAL.mkdir(exist_ok=True)
want = {eid: i for i, eid in enumerate(HELD_IDS)}
fs = HfFileSystem()
shards = sorted(s for s in fs.ls("datasets/ghananlpcommunity/ghana-speech/Asante_Twi_twi", detail=False) if s.endswith(".parquet"))
print("shards:", len(shards), flush=True)
groups = []
for i, shard in enumerate(shards, 1):
    with fs.open(shard) as f:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["id"]).to_pydict()
            hits = [rid for rid in tbl["id"] if rid in want]
            if hits:
                groups.append((shard, rg, hits))
print("pass1 done: %d row-groups hold %d/200 wanted ids, t=%.0fs" % (len(groups), len(want), time.time() - T_BATT), flush=True)
import soundfile as sf
got = set()
for gi, (shard, rg, hits) in enumerate(groups, 1):
    todo = [rid for rid in hits if rid not in got]
    if not todo:
        continue
    with fs.open(shard) as f:
        tbl = pq.ParquetFile(f).read_row_group(rg)
        ids = tbl["id"].to_pylist()
        audio = tbl["audio"].to_pylist()
        for j, rid in enumerate(ids):
            if rid in want and rid not in got:
                b = audio[j]
                b = b["bytes"] if isinstance(b, dict) and "bytes" in b else b
                wav, sr = sf.read(io.BytesIO(b), dtype="float32")
                if sr != 16000:
                    import librosa
                    wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
                sf.write(str(REAL / ("held_%03d.wav" % (want[rid] + 1))), wav, 16000, subtype="PCM_16")
                got.add(rid)
    print("audio %d/%d groups, refs %d/200, t=%.0fs" % (gi, len(groups), len(got), time.time() - T_BATT), flush=True)
assert len(got) == 200, "held-out refs incomplete: %d/200" % len(got)
print("held-out real refs: 200/200 OK", flush=True)

print("== STAGE 4: models ==", flush=True)
import torch as _t
from transformers import VitsModel as _VM, AutoTokenizer as _AT, AutoConfig as _AC, Wav2Vec2ForCTC, AutoProcessor
from safetensors.torch import load_file as _lff
from huggingface_hub import hf_hub_download

def _unwrap_normed(sd):
    out, used = {}, set()
    for k in sd:
        if k in used:
            continue
        gk = vk = None
        if k.endswith(".weight_g"):
            gk, vk = k, k[:-1] + "v"
        elif k.endswith(".weight_v"):
            gk, vk = k[:-1] + "g", k
        elif ".parametrizations.weight.original0" in k:
            gk, vk = k, k.replace(".original0", ".original1")
        elif ".parametrizations.weight.original1" in k:
            gk, vk = k.replace(".original1", ".original0"), k
        if gk is not None and gk in sd and vk in sd:
            g, v = sd[gk], sd[vk]
            norm = v.reshape(v.shape[0], -1).norm(dim=1).view(v.shape[0], *([1] * (v.dim() - 1))).clamp_min(1e-12)
            base = gk[:-len(".weight_g")] if gk.endswith(".weight_g") else gk.replace(".parametrizations.weight.original0", "")
            out[base + ".weight"] = v * (g / norm)
            out[base + ".parametrizations.weight.original0"] = g
            out[base + ".parametrizations.weight.original1"] = v
            used.update((gk, vk))
            continue
        out[k] = sd[k]
    return out

def _load(name):
    if name == "base":
        m = _VM.from_pretrained("facebook/mms-tts-aka")
    elif name == "pool":
        m = _VM.from_pretrained("Dickson32-cell/akan-twi-mms-pool")
    elif name == "freeze":
        m = _VM.from_pretrained("Dickson32-cell/akan-twi-mms-pool-freeze")
    elif name == "freezeflow":
        org = "Dickson32-cell/akan-twi-mms-pool-freezeflow"
        cfg = _AC.from_pretrained(org)
        sd = _lff(hf_hub_download(org, "winner/model.safetensors"))
        mapped = _unwrap_normed(sd)
        m = _VM(config=cfg)
        miss, _unex = m.load_state_dict(mapped, strict=False)
        crit = [k for k in miss if not k.startswith("discriminator.")]
        assert not crit, ("freezeflow load: %d gen-critical missing - first: %s" % (len(crit), crit[:8]))
        print("freezeflow winner: mapped load verified, gen-critical missing 0", flush=True)
    m.to("cuda").eval()
    m.speaking_rate = 1.0
    m.noise_scale = float(getattr(m.config, "noise_scale", 0.667))
    m.noise_scale_w = float(getattr(m.config, "noise_scale_w", 0.8))
    print("loaded %-10s noise_scale=%.3f" % (name, m.noise_scale), flush=True)
    return m

MODELS = {n: _load(n) for n in ("base", "pool", "freeze", "freezeflow")}

print("== PART 1 COMPLETE (t=%.0fs) - the loader continues with parts 2 and 3 ==" % (time.time() - T_BATT), flush=True)

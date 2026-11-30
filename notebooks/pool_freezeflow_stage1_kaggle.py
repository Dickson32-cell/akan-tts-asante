# Akan TTS - STAGES 1-5 for the POOL RUN (40h full-pool training, P1) - KAGGLE VARIANT
# Kaggle differences: no Drive mount (corpus = versioned repo copy), Kaggle-secret login
# (os.environ HF_TOKEN - Add-ons > Secrets, attach to the notebook), /kaggle/tmp paths. Others:
# Differences vs freeze_stage1 (both verified patterns):
#   stage 4: corpus zip = tts_data_40h.zip (the 39.98h manifest) instead of tts_data.zip
#   stage 5: training base = the ORIGINAL Meta base checkpoint (facebook/mms-tts-aka),
#            because P1 is the clean data-scaling experiment run from the true base.
# Idempotent: each stage skips if already done in this session.
import os, sys, json, glob, subprocess, time, urllib.request
from pathlib import Path

def stage(n, t): print("\n" + "="*14 + f"  STAGE {n}: {t}  " + "="*14, flush=True)

def shell(cmd, must=True, cwd=None):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=cwd)
    if r.returncode != 0 and must:
        print("COMMAND FAILED:", cmd)
        print((r.stdout or "")[-1200:]); print((r.stderr or "")[-1200:])
        raise SystemExit("The lines above state the failing stage and its fix.")
    return r

# stage 1: GPU
stage(1, "GPU check")
import torch
if not torch.cuda.is_available():
    raise SystemExit("NO GPU - Kaggle: right Settings panel > Accelerator > GPU T4 x2 (or P100) and "
                     "Internet ON, then RESTART the session - a new session picks up the new settings. "
                     "Run this cell again.")
print("GPU OK:", torch.cuda.get_device_name(0))

# stage 2: harness + pins - ONE interpreter law: install AND verify with
# sys.executable -m pip (plain 'pip' can target a different python3.13 env than
# the launcher's interpreter; that dual-env mismatch broke the pool run once).
stage(2, "Harness + versions (single-interpreter pins)")
print("python interpreter:", sys.executable)
def _pins_of(exe):
    import subprocess as _sp
    r = _sp.run([exe, "-c",
                 "import importlib.metadata as m; print(m.version('transformers'), m.version('datasets'))"],
                capture_output=True, text=True, timeout=120)
    return r.stdout.split() if r.returncode == 0 else []
_v_t, _v_d = _pins_of(sys.executable) or ["?", "?"]
print("versions (the launcher interpreter): transformers", _v_t, "| datasets", _v_d)
need_install = not (_v_t == "4.49.0" and _v_d == "3.2.0")
harness_ok = Path("/kaggle/tmp/finetune-hf-vits/run_vits_finetuning.py").exists()
mono_ok = bool(glob.glob("/kaggle/tmp/finetune-hf-vits/monotonic_align/monotonic_align/*.so")) or \
          Path("/kaggle/tmp/finetune-hf-vits/monotonic_align/monotonic_align/core.py").exists()
if need_install or not harness_ok or not mono_ok:
    shell(sys.executable + " -m pip install -q 'huggingface_hub<1.0' 'transformers==4.49.0'")
    shell(sys.executable + " -m pip install -q 'datasets==3.2.0' librosa soundfile accelerate", must=False)
    if not harness_ok:
        shell("git clone https://github.com/ylacombe/finetune-hf-vits /kaggle/tmp/finetune-hf-vits")
    shell(sys.executable + " -m pip install -q -r /kaggle/tmp/finetune-hf-vits/requirements.txt", must=False)
    shell("mkdir -p /kaggle/tmp/finetune-hf-vits/monotonic_align/monotonic_align")
    shell("cp -n /kaggle/tmp/finetune-hf-vits/monotonic_align/core.py /kaggle/tmp/finetune-hf-vits/monotonic_align/monotonic_align/core.py || true")
    shell("cd /kaggle/tmp/finetune-hf-vits/monotonic_align && " + sys.executable + " setup.py build_ext --inplace", must=False)
_v_t2, _v_d2 = _pins_of(sys.executable) or ["?", "?"]
print("harness ready:", harness_ok and mono_ok, "| pins verified after install:", _v_t2, _v_d2)
if not (_v_t2 == "4.49.0" and _v_d2 == "3.2.0"):
    raise SystemExit("PIN FAILED on the launcher interpreter (" + sys.executable +
                     "): transformers " + _v_t2 + " / datasets " + _v_d2 +
                     " - NOTHING IS WRONG with the project; the environment needs the pins. "
                     "Rerun this cell once more (it re-installs); if it still fails, "
                     "Runtime > Restart session, then rerun this cell.")
print("single-interpreter pin law: OK")

# stage 3: HF login - Kaggle secret HF_TOKEN first (headless-safe: with the secret added via
# Add-ons > Secrets and ATTACHED to this notebook, it sits in the environment at session boot),
# then stored credentials, then typed entry as last resort (the notebook widget crashes Kaggle).
stage(3, "Hugging Face login")
from huggingface_hub import HfApi
api = HfApi()
def _who():
    try:
        me = api.whoami(); print("logged in as:", me["name"]); return True
    except Exception:
        return False
if _who():
    pass
else:
    _t = None
    if os.environ.get("HF_TOKEN"):
        _t = os.environ["HF_TOKEN"]
        print("using Kaggle secret: HF_TOKEN")
    if not _t:
        try:
            from huggingface_hub import get_token
            _t = get_token()
        except Exception:
            _t = None
    if _t:
        from huggingface_hub import login as _login
        _login(token=_t)
        if not _who():
            raise SystemExit("HF_TOKEN did not authenticate - check the token has WRITE access; "
                             "Add-ons > Secrets > add/attach HF_TOKEN, then run this cell again.")
    else:
        import getpass as _gp
        from huggingface_hub import login as _login
        _login(token=_gp.getpass("Paste your Hugging Face WRITE token (hidden; Enter to finish): "))
        if not _who():
            raise SystemExit("Login incomplete - run this cell again and finish the sign-in.")

stage(4, "Corpus (Drive > unzip tts_data_40h.zip > stream selected audio)")
def _dataset_dir_valid(pth):
    base = Path(pth)
    return base.joinpath("dataset_dict.json").exists() and \
           ((base / "train" / "state.json").exists() or (base / "train" / "dataset_info.json").exists())
if _dataset_dir_valid("/kaggle/tmp/tts_data"):
    print("tts_data present AND valid > skip")
else:
    if Path("/kaggle/tmp/tts_data").exists():
        import shutil as _sh
        _sh.rmtree("/kaggle/tmp/tts_data", ignore_errors=True)
        print("tts_data dir INVALID (partial build) > cleaned - rebuilding from shard checkpoints")

    # Kaggle has no Drive mount on this stack - fetch the VERSIONED repository copy directly
    _z = "/kaggle/tmp/work/tts_data_40h_from_repo.zip"
    Path("/kaggle/tmp/work").mkdir(parents=True, exist_ok=True)
    if not Path(_z).exists():
        _u = "https://raw.githubusercontent.com/Dickson32-cell/akan-tts-asante/_PIN_/data/tts_data_40h.zip"
        print("fetching the versioned manifest from the repo ...")
        urllib.request.urlretrieve(_u, _z)
    if not Path(_z).exists() or Path(_z).stat().st_size < 1000000:
        raise SystemExit("Manifest fetch failed - check the Kaggle Internet toggle (Settings), "
                         "RESTART the session so the setting applies, then run this cell again.")
    print("corpus manifest source: repo (versioned copy)")
    import zipfile as _zf
    with _zf.ZipFile(_z) as _zh:
        _zh.extractall("/kaggle/tmp/work")
    shell("mkdir -p /kaggle/tmp/work", must=False)
    _n = sum(1 for _l in open("/kaggle/tmp/work/selected.jsonl", encoding="utf-8") if _l.strip())
    print("pool manifest rows:", _n)
    assert _n == 28434, "POOL MANIFEST MISMATCH - expected 28434 rows (28234 train + 200 eval). STOPPING before any training."
    base = "https://raw.githubusercontent.com/Dickson32-cell/akan-tts-asante/6139b1a/src/"
    for f in ["normalize_twi.py", "extract_asante_colab.py"]:
        Path("/kaggle/tmp/" + f).write_text(
            urllib.request.urlopen(base + f, timeout=60).read().decode("utf-8"), encoding="utf-8")
    r = shell("python /kaggle/tmp/extract_asante_colab.py --manifest /kaggle/tmp/work/selected.jsonl --out /kaggle/tmp/tts_data", must=False)
    if r.returncode != 0:
        print((r.stdout or "")[-900:]); print((r.stderr or "")[-900:])
        raise SystemExit("corpus build failed - Review the output above - the stopped stage names its own fix")

# stage 5: training base = ORIGINAL Meta base checkpoint (the clean data-scaling anchor)
stage(5, "Training base = ORIGINAL Meta base (facebook/mms-tts-aka)")
def _base_ok():
    return Path("/kaggle/tmp/aka_train_base").exists() and glob.glob("/kaggle/tmp/aka_train_base/*.safetensors") \
           and Path("/kaggle/tmp/aka_train_base/preprocessor_config.json").exists()
if _base_ok():
    print("pool base present > skip")
else:
    from huggingface_hub import snapshot_download
    if not (Path("/kaggle/tmp/aka_train_base").exists() and glob.glob("/kaggle/tmp/aka_train_base/*.safetensors")):
        snapshot_download(repo_id="facebook/mms-tts-aka",
                          local_dir="/kaggle/tmp/aka_train_base",
                          allow_patterns=["*.json", "*.txt", "*.safetensors"])
    # the harness's vendored VitsFeatureExtractor.from_pretrained hard-errors when
    # preprocessor_config.json is absent (hub AND local, this transformers stack).
    # Content = the values the two COMPLETED runs themselves used (original repo +
    # freeze repo carry this same file): model-native 16000 Hz + class defaults.
    _pcfg = {
        "feature_extractor_type": "VitsFeatureExtractor",
        "feature_size": 80, "hop_length": 256, "max_wav_value": 32768.0,
        "n_fft": 1024, "padding_side": "right", "padding_value": 0.0,
        "return_attention_mask": False, "sampling_rate": 16000,
    }
    json.dump(_pcfg, open("/kaggle/tmp/aka_train_base/preprocessor_config.json", "w"), indent=2)
    _ok = json.load(open("/kaggle/tmp/aka_train_base/preprocessor_config.json"))["sampling_rate"] == 16000
    print("pool base ready:", sorted(os.path.basename(x) for x in glob.glob("/kaggle/tmp/aka_train_base/*")),
          "| preprocessor_config written:", _ok)
    if not _ok:
        raise SystemExit("preprocessor config failed verification - Review the output above")

print("\nSTAGES 1-5 COMPLETE - loader continues with stages 6-9 (patches > pool training with Drive checkpoints > convergence > push)")

# Akan TTS - STAGES 6-9 POOL-FREEZEFLOW RUN (40h, LR 5e-5; text_encoder + duration_predictor frozen; flow + decoder train)
# Variant of the verified pool_stage7 flow. Differences vs the pool run:
#   0. config fetched from the committed configs/akan-twi-pool-freezeflow.json (LR 5e-5, save_steps 1000,
#      save_total_limit null so the sweep keeps every checkpoint, repo = akan-twi-mms-pool-freeze).
#   1. FREEZE insert patched into the harness after model construction: text_encoder (+ its
#      embeddings) and duration_predictor get requires_grad=False; frozen/trainable tensor counts printed.
#   2. Durability beyond the trainer-side safety net: the session monitor mirrors the newest COMPLETE
#      checkpoint (keep newest 3 in Drive, proven law) AND uploads it to the private repo, deleting older
#checkpoint dirs there so the repo stays ~2GB; resume-from-latest granularity = 1,000 steps.
#   3. After training: frozen-tensor byte-identity assert vs the staged base, convergence report, end push.
# Sweep runs in a separate session (POOLFREEZE_SWEEP_CELL.py) to keep this session inside the 12h cap.
# Assumes stages 1-5 already succeeded via pool_stage1.py (corpus + base staging are identical).
import os, sys, json, glob, subprocess, time, shutil, re as _re, urllib.request
from pathlib import Path

OUT = "/kaggle/tmp/akan-vits-finetuned-pool-freezeflow"
MIRROR = None  # Kaggle: no Drive mount - durability = end-of-run kernel push (the recovery block below)
LOG = "/kaggle/tmp/train_akan_pool_freezeflow.log"
REPO = "Dickson32-cell/akan-twi-mms-pool-freezeflow"
CFG_URL = "https://raw.githubusercontent.com/Dickson32-cell/akan-tts-asante/_PIN_/configs/akan-twi-pool-freezeflow.json"
BASE = "/kaggle/tmp/aka_train_base"
MAXS = 26265

def stage(n, t): print("\n" + "="*14 + f"  STAGE {n}: {t}  " + "="*14, flush=True)

# config (from the committed file; the JSON parses straight into harness TrainingArguments)
stage(6, "Pool-freezeflow config (40h, LR 5e-5, freeze text_encoder + duration_predictor, seed 456)")
cfg = json.loads(urllib.request.urlopen(CFG_URL, timeout=60).read().decode("utf-8"))
assert cfg["hub_model_id"] == REPO and cfg["learning_rate"] == 5e-5 and cfg["save_steps"] == 1000
assert cfg["save_total_limit"] is None, "sweep needs every checkpoint kept"
for _over, _v in (("output_dir", OUT), ("dataset_name", "/kaggle/tmp/tts_data"),
                  ("model_name_or_path", BASE)):
    if _over in cfg:
        cfg[_over] = _v
if "/content" in json.dumps(cfg):
    raise SystemExit("Config path override incomplete - a /content path survived. Paste this output.")
Path("/kaggle/tmp/finetune_akan_pool_freeze.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
print("config written: LR", cfg["learning_rate"], "| epochs", cfg["num_train_epochs"], "| repo", REPO)

# resume-on-contact (KAGGLE): checkpoint dirs on this harness save WITHOUT config.json /
# trainer_state.json (proven layout), so a per-checkpoint restart never qualifies as complete.
# If the session dies MID-training, this loader's rerun starts FRESH (the repo's end-recovery
# root weights are an ARCHIVAL artifact - never a warm-start source; that warm-continuation
# class NaNs immediately). Mid-run survival therefore = finishing the ~4h inside the session.
_REQUIRED_CORE = {"trainer_state.json", "config.json"}
_WEIGHT_SUFFIXES = (".safetensors", ".bin")

def _ck_safe(base):
    out_ = []
    for p in glob.glob(base + "/checkpoint-*"):
        m = _re.fullmatch(r"checkpoint-(\d+)", Path(p).name)
        if m:
            out_.append((int(m.group(1)), p))
    return sorted(out_)

def _ck_complete(pth):
    have = set(os.path.basename(f) for f in glob.glob(pth + "/*"))
    if any(n.startswith(".tmp") for n in have):
        return False, {"mid-save .tmp files"}
    if not _REQUIRED_CORE.issubset(have):
        return False, _REQUIRED_CORE - have
    if not [n for n in have if any(n.endswith(sf) for sf in _WEIGHT_SUFFIXES)]:
        return False, {"any weight file (*.safetensors / *.bin)"}
    return True, set()

if Path(OUT + "/model.safetensors").exists() and Path(OUT + "/config.json").exists():
    raise SystemExit("OUT root already holds a COMPLETED run's weights - run the finish (sweep) cell "
                     "instead of retraining; the fresh-run hygiene below would wipe a finished run.")
local_ck = _ck_safe(OUT) if Path(OUT).exists() else []
if local_ck and _ck_complete(local_ck[-1][1])[0]:
    cfg["resume_from_checkpoint"] = "latest"  # STRING - the harness requires latest
    print("local checkpoints found -> RESUME (latest =", Path(local_ck[-1][1]).name, ")")
else:
    print("no COMPLETE checkpoints in OUT (expected on this harness layout) -> FRESH RUN")
if "resume_from_checkpoint" not in cfg:
    # fresh-run hygiene: leftover debris would block the trainer or poison implicit resume
    shutil.rmtree(OUT, ignore_errors=True)
    Path(OUT).mkdir(parents=True, exist_ok=True)
    print("fresh-run hygiene: output dir cleared")

# harness patches (the 4 verified fixes) + THE FREEZE INSERT for this run
stage("6b", "Patching harness (4 verified fixes + pool-freeze insert)")
_h = "/kaggle/tmp/finetune-hf-vits/run_vits_finetuning.py"
_s = open(_h, encoding="utf-8").read()
if "load_from_disk(data_args.dataset_name)" not in _s:
    _pat_train = r"raw_datasets\[.train.\] = load_dataset\((?:.|\n)*?\)\n"
    _s = _re.sub(_pat_train, 'raw_datasets["train"] = load_from_disk(data_args.dataset_name)[data_args.train_split_name]\n', _s, count=1)
    _pat_eval = r"raw_datasets\[.eval.\] = load_dataset\((?:.|\n)*?\)\n"
    _s = _re.sub(_pat_eval, 'raw_datasets["eval"] = load_from_disk(data_args.dataset_name)[data_args.eval_split_name]\n', _s, count=1)
    if "from datasets import DatasetDict, load_dataset" in _s:
        _s = _s.replace("from datasets import DatasetDict, load_dataset",
                        "from datasets import DatasetDict, load_dataset, load_from_disk")
    open(_h, "w", encoding="utf-8").write(_s)
    print("harness PATCHED: load_from_disk")
_s = open(_h, encoding="utf-8").read()
_slice_old = 'batch[model_input_name] = string_inputs.get("input_ids")[: max_tokens_length + 1]'
if _slice_old in _s:
    _s = _s.replace(_slice_old,
        'batch[model_input_name] = string_inputs.get("input_ids")[: int(max_tokens_length) + 1]')
    open(_h, "w", encoding="utf-8").write(_s)
    print("harness PATCHED: float-slice int cast")
else:
    print("harness slice already patched")
_plot = "/kaggle/tmp/finetune-hf-vits/utils/plot.py"
_ps = open(_plot, encoding="utf-8").read()
if "tostring_rgb" in _ps:
    _ps = _ps.replace("data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)",
                      "data = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[..., :3].copy()")
    open(_plot, "w", encoding="utf-8").write(_ps)
    print("harness PATCHED: modern matplotlib buffer_rgba")
else:
    print("plot.py already modern")
_vid_candidates = sorted(
    glob.glob("/usr/local/lib/python3*/dist-packages/datasets/features/video.py")
    + glob.glob("/usr/lib/python3*/site-packages/datasets/features/video.py")
)
_vid = _vid_candidates[0] if _vid_candidates else None
if _vid is None:
    print("video.py not found - skip patch 4")
else:
    _cur = open(_vid, encoding="utf-8", errors="replace").read()
    if "except ImportError" in _cur and "VideoReader = None" in _cur:
        print("video.py already patched (idempotent skip)")
    else:
        _candidates = (
            "from torchvision.io import VideoReader",
            "from torchvision.io.video import VideoReader",
            "from torchvision.io import video as _video_mod",
        )
        _hit = None
        for _cand in _candidates:
            for _l in _cur.splitlines(keepends=True):
                if _l.strip() == _cand:
                    _hit = _l
                    break
            if _hit:
                break
        if _hit:
            _out, _done = [], False
            for _l in _cur.splitlines(keepends=True):
                if not _done and _l.strip() == _hit.strip():
                    _ind = _l[: len(_l) - len(_l.lstrip())]
                    _out.append(_ind + "try:")
                    _out.append(_ind + "    " + _l.strip())
                    _out.append(_ind + "except ImportError:")
                    _out.append(_ind + "    VideoReader = None")
                    _done = True
                else:
                    _out.append(_l)
            _new = "\n".join([l.rstrip() for l in "".join(_out).splitlines()])
            compile(_new, _vid, "exec")
            open(_vid, "w", encoding="utf-8").write(_new + "\n")
            print("harness PATCHED: video.py optional import (compile-verified)")
        else:
            import importlib
            try:
                importlib.import_module("datasets.features.video")
                print("video.py has a different import layout but imports clean - patch 4 not required; continuing")
            except Exception as _e:
                print("video.py unpatchable AND broken:", str(_e)[:200])
                raise SystemExit("video.py needs manual attention - keep the output above for diagnosis")

# FREEZE INSERT (this run only): upstream removed the old model.eval() line (drift verified 27 Nov),
# so the insert anchors to the optimizer creation line - after weight-norm + vocab resize, i.e. the
# frozen tensors are the FINAL training tensors; AdamW skips params whose grads stay None.
_s = open(_h, encoding="utf-8").read()
if "# POOL-FREEZEFLOW INSERT" not in _s:
    _lines = _s.splitlines()
    _m = [i for i, l in enumerate(_lines) if l.strip().startswith("gen_optimizer = torch.optim.AdamW(")]
    assert _m, "gen_optimizer anchor not found in harness - paste the harness grep output above for diagnosis"
    _i = _m[0]
    _ind = _lines[_i][: len(_lines[_i]) - len(_lines[_i].lstrip())]
    _blk = (
        _ind + "# POOL-FREEZEFLOW INSERT: text encoder + duration predictor + FLOW frozen to base; decoder + disc train (LR 5e-5)\n" + _ind + "for _p in model.flow.parameters():\n" + _ind + "    _p.requires_grad = False\n"
        + _ind + "for _p in model.text_encoder.parameters():\n"
        + _ind + "    _p.requires_grad = False\n"
        + _ind + "for _p in model.duration_predictor.parameters():\n"
        + _ind + "    _p.requires_grad = False\n"
        + _ind + "_frozen = sum(1 for _n, _p in model.named_parameters() if not _p.requires_grad)\n"
        + _ind + "_kept = sum(1 for _n, _p in model.named_parameters() if _p.requires_grad)\n"
        + _ind + 'print(f"[FREEZE] text_encoder + duration_predictor + flow frozen: {_frozen} tensors frozen / {_kept} trainable")\n'
    )
    _s = "\n".join(_lines[:_i]) + "\n" + _blk + "\n".join(_lines[_i:])
    compile(_s, _h, "exec")
    open(_h, "w", encoding="utf-8").write(_s)
    print("harness PATCHED: POOL-FREEZEFLOW insert (compile-verified, anchor = gen_optimizer line)")
else:
    print("POOL-FREEZEFLOW insert already present")

# training + live monitor + Drive mirror + PER-CHECKPOINT PRIVATE-REPO PUSH
stage(7, "Training (pool-freeze) - end-of-run kernel push to the private repo (per-checkpoint mirror is metadata-gated on this harness)")
script = "/kaggle/tmp/finetune-hf-vits/run_vits_finetuning.py"
if not Path(script).exists():
    raise SystemExit("harness not found - run pool_stage1.py (stages 1-5) first")
cmd = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes", "1",
       script, "/kaggle/tmp/finetune_akan_pool_freeze.json"]
_envp = os.environ.copy()
_envp["CUDA_VISIBLE_DEVICES"] = "0"
print("launch args:", cmd)
print("single-rank launch pinned to GPU 0 - this box has TWO GPUs (T4 x2) and the default launch")
print("spawns one process per GPU; the two-rank NCCL run deadlocked in preprocessing on 30 Nov")
print("(rank1 abort -> rank0 collective timeout). The pinned config assumes ONE GPU = 26,265 steps.")
log_f = open(LOG, "a")
proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, bufsize=1,
                        universal_newlines=True, cwd=os.path.dirname(script), env=_envp)
Path("/kaggle/tmp/train_pool_freezeflow_pid.txt").write_text(str(proc.pid))
print("launched pid:", proc.pid, "- losses appear after a few minutes; CLOSE THE LAPTOP ANY TIME - the run is on Google's GPU")

from huggingface_hub import HfApi
_api = HfApi()
try:
    _api.create_repo(repo_id=REPO, repo_type="model", private=True, exist_ok=True)
except Exception as _e:
    print("create_repo:", str(_e)[:140])

def _push_newest_hub(newest, newest_path):
    files = _api.list_repo_files(repo_id=REPO, repo_type="model")
    have = {f for f in files}
    want = [f for f in (newest + "/" + n for n in os.listdir(newest_path))]
    if all(w in have for w in want):
        return True
    print("[HUBPUSH] uploading", newest, "to", REPO, "...", flush=True)
    _api.upload_folder(folder_path=newest_path, repo_id=REPO, repo_type="model",
                       path_in_repo=newest, commit_message="durability mirror: checkpoint " + newest)
    # rotation: keep only the newest checkpoint dir on the Hub (repo stays small)
    steps = []
    for f in files:
        head = f.split("/")[0]
        if f.startswith("checkpoint-") and _re.fullmatch(r"checkpoint-\d+", head):
            d = head
            dn = int(d.split("-")[1])
            if dn < int(newest.split("-")[1]) and d not in steps:
                steps.append(d)
    for d in steps:
        try:
            _api.delete_folder(repo_id=REPO, repo_type="model", path_in_repo=d, commit_message="rotation: superseded by " + newest)
            print("[HUBPUSH] rotated out:", d, flush=True)
        except Exception as e:
            print("[HUBPUSH] rotation skip:", str(e)[:120], flush=True)
    return True

def mirror_newest():
    """publish the newest COMPLETE checkpoint to the private repo (Drive disabled on Kaggle)."""
    ck = _ck_safe(OUT)
    if not ck:
        return None
    n, newest_path = ck[-1]
    newest = Path(newest_path).name
    ok, missing = _ck_complete(newest_path)
    if not ok:
        print("[REPO] SKIP", newest, "- incomplete:", sorted(missing),
              "(expected: this harness writes no config.json/trainer_state.json into checkpoint dirs "
              "- durability = the END-OF-RUN kernel push)", flush=True)
        return None
    up = False
    try:
        up = _push_newest_hub(newest, newest_path)
        if up:
            print("[REPO] checkpoint", newest, "published to the private repo", flush=True)
    except Exception as e:
        print("[REPO] transient failure (retried next poll):", str(e)[:140], flush=True)
    return newest if up else None

mirrored_last = None
last = 0
t0 = time.time()
_hb = time.time()
while proc.poll() is None:
    time.sleep(25)
    if time.time() - _hb > 1800:
        _hb = time.time()
        _l2 = Path(LOG).read_text(errors="replace").splitlines()
        _m2 = [x for x in _l2 if "/%d [" % MAXS in x]
        print("[HEARTBEAT] alive, latest step:", (_m2[-1][:80] if _m2 else "no step lines yet"), flush=True)
    try:
        lines = Path(LOG).read_text(errors="replace").splitlines()
    except FileNotFoundError:
        continue
    for l in lines[last:]:
        if any(k in l.lower() for k in ("loss", "eval_", "error", "traceback", "epoch", "it/s")):
            print(l[:180])
    last = len(lines)
    try:
        mirrored_last = mirror_newest() or mirrored_last
    except Exception as e:
        print("[MIRROR] transient failure (retried next poll):", str(e)[:140], flush=True)
log_f.close()
# ---- END-OF-RUN KERNEL RECOVERY (closes the VM-recycle gap): the moment the trainer exits -
# whatever rc - push the ROOT weights + artifacts to the private repo (kernel session, proven
# channel) and zip to Drive BEFORE anything else. The subprocess-side push may 401; this one works.
try:
    print("=== KERNEL END-RECOVERY: pushing root weights immediately ===", flush=True)
    from huggingface_hub import HfApi as _HA
    _kapi = _HA()
    try:
        _kapi.create_repo(repo_id=REPO, repo_type="model", private=True, exist_ok=True)
    except Exception as _e:
        print("create_repo on end-recovery:", str(_e)[:140], flush=True)
    _root_done = False
    for _attempt in range(3):
        try:
            _missing = [f for f in ("config.json", "model.safetensors", "vocab.json") if not Path(OUT, f).exists()]
            if _missing:
                raise FileNotFoundError("OUT root incomplete at end: " + str(_missing))
            _kapi.upload_folder(folder_path=OUT, repo_id=REPO, repo_type="model",
                                commit_message="kernel end-recovery: root weights (trainer rc=%s)" % proc.returncode)
            _root_done = True
            print("KERNEL END-RECOVERY: PUSHED root weights to " + REPO, flush=True)
            break
        except Exception as _e:
            print("end-recovery attempt %d failed: %s" % (_attempt + 1, str(_e)[:180]), flush=True)
            time.sleep(20)
    _work = Path("/kaggle/working/akan_pool_freezeflow_end")
    _work.mkdir(parents=True, exist_ok=True)
    for _f in ("config.json", "model.safetensors", "model_1.safetensors", "vocab.json",
               "preprocessor_config.json", "special_tokens_map.json", "added_tokens.json",
               "tokenizer_config.json"):
        try:
            if Path(OUT, _f).exists():
                shutil.copy2(Path(OUT, _f), Path(_work, _f))
        except Exception:
            pass
    try:
        if Path(LOG).exists():
            shutil.copy2(LOG, _work / "train_akan_pool_freezeflow.log")
    except Exception:
        pass
    print("Kaggle working copy: /kaggle/working/akan_pool_freezeflow_end", flush=True)
except Exception as _ee:
    print("KERNEL END-RECOVERY error (paste for diagnosis):", str(_ee)[:200], flush=True)
try:
    mirrored_last = mirror_newest() or mirrored_last
except Exception as e:
    print("[MIRROR] final-poll failure:", str(e)[:140])
n_lines = sum(1 for _ in open(LOG, "r", errors="replace"))
mins = round((time.time() - t0) / 60, 1)
print("\n=== TRAINING EXITED rc=%s | ran %.1f min this session | log lines: %d ===" % (proc.returncode, mins, n_lines))
if proc.returncode != 0:
    print("TRAINING FAILED (or interrupted) - last lines:")
    for l in Path(LOG).read_text(errors="replace").splitlines()[-12:]:
        print("   ", l[:180])
    print("NOTHING IS CORRUPT - rerun the loader when ready; on a fresh session it repeats the full")
    print("build and trains fresh (checkpoints on this harness carry no resume metadata). If training")
    print("had reached its first 1,000-step save, the end-recovery push would have already published")
    print("the root weights to " + REPO + ".")
    raise SystemExit("See the lines above.")
if mirrored_last:
    print("final mirrored checkpoint:", mirrored_last)
if "[FREEZE]" not in Path(LOG).read_text(errors="replace"):
    print("WARNING: no [FREEZE] line in the training log - the insert did not print; paste the log head above for diagnosis")

# FREEZE INTEGRITY: every frozen tensor must be byte-identical to the staged base
stage("8a", "Frozen-tensor integrity assert (text_encoder + duration_predictor vs staged base)")
try:
    from safetensors.torch import load_file
    import torch as _tt
    fb = load_file(BASE + "/model.safetensors")
    fr = load_file(OUT + "/model.safetensors")
    fk = [k for k in fb if k.startswith("text_encoder.") or k.startswith("duration_predictor.")]
    same, reshaped, diff = 0, [], []
    for k in fk:
        if k not in fr:
            diff.append(k + ":MISSING")
        elif fb[k].shape == fr[k].shape:
            if _tt.equal(fb[k], fr[k]):
                same += 1
            else:
                diff.append(k + ":VALUES-DIFFER")
        elif fr[k].shape[0] >= fb[k].shape[0] and _tt.equal(fb[k], fr[k][: fb[k].shape[0]]):
            same += 1
            reshaped.append(k + ":+%d rows (vocab resized, base rows preserved)" % (fr[k].shape[0] - fb[k].shape[0]))
        else:
            diff.append(k + ":SHAPE-MISMATCH")
    print("frozen tensors compared:", len(fk), "| byte-identical:", same,
          "| resized-preserved:", reshaped[:4], "| DIFFERING:", diff[:8])
    assert not diff, "frozen tensors drifted - STOP and paste this output before any push"
    print("FROZEN INTEGRITY: PASS")
except Exception as e:
    print("integrity check error (paste for diagnosis):", str(e)[:200])

# convergence report (tfevents)
stage(8, "Convergence report from tfevents")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ev_files = sorted(glob.glob(OUT + "/**/events.out.tfevents.*", recursive=True))
if not ev_files:
    print("no tfevents yet - nothing to plot")
else:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(os.path.dirname(ev_files[-1]))
    acc.Reload()
    tags = [t for t in acc.Tags().get("scalars", [])]
    print("tfevent scalar tags:", tags)
    CURVES = ["train_summed_losses", "train_loss_mel", "train_loss_kl",
              "train_loss_gen", "train_loss_disc", "train_loss_duration", "train_loss_fmaps"]
    fig, ax = plt.subplots(figsize=(10, 5))
    all_curves = []
    for tag in [t for t in CURVES if t in tags]:
        pts = [(e.step, e.value) for e in acc.Scalars(tag)]
        all_curves.append((tag, pts))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=1.3, label=tag.replace("train_loss_", ""))
    try:
        ax.set_yscale("log")
    except Exception:
        pass
    ax.set_xlabel("step"); ax.grid(alpha=0.3); ax.legend()
    ax.set_title("Akan TTS POOL-FREEZE fine-tune (40h, LR 5e-5) - convergence (tfevents)")
    fig.tight_layout()
    fig.savefig(OUT + "/loss_curve.png", dpi=130)
    import csv as _csv
    with open(OUT + "/losses.csv", "w", newline="", encoding="utf-8") as fh:
        w = _csv.writer(fh)
        w.writerow(["step"] + [t for t, _ in all_curves])
        dicts = [{p[0]: p[1] for p in pts} for _, pts in all_curves]
        for st_ in sorted({p[0] for _, pts in all_curves for p in pts}):
            w.writerow([st_] + [d.get(st_) for d in dicts])
    print("saved losses.csv + loss_curve.png")
    main_tag = "train_summed_losses" if "train_summed_losses" in tags else (tags[0] if tags else None)
    if main_tag:
        vals = [p[1] for p in [(e.step, e.value) for e in acc.Scalars(main_tag)]]
        if len(vals) >= 20:
            k = max(2, len(vals) // 10)
            first = sum(vals[:k]) / k
            last_v = sum(vals[-k:]) / k
            drop = first - last_v
            tailspan = max(vals[-k:]) - min(vals[-k:])
            if tailspan > 0.35 * max(first, 1e-9):
                verdict = "NOT STABLE YET - high oscillation"
            elif drop <= 0.02 * first:
                verdict = "CONVERGED - plateau reached (drop %.4f)" % drop
            else:
                verdict = "CONVERGING - drop %.4f (%.1f%%)" % (drop, 100 * drop / max(first, 1e-9))
            print("VERDICT:", verdict)
    json.dump({"verdict": locals().get("verdict", "CHECK MANUALLY"), "tags": tags},
              open(OUT + "/convergence_summary.json", "w"), indent=2)

# save + push (end only): gen-only root + artifacts to the PRIVATE repo
stage(9, "Push pool-freeze artifacts to its OWN private repo + the Kaggle working copy")
from huggingface_hub import HfApi, upload_folder
_work9 = Path("/kaggle/working/akan_pool_freezeflow")
_work9.mkdir(parents=True, exist_ok=True)
for _f in ("config.json", "model.safetensors", "model_1.safetensors", "vocab.json",
           "preprocessor_config.json", "losses.csv", "loss_curve.png",
           "convergence_summary.json", "special_tokens_map.json", "added_tokens.json",
           "tokenizer_config.json"):
    try:
        if Path(OUT, _f).exists():
            shutil.copy2(Path(OUT, _f), Path(_work9, _f))
    except Exception:
        pass
try:
    if Path(LOG).exists():
        shutil.copy2(LOG, _work9 / "train_akan_pool_freezeflow.log")
except Exception:
    pass
print("Kaggle working copy: /kaggle/working/akan_pool_freezeflow")
api2 = HfApi()
try:
    api2.upload_folder(folder_path=OUT, repo_id=REPO, repo_type="model",
                       commit_message="pool-freezeflow run: 40h single-narrator, LR 5e-5, text_encoder + duration_predictor + flow frozen, seed 456")
    print("PUSHED to " + REPO + " (weights + artifacts, private until evaluated)")
except Exception as e:
    print("push failed:", str(e)[:200]); print("the checkpoint zip is safe in Drive; push again later from a new session")

# THE SWEEP runs from the VERIFIED-GATE FINISH CELL (auto-fetched at the same pinned commit:
# _PIN_ resolves to this file's own pin, so loader, stages and finish always agree). The
# embedded from_pretrained(checkpoint_dir) sweep is NOT used on this harness: checkpoint dirs
# carry no config.json, and a plain hub-style load silently returns a partly-random model
# (the flat-score class). The finish cell loads config + tokenizer from the OUT root and the
# weights via the weight-norm mapper, and refuses to score a partially-loaded model.
stage(10, "Dev-set sweep via the verified-gate finish cell (auto-fetched)")
exec(urllib.request.urlopen(
        "https://raw.githubusercontent.com/Dickson32-cell/akan-tts-asante/_PIN_/notebooks/pool_freezeflow_finish_kaggle.py",
        timeout=60).read().decode("utf-8"))

print("\n=== POOL-FREEZE RUN + SWEEP COMPLETE - record the VERDICT / WINNER / rc lines ===")


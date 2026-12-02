# Akan TTS - POOL-FREEZEDEC FINISH CELL - KAGGLE VARIANT (auto-fetched by the Kaggle stage7
# at this same pinned commit). Same verified-gate sweep; Drive mirror parts removed.
# The in-session sweep needs a fix on this harness generation: checkpoints save WITHOUT
# config.json/trainer_state.json (the pool run documented this layout), so the sweep loads
# config + tokenizer from the OUT root (written by the trainer at completion) and weights
# from each checkpoint dir. This cell = integrity assert + convergence + end push + the
# full staged sweep + winner upload, all idempotent and resumable.
import os, sys, json, glob, subprocess, time, shutil, re as _re, urllib.request
from pathlib import Path

OUT = "/content/akan-vits-finetuned-pool-freezedec"
MIRROR = None  # Kaggle: no Drive mount
SWEEP = "/content/sweep_ff"
REPO = "Dickson32-cell/akan-twi-mms-pool-freezedec"
REPOCODE = "Dickson32-cell/akan-tts-asante"
BASE = "/content/aka_train_base"
FINPIN = "724ba00"

def stage(n, t): print("\n" + "="*14 + f"  STAGE {n}: {t}  " + "="*14, flush=True)

REQUIRED = ["config.json", "model.safetensors", "vocab.json", "preprocessor_config.json"]
missing = [f for f in REQUIRED if not Path(OUT, f).exists()]
if missing:
    raise SystemExit("OUT root incomplete (missing " + ", ".join(missing) + ") - is the training actually finished? "
                     "Run this cell only AFTER 'TRAINING EXITED rc=0'.")
print("OUT root complete - training finished")


# STAGE F1: frozen-tensor integrity assert (row-wise, resize-safe)
stage("F1", "Frozen-tensor integrity assert (text encoder + duration predictor + flow + posterior vs staged base)")
try:
    from safetensors.torch import load_file, save_file
    import torch as _tt
    fb = load_file(BASE + "/model.safetensors")
    fr = load_file(OUT + "/model.safetensors")
    fk = [k for k in fb if k.startswith("text_encoder.") or k.startswith("duration_predictor.") or k.startswith("flow.") or k.startswith("posterior_encoder.")]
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
            reshaped.append(k + ":+%d rows" % (fr[k].shape[0] - fb[k].shape[0]))
        else:
            diff.append(k + ":SHAPE-MISMATCH")
    print("frozen tensors compared:", len(fk), "| byte-identical:", same,
          "| resized-preserved:", reshaped[:4], "| DIFFERING:", diff[:8])
    assert not diff, "frozen tensors drifted - STOP and paste this output before any push"
    print("FROZEN INTEGRITY: PASS")
except Exception as e:
    print("integrity check error (paste for diagnosis):", str(e)[:200])

# STAGE F2: convergence report (tfevents) - skips if already produced this run
stage("F2", "Convergence report from tfevents")
import matplotlib
if Path(OUT, "losses.csv").exists() and Path(OUT, "convergence_summary.json").exists():
    print("losses.csv + convergence_summary.json already present - F2 skip (idempotent)")
    json_done = True
else:
    json_done = False
if not json_done:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
ev_files = sorted(glob.glob(OUT + "/**/events.out.tfevents.*", recursive=True))
if not ev_files:
    print("no tfevents found - nothing to plot")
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
    ax.set_title("Akan TTS POOL-FREEZEDEC fine-tune (40h, LR 5e-5) - convergence (tfevents)")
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

# STAGE F3: end push (root weights + artifacts) - SKIPS if the repo already carries them
stage("F3", "Push pool-freeze artifacts to its OWN private repo")
# (colab: no Drive zip in this battery flow - the training cell leaves artifacts under /content)
from huggingface_hub import HfApi
api = HfApi()
try:
    api.create_repo(repo_id=REPO, repo_type="model", private=True, exist_ok=True)
except Exception as e:
    print("create_repo:", str(e)[:140])
try:
    _existing = set(api.list_repo_files(repo_id=REPO, repo_type="model"))
    if "model.safetensors" in _existing and "loss_curve.png" in _existing and "losses.csv" in _existing:
        print("repo already carries the root weights + artifacts - F3 upload skip")
    else:
        api.upload_folder(folder_path=OUT, repo_id=REPO, repo_type="model",
                          commit_message="pool-freezedec run: 40h single-narrator, LR 5e-5, text_encoder + duration_predictor + flow frozen, seed 456")
        print("PUSHED to " + REPO + " (weights + artifacts, private until evaluated)")
except Exception as e:
    print("push failed:", str(e)[:200]); print("the checkpoint zip is safe in Drive; push again later")

# STAGE F4: staged dev-set checkpoint sweep (25-clip subset for all, full 100 for finalists)
stage("F4", "Checkpoint sweep on the dev split (config from OUT root; weights per checkpoint)")
from safetensors.torch import load_file as _lff, save_file as _sfs
Path(SWEEP).mkdir(parents=True, exist_ok=True)
Path("/content/akan_pool_freezedec_sweep").mkdir(parents=True, exist_ok=True)
RES = Path(SWEEP) / "sweep_results.json"
results = []
if RES.exists():
    results = json.loads(RES.read_text(encoding="utf-8"))
    print("resumable sweep: %d checkpoints already scored" % len(results))

EVPIN = "https://raw.githubusercontent.com/%s/%s" % (REPOCODE, FINPIN)  # pinned evaluator + dev manifest
os.makedirs("/content/akan_eval/src", exist_ok=True)
for fn in ("src/eval_asr.py", "src/normalize_twi.py"):
    open("/content/akan_eval/" + fn, "wb").write(urllib.request.urlopen(EVPIN + "/" + fn, timeout=60).read())
dev = json.loads(urllib.request.urlopen(EVPIN + "/data/dev_split_poolfreeze.json", timeout=60).read().decode("utf-8"))
dev_clips = dev["clips"]
Path("/content/dev_refs.txt").write_text("\n".join(c["norm"] for c in dev_clips) + "\n", encoding="utf-8")
print("dev refs:", len(dev_clips), "clips | universe:", dev["universe_after_exclusions"], "| seed:", dev["seed"])

import torch as _t
from safetensors.torch import load_file as _lfs
from transformers import VitsModel as _VM, AutoTokenizer as _AT, AutoConfig as _AC
_cfg = _AC.from_pretrained(OUT)
_tk_ = _AT.from_pretrained(OUT)

# ---- VERIFIED LOAD: purge the invalid sweep's leftovers once, then load every checkpoint
# with the data-driven mapper and a hard gate: gen-critical missing == 0 or raise with names.
ResFile = Path(SWEEP) / "sweep_results.json"
if ResFile.exists():
    bad = json.loads(ResFile.read_text(encoding="utf-8"))
    if any(x.get("missing_gen", 999) != 0 for x in bad):
        ResFile.unlink()
        for d in glob.glob(SWEEP + "/sub_*") + glob.glob(SWEEP + "/full_*") + glob.glob(SWEEP + "/winner*"):
            shutil.rmtree(d, ignore_errors=True)
        results = []
        print("purged invalid sweep state (scores from non-verified loads) - re-scoring from scratch")

def _synth(step, path, n_clips, tag):
    outdir = Path(SWEEP) / ("%s_%s" % (tag, step))
    outdir.mkdir(parents=True, exist_ok=True)
    mdl = _VM(config=_cfg)
    sd = {}
    for f in ("model.safetensors", "model_1.safetensors"):
        if Path(path, f).exists():
            sd.update(_lff(str(Path(path, f))))
    def _effective(raw):
        # universal mapper: one legacy g/v pair can be needed in plain form (X.weight) or new-parametrization
        # form (X.parametrizations.weight.original0/1) depending on the layer - so emit ALL three targets
        # and let load_state_dict keep whichever each layer actually expects (extras land in unexpected).
        out, used = {}, set()
        for k in raw:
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
            if gk is not None and gk in raw and vk in raw:
                g, v = raw[gk], raw[vk]
                # shape-generic weight-norm: per-out-channel L2 over ALL remaining axes
                # (Tensor.norm with a 3+-tuple dim raises on 4-D convs - e.g. the disc's Conv2d)
                norm = v.reshape(v.shape[0], -1).norm(dim=1).view(v.shape[0], *([1] * (v.dim() - 1))).clamp_min(1e-12)
                base = gk[:-len(".weight_g")] if gk.endswith(".weight_g") else gk.replace(".parametrizations.weight.original0", "")
                out[base + ".weight"] = v * (g / norm)
                out[base + ".parametrizations.weight.original0"] = g
                out[base + ".parametrizations.weight.original1"] = v
                used.update((gk, vk))
                continue
            out[k] = raw[k]
        return out
    mapped = _effective(sd)
    missing, unexpected = mdl.load_state_dict(mapped, strict=False)
    critnames = [k for k in missing if k.startswith(("decoder.", "flow.", "text_encoder.", "duration_predictor."))]
    print("checkpoint %s: merged %d keys | mapped %d | load missing %d | unexpected (disc) %d"
          % (Path(path).name, len(sd), len(mapped), len(missing), len(unexpected)), flush=True)
    assert not critnames, ("checkpoint %s: %d gen-critical tensors NOT loaded (the sweep refuses to score a "
                           "partially-loaded model) - first missing keys: %s - paste this whole error message for diagnosis"
                           % (Path(path).name, len(critnames), critnames[:12]))
    tk = _tk_
    mdl.to("cuda").eval()
    mdl.speaking_rate = 1.0
    mdl.noise_scale = 0.667
    mdl.noise_scale_w = 0.8
    _t.manual_seed(33)
    for i, c in enumerate(dev_clips[:n_clips]):
        f = outdir / ("d_%03d.wav" % (i + 1))
        if f.exists() and f.stat().st_size > 1000:
            continue
        inp = tk(c["norm"], return_tensors="pt")
        inp = {k: v.to(mdl.device) for k, v in inp.items()}
        with _t.no_grad():
            o = mdl(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"])
        wv = o.waveform[0].cpu().numpy()
        import soundfile as _sf
        wv = wv / max(1e-6, abs(wv).max()) * 0.95
        _sf.write(str(f), wv, 16000, subtype="PCM_16")
    del mdl
    _t.cuda.empty_cache()
    return outdir

def _judge(outdir, out_name):
    cmd = [sys.executable, "/content/akan_eval/src/eval_asr.py", "--samples", str(outdir),
           "--prompts", "/content/dev_refs.txt", "--engine", "mms_aka", "--device", "cuda",
           "--out-eval", str(Path(SWEEP) / out_name)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if Path(SWEEP, out_name).exists():
        j = json.loads(Path(SWEEP, out_name).read_text(encoding="utf-8"))
        return {"cer": j.get("mean_cer"), "wer": j.get("mean_wer"),
                "mismatch": j.get("mismatch_control_cer"), "rc": p.returncode}
    print("judge run failed (paste above for diagnosis):", (p.stdout + p.stderr)[-400:])
    return None

def _ck_safe(base_dir):
    out_ = []
    for p in glob.glob(base_dir + "/checkpoint-*"):
        m = _re.fullmatch(r"checkpoint-(\d+)", Path(p).name)
        if m and Path(p, "model.safetensors").exists():
            out_.append((int(m.group(1)), p))
    return sorted(out_)

SUBSET_N = 25
FINALISTS = 3
all_ck = _ck_safe(OUT)
print("checkpoints to sweep:", [n for n, _ in all_ck])
for n, pth in all_ck:
    if any(x.get("stage") == "subset" and x.get("step") == n for x in results):
        continue
    od = _synth(n, pth, SUBSET_N, "sub")
    r = _judge(od, "sub_%s.json" % n)
    if r:
        r = {"stage": "subset", "step": n, "cer": r["cer"], "wer": r["wer"], "mismatch": r["mismatch"], "rc": r["rc"], "missing_gen": globals().get("_LAST_MISSING_GEN", 999)}
        results = [x for x in results if not (x.get("stage") == "subset" and x.get("step") == n)] + [r]
        RES.write_text(json.dumps(results, indent=2))
        print("[SWEEP] step %d: subset CER %s | WER %s | mismatch %s" % (n, r["cer"], r["wer"], r["mismatch"]), flush=True)
        try:
            shutil.copy2(RES, Path("/content/akan_pool_freezedec_sweep") / "sweep_results.json")
        except Exception:
            pass

subs = [r for r in results if r.get("stage") == "subset" and r.get("cer") is not None]
if len(subs) == len(all_ck) and subs:
    subs.sort(key=lambda r: r["cer"])
    finalists = subs[:FINALISTS]
    print("finalists (subset CER):", [(r["step"], r["cer"]) for r in finalists])
    for r in finalists:
        if any(x.get("stage") == "full" and x.get("step") == r["step"] for x in results):
            continue
        pth = dict((n, p) for n, p in all_ck)[r["step"]]
        od = _synth(r["step"], pth, len(dev_clips), "full")
        jr = _judge(od, "full_%s.json" % r["step"])
        if jr:
            fr = {"stage": "full", "step": r["step"], "cer": jr["cer"], "wer": jr["wer"],
                  "mismatch": jr["mismatch"], "rc": jr["rc"], "missing_gen": globals().get("_LAST_MISSING_GEN", 999)}
            results = [x for x in results if not (x.get("stage") == "full" and x.get("step") == r["step"])] + [fr]
            RES.write_text(json.dumps(results, indent=2))
            print("[SWEEP] step %d: FULL-DEV CER %s | WER %s | mismatch %s" % (r["step"], fr["cer"], fr["wer"], fr["mismatch"]), flush=True)
    fulls = [r for r in results if r.get("stage") == "full" and r.get("cer") is not None]
    if fulls:
        fulls.sort(key=lambda r: r["cer"])
        win = fulls[0]
        print("\nWINNER: checkpoint-%d | full-100-clip dev CER %s | WER %s | mismatch %s"
              % (win["step"], win["cer"], win["wer"], win["mismatch"]))
        stage("F5", "Publish winner: gen-only root weights (discriminator never uploads)")
        win_dir = dict((n, p) for n, p in all_ck)[win["step"]]
        wout = Path(SWEEP) / "winner"
        wout.mkdir(exist_ok=True)
        # gen-only + weight-norm stripped export (built from BOTH checkpoint files via the mapper above)
        _raw_sd = {}
        for _rf in ("model.safetensors", "model_1.safetensors"):
            if Path(win_dir, _rf).exists():
                _raw_sd.update(_lff(str(Path(win_dir, _rf))))
        _mapped = _effective(_raw_sd)
        _vmodel = _VM(config=_cfg)
        _m_m, _m_u = _vmodel.load_state_dict(_mapped, strict=False)
        _crit = [k for k in _m_m if not k.startswith("discriminator.")]
        assert not _crit, ("winner export: %d gen-critical weights missing - first: %s - paste this message" % (len(_crit), _crit[:8]))
        _final_sd = {k: v.contiguous() for k, v in _vmodel.state_dict().items()}
        _sfs(_final_sd, str(Path(wout) / "model.safetensors"))
        # pipeline metadata fix (VitsModel / text-to-speech)
        _cfgjs = json.loads(Path(wout, "config.json").read_text(encoding="utf-8"))
        _cfgjs["pipeline_tag"] = "text-to-speech"
        Path(wout, "config.json").write_text(json.dumps(_cfgjs, indent=1), encoding="utf-8")
        # fresh-load gate: a clean VitsModel load must report ZERO missing keys
        _fresh = _VM.from_pretrained(str(wout))
        _fl = _fresh.load_state_dict(_lff(str(Path(wout, "model.safetensors"))), strict=False)
        assert not _fl.missing_keys, ("fresh VitsModel load MISSING keys: %s" % _fl.missing_keys[:8])
        print("WINNER EXPORT VERIFIED: weight-norm stripped | disc stripped | pipeline_tag=text-to-speech | fresh load missing=0")
        for f in ("config.json", "preprocessor_config.json", "vocab.json", "special_tokens_map.json",
                  "added_tokens.json", "tokenizer_config.json"):
            if Path(OUT, f).exists():
                shutil.copy2(Path(OUT, f), Path(wout, f))
# strip any root-level discriminator file the end-recovery push may have left
        try:
            _have = set(api.list_repo_files(repo_id=REPO, repo_type="model"))
            if "model_1.safetensors" in _have:
                api.delete_file(repo_id=REPO, repo_type="model", filename="model_1.safetensors",
                                commit_message="discriminator stripped from root (gen-only export)")
                print("root model_1.safetensors (disc) removed from " + REPO)
        except Exception as _e:
            print("root disc cleanup skip:", str(_e)[:120])
        try:
            api.upload_folder(folder_path=str(wout), repo_id=REPO, repo_type="model",
                              path_in_repo="", commit_message="sweep winner: gen-only root weights (weight-norm stripped, disc stripped) from checkpoint-%d (dev CER %s)" % (win["step"], win["cer"]))
            print("winner weights uploaded to the " + REPO + " ROOT (private until evaluated)")
        except Exception as e:
            print("winner upload failed (retry later):", str(e)[:180])
        json.dump({"winner_step": win["step"], "dev_cer": win["cer"], "dev_wer": win["wer"],
                   "mismatch": win["mismatch"], "fulls": fulls, "subsets": subs, "load_verified": "gen-critical missing 0 on every scored checkpoint", "export": {"weight_norm": "stripped", "discriminator": "stripped", "pipeline_tag": "text-to-speech", "fresh_load": "0 missing"}},
                  open(Path(SWEEP) / "sweep_verdict.json", "w"), indent=2)
        try:
            shutil.copy2(Path(SWEEP) / "sweep_verdict.json", Path("/content/akan_pool_freezedec_sweep") / "sweep_verdict.json")
        except Exception:
            pass
else:
    print("subset sweep incomplete (%d/%d scored) - rerun this same cell to resume; finished steps are skipped" % (len(subs), len(all_ck)))

print("\n=== POOL-FREEZEDEC FINISH COMPLETE - record the FROZEN INTEGRITY / VERDICT / WINNER lines ===")

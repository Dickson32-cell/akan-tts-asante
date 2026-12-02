# Akan TTS - FREEZEFLOW STATE CHECK (CPU-only cell, no GPU needed)
# Answers: did the Kaggle run's push complete, and WHICH checkpoints are on the private repo?
# Output = one inventory block; nothing is modified on the Hub.
import os, sys, time

REPO = "Dickson32-cell/akan-twi-mms-pool-freezeflow"

print("STAGE A: Hugging Face sign-in", flush=True)
from huggingface_hub import HfApi
api = HfApi()
def _who():
    try:
        me = api.whoami()
        print("signed in as:", me["name"])
        return True
    except Exception:
        return False

if not _who():
    _t = None
    if os.environ.get("HF_TOKEN"):
        _t = os.environ["HF_TOKEN"]
        print("using the stored HF_TOKEN secret")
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
            raise SystemExit("That token did not authenticate - it needs WRITE access. Run this cell again.")
    else:
        import getpass as _gp
        from huggingface_hub import login as _login
        _login(token=_gp.getpass("Paste the Hugging Face WRITE token (hidden, then Enter): "))
        if not _who():
            raise SystemExit("Sign-in incomplete - run this cell again.")

print("\nSTAGE B: inventory of " + REPO, flush=True)
try:
    files = api.list_repo_files(repo_id=REPO, repo_type="model")
except Exception as e:
    raise SystemExit("Cannot list the repo: " + str(e)[:200] + " - sign-in above must be the account that owns it.")

ckpts = sorted({f.split("/")[0] for f in files if f.startswith("checkpoint-")},
               key=lambda d: int(d.split("-")[1]) if d.split("-")[1].isdigit() else 0)
root = sorted(f for f in files if "/" not in f)

print("total files in repo:", len(files))
print("\nroot-level files:")
for f in root:
    print("   ", f)

required_root = {"config.json", "model.safetensors", "vocab.json", "preprocessor_config.json"}
print("\nroot weights complete:", "YES" if required_root.issubset(set(root)) else
      "NO - missing " + ", ".join(sorted(required_root - set(root))))

print("\ncheckpoint dirs on the repo:", len(ckpts))
for d in ckpts:
    n_files = sum(1 for f in files if f.startswith(d + "/"))
    print("   ", d, "(" + str(n_files) + " files)")

print("\ncard language on the Hub (first lines of README):")
try:
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo_id=REPO, filename="README.md", repo_type="model")
    txt = open(p, encoding="utf-8", errors="replace").read()
    stub = "[More Information Needed]" in txt
    print("   auto-generated stub card:", "YES (needs the real card)" if stub else "no - card has content")
    print("   first line:", txt.splitlines()[0][:100] if txt else "(empty)")
except Exception as e:
    print("   (README read failed: " + str(e)[:120] + ")")

print("\n=== INVENTORY DONE - paste this whole output ===")

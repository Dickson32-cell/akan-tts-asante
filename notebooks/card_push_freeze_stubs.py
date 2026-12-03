# CARD PUSH v3: fills the two public freeze-repo stubs (akan-twi-mms-freeze + -freeze43).
# README-only pushes; re-uses the notebook's HfApi session; verifies each upload by Hub read-back
# and prints the new commit ids.
import urllib.request

PIN = "20a9f7a6c91482d1cfe2010d4604bf7175bee449"
RAW = "https://raw.githubusercontent.com/Dickson32-cell/akan-tts-asante/" + PIN + "/model_card/"
FILES = [("README-freeze-repo.md", "Dickson32-cell/akan-twi-mms-freeze"),
         ("README-freeze43-repo.md", "Dickson32-cell/akan-twi-mms-freeze43")]

from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
who = api.whoami()
assert who["name"] == "Dickson32-cell", (who, "no valid HF session - rerun an earlier push or login")

for fname, repo in FILES:
    text = urllib.request.urlopen(RAW + fname, timeout=60).read().decode("utf-8")
    key_markers = {"README-freeze-repo.md": "First freeze-ablation", "README-freeze43-repo.md": "second freeze run"}
    assert key_markers[fname] in text and "9.09 h" in text, ("sanity fail", fname)
    api.upload_file(path_or_fileobj=text.encode("utf-8"), path_in_repo="README.md",
                    repo_id=repo, repo_type="model",
                    commit_message="Model card: freeze ablation recipe, measured-family attribution, limitations")
    # read-back + commit id
    f = hf_hub_download(repo, "README.md", force_download=True)
    t = open(f, encoding="utf-8").read()
    hist = urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/commits/main", timeout=30).read().decode()
    top = hist.split('"')[1] if hist.startswith("[") else ""
    print(f"{repo}: card {len(t)} chars | README has recipe: {'12 epochs' in t} | top commit starts: {top[:7]}", flush=True)
print("BOTH STUBS FILLED - paste this output", flush=True)

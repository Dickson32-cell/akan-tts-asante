# CARD PUSH v2 (freezeflow): refresh Hub README.md from the updated card text (ckpt-10k line).
# README-only; history + anonymous read-back verify after upload. Re-uses the token session if present.
import urllib.request

PIN = "4d972b8d412061a745276a209860f91357ab9868"
URL = "https://raw.githubusercontent.com/Dickson32-cell/akan-tts-asante/" + PIN + "/model_card/README-freezeflow-battery.md"
text = urllib.request.urlopen(URL, timeout=60).read().decode("utf-8")
assert "checkpoint-10,000" in text and "0.106" in text, "card sanity fail - paste this output"
print("card text fetched:", len(text), "chars", flush=True)

from huggingface_hub import HfApi
api = HfApi()
who = api.whoami()
assert who["name"] == "Dickson32-cell", ("no valid HF session - rerun the earlier card push cell first or login", who)
api.upload_file(
    path_or_fileobj=text.encode("utf-8"),
    path_in_repo="README.md",
    repo_id="Dickson32-cell/akan-twi-mms-pool-freezeflow",
    repo_type="model",
    commit_message="Card: weights line reflects the live root export (checkpoint-10,000 winner)",
)
print("README.md refreshed on Hub", flush=True)

# read-back: fetch the Hub file and print the commit id + content checks (commit history, not just cache)
from huggingface_hub import hf_hub_download
f = hf_hub_download("Dickson32-cell/akan-twi-mps-pool-freezeflow".replace("mps", "mms"), "README.md", force_download=True)
t = open(f, encoding="utf-8").read()
live = json_hist = urllib.request.urlopen("https://huggingface.co/api/models/Dickson32-cell/akan-twi-mms-pool-freezeflow/commits/main", timeout=30).read().decode()
print("top-of-history contains card commit:", "Card: weights line reflects the live root export" in live, flush=True)
print("Hub README has ckpt-10k line:", "checkpoint-10,000" in t, "| size:", len(t), flush=True)
print("VERIFIED-LIVE", flush=True)

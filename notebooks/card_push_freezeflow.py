# Akan TTS - CARD PUSH (freezeflow): replaces the Hub README.md with the verified battery card.
# Fetches the card text from this pinned commit and uploads ONLY README.md. No weights touched.
import urllib.request

PIN = "06e6caa9bfe95d045c75eb33965ce074a0aadef0"
URL = "https://raw.githubusercontent.com/Dickson32-cell/akan-tts-asante/" + PIN + "/model_card/README-freezeflow-battery.md"
text = urllib.request.urlopen(URL, timeout=60).read().decode("utf-8")
assert "0.106" in text and "Table 3" in text and "Integrity" in text, "card content sanity fail - paste this output"
print("card text fetched:", len(text), "chars", flush=True)

from getpass import getpass
from huggingface_hub import login
login(getpass("Paste your HF WRITE token (hidden): "))
from huggingface_hub import HfApi
api = HfApi()
who = api.whoami()
assert who["name"] == "Dickson32-cell", ("wrong HF account", who["name"])
api.upload_file(
    path_or_fileobj=text.encode("utf-8"),
    path_in_repo="README.md",
    repo_id="Dickson32-cell/akan-twi-mms-pool-freezeflow",
    repo_type="model",
    commit_message="Battery card: measured CER/WER with CI, integrity-corrected rows (7 of 1245), speaker-sim CIs, limitations",
)
print("README.md uploaded to Dickson32-cell/akan-twi-mms-pool-freezeflow", flush=True)

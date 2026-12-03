# Akan TTS - REPAIR LOADER: patch manuscript_battery part-1's twi_ref stage into a Drive-link
# fetch (works on any notebook host), then run the repair. No manual upload dialogs needed.
import urllib.request

_P1 = "https://raw.githubusercontent.com/Dickson32-cell/akan-tts-asante/66f70f9051d20fddfb8310e96f04dbc2f9ff6320/notebooks/manuscript_battery.py"
_R = "https://raw.githubusercontent.com/Dickson32-cell/akan-tts-asante/e1e56c0e8b08f130fa141c75832ced551ace3754/notebooks/battery_repair.py"

src = urllib.request.urlopen(_P1, timeout=60).read().decode("utf-8")

_a = src.find('KAGGLE = Path("/kaggle").exists()')
_b = src.find('_cand = list((WORK / "twi_ref")')
assert 0 < _a < _b, ("part-1 stage-2 anchor drift - paste this output", _a, _b)
old_block = src[_a:_b]

new_block = '''KAGGLE = Path("/kaggle").exists()
print("platform:", "KAGGLE" if KAGGLE else "Colab", flush=True)
print("== STAGE 2: twi_ref (disk or Google Drive link) ==", flush=True)
_CANDS = (list(Path("/kaggle/input").rglob("twi_ref.zip")) if KAGGLE else [])
if _CANDS:
    with zipfile.ZipFile(_CANDS[0]) as _z:
        _z.extractall(WORK / "twi_ref")
    print("twi_ref: found as Kaggle Input:", _CANDS[0], flush=True)
else:
    import re as _re
    _dlink = input("Paste the Google Drive SHARE link of twi_ref.zip: ").strip()
    _m = _re.search(r"/d/([A-Za-z0-9_-]+)", _dlink) or _re.search(r"[?&]id=([A-Za-z0-9_-]+)", _dlink)
    assert _m, "that is not a Drive share link - use Share > Copy link, then rerun"
    urllib.request.urlretrieve("https://drive.google.com/uc?export=download&id=" + _m.group(1), WORK / "twi_ref.zip")
    _sz = (WORK / "twi_ref.zip").stat().st_size
    assert _sz > 1000000, ("Drive download too small (%d bytes) - the share must be Anyone with the link: Viewer; check and rerun" % _sz)
    with zipfile.ZipFile(WORK / "twi_ref.zip") as _z:
        _z.extractall(WORK / "twi_ref")
    print("twi_ref: fetched from Drive OK (%d bytes)" % _sz, flush=True)

'''

src_patched = src.replace(old_block, new_block)
compile(src_patched, "part1_stage2_drive", "exec")
print("stage-2 patch applied (Drive-link fetch; no upload dialogs)", flush=True)
exec(src_patched)
exec(urllib.request.urlopen(_R, timeout=60).read().decode("utf-8"))

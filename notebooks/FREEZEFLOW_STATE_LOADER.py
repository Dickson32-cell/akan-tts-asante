import urllib.request
B = "https://raw.githubusercontent.com/Dickson32-cell/akan-tts-asante/"
exec(urllib.request.urlopen(B + "PINSHA/notebooks/freezeflow_state_cell.py", timeout=60).read().decode("utf-8"))

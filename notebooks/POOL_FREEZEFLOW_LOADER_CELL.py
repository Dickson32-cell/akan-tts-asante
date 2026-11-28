import urllib.request
B = "https://raw.githubusercontent.com/Dickson32-cell/akan-tts-asante/"
exec(urllib.request.urlopen(B + "0c0f11e" + "/notebooks/pool_stage1.py", timeout=60).read().decode("utf-8").replace("_PIN_", "0c0f11e"))
exec(urllib.request.urlopen(B + "9132a03" + "/notebooks/pool_freezeflow_stage7.py", timeout=60).read().decode("utf-8").replace("_PIN_", "9132a03"))

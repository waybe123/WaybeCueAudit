import os, io, wave, tempfile, time, json
from pathlib import Path
import waybecueaudit.engine as e
import numpy as np

os.environ["CUE_MODEL"] = str(Path(os.environ["CUE_MODEL"]).resolve())
clip = e.decode_audio("jfk.flac")
a = np.concatenate([clip, np.zeros(16000 * 171), clip])
buf = io.BytesIO()
with wave.open(buf, "wb") as f:
    f.setparams((1, 2, 16000, 0, "NONE", "none"))
    f.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())
data = buf.getvalue()
original = e.recognize
calls = []


def interrupted(x, t, o):
    calls.append(t)
    if len(calls) == 2:
        raise InterruptedError
    return original(x, t, o)


os.chdir(tempfile.mkdtemp(dir="."))
e.recognize = interrupted
try:
    e.run(data, ".wav", {})
except InterruptedError:
    pass
r = e.run(data, ".wav", {})
assert len(calls) == 3 and calls[1] == calls[2]
e.recognize = original
os.chdir(tempfile.mkdtemp(dir="."))
assert e.run(data, ".wav", {}) == r
print(len(a) / 16000, calls, r["captions.srt"])

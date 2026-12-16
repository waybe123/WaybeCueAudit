"""Run in a fresh folder with model paths set. Windows GPU benchmark."""

import importlib, sys, time, json, io, zipfile, threading, platform, tempfile, os, hashlib
from pathlib import Path
import psutil

pkg, device, filename = sys.argv[1:4]
path = Path(filename).resolve()
data = path.read_bytes()
app = importlib.import_module(pkg)
import onnxruntime as ort
import pynvml as nv

nv.nvmlInit()
gpu = nv.nvmlDeviceGetHandleByIndex(0)
samples = []
stop = threading.Event()


def poll():
    while not stop.is_set():
        samples.append(nv.nvmlDeviceGetMemoryInfo(gpu).used / 2**20)
        stop.wait(0.02)


sessions = []
orig = ort.InferenceSession


class Profile(orig):
    def __init__(self, *args, **kwargs):
        args = list(args)
        if len(args) > 1:
            options = args[1]
        else:
            options = kwargs.setdefault("sess_options", ort.SessionOptions())
        options.enable_profiling = True
        options.profile_file_prefix = "session" + str(len(sessions))
        super().__init__(*args, **kwargs)
        sessions.append(self)


ort.InferenceSession = Profile
thread = threading.Thread(target=poll, daemon=True)
thread.start()
result = dict(
    gpu=nv.nvmlDeviceGetName(gpu),
    driver=nv.nvmlSystemGetDriverVersion(),
    python=platform.python_version(),
    ort=ort.__version__,
    device=device,
    input=path.name,
    sha256=hashlib.sha256(data).hexdigest(),
)
with tempfile.TemporaryDirectory() as tmp:
    old = os.getcwd()
    os.chdir(tmp)
    try:
        t = time.perf_counter()
        value = app.process(path.name, data, dict(device=device))
        result["elapsed_s"] = round(time.perf_counter() - t, 4)
        stop.set()
        thread.join()
        result.update(
            peak_working_set_mib=round(
                psutil.Process().memory_info().peak_wset / 2**20, 1
            ),
            board_before_mib=round(samples[0]),
            board_peak_mib=round(max(samples)),
        )
        counts = {}
        for session in sessions:
            for event in json.loads(Path(session.end_profiling()).read_bytes()):
                provider = event.get("args", {}).get("provider")
                if provider:
                    counts[provider] = counts.get(provider, 0) + 1
        result["profiled_nodes"] = counts
        archive = zipfile.ZipFile(io.BytesIO(value))
        assert archive.testzip() is None
        if "cue" in pkg:
            backend = app.engine.model(device).model
            result.update(
                backend=backend.device,
                compute_type=backend.compute_type,
                transcript=archive.read("text.txt").decode(),
            )
            assert backend.device == device
        else:
            if device == "cuda":
                assert counts.get("CUDAExecutionProvider", 0) > 0, counts
            if "page" in pkg:
                result["extracted"] = [
                    p["text"] for p in json.loads(archive.read("ledger.json"))
                ]
            else:
                result["mask_sha256"] = hashlib.sha256(
                    archive.read("mask.png")
                ).hexdigest()
    finally:
        os.chdir(old)
print(json.dumps(result, ensure_ascii=False))

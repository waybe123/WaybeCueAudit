"""Optional isolated CUDA runtime. Keep the CPU installation intact."""

import os, sys, subprocess
from pathlib import Path

_handles = []


def activate():
    runtime = Path(os.environ.get("WAYBE_GPU", Path(sys.prefix) / "gpu")).resolve()
    if not runtime.is_dir():
        return
    sys.path.insert(0, str(runtime))
    for directory in runtime.glob("nvidia/*/bin"):
        if os.name == "nt":
            _handles.append(os.add_dll_directory(str(directory)))
        os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")


def free_mb() -> int:
    try:
        return int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                    "-i",
                    "0",
                ],
                timeout=3,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def select(st, label):
    available = free_mb()
    if available:
        st.caption(f"GPU 0 · {available} MiB free")
    return st.selectbox(
        label,
        ["cpu", "cuda"],
        help="CUDA needs the optional GPU installation. CPU works offline without it.",
    )


def verify(session):
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA unavailable. Run setup-gpu.cmd or choose CPU.")
    session.disable_fallback()

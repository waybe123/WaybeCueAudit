from pathlib import Path
import hashlib, urllib.request

files = {
    "config.json": (
        "https://huggingface.co/Systran/faster-whisper-tiny/resolve/d90ca5fe260221311c53c58e660288d3deb8d356/config.json",
        "a73a28cdfe1c43ccc7202fa333d1f89c202477271407ae9a7f19afa52039cac8",
    ),
    "model.bin": (
        "https://huggingface.co/Systran/faster-whisper-tiny/resolve/d90ca5fe260221311c53c58e660288d3deb8d356/model.bin",
        "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1",
    ),
    "tokenizer.json": (
        "https://huggingface.co/Systran/faster-whisper-tiny/resolve/d90ca5fe260221311c53c58e660288d3deb8d356/tokenizer.json",
        "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
    ),
    "vocabulary.txt": (
        "https://huggingface.co/Systran/faster-whisper-tiny/resolve/d90ca5fe260221311c53c58e660288d3deb8d356/vocabulary.txt",
        "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
    ),
}
root = Path("models")
root.mkdir(exist_ok=True)
for name, (url, digest) in files.items():
    dest = root / name
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
        continue
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as f:
        while chunk := r.read(1024 * 1024):
            f.write(chunk)
            print(name, f.tell(), "bytes", flush=True)
    if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
        raise ValueError(name)
    tmp.replace(dest)

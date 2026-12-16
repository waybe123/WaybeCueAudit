import os, json, csv, hashlib, io, tempfile
from pathlib import Path
from functools import lru_cache
import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

title = "WaybeCueAudit"
accent = "#38dfee"
extensions = "wav mp3 flac mp4 mkv m4a ogg webm".split()


def settings(st):
    return dict(
        device=st.selectbox("Compute", ["cpu", "cuda"]),
        prompt=st.text_area("Vocabulary / prompt"),
        beam=st.slider("Beam width", 1, 8, 1),
        language=st.text_input("Language code · blank for auto"),
    )


@lru_cache(1)
def model(device: str):
    if device not in ("cpu", "cuda"):
        raise ValueError("Invalid device")
    return WhisperModel(
        os.getenv("CUE_MODEL", "models"),
        device=device,
        compute_type="int8" if device == "cpu" else "float16",
        cpu_threads=4,
        local_files_only=True,
    )


def recognize(x, offset, o):
    parts, info = model(o.get("device", "cpu")).transcribe(
        x,
        beam_size=o.get("beam", 1),
        initial_prompt=o.get("prompt"),
        language=o.get("language") or None,
        word_timestamps=True,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    rows = []
    for s in parts:
        tokens = s.text.lower().split()
        flags = []
        if s.avg_logprob < -0.4:
            flags.append("weak score")
        if s.no_speech_prob > 0.45:
            flags.append("possible silence")
        if len(tokens) > 4 and len(set(tokens)) < len(tokens) * 0.55:
            flags.append("repeat")
        if s.end <= s.start or s.end > len(x) / 16000 + 0.05:
            flags.append("timing")
        rows.append(
            dict(
                start=s.start + offset,
                end=s.end + offset,
                text=s.text.strip(),
                speaker="",
                flags=", ".join(flags),
                score=s.avg_logprob,
                language=info.language,
                words=[(w.start + offset, w.end + offset, w.word) for w in s.words],
            )
        )
    return rows


def stamp(t: float) -> str:
    m, ms = divmod(round(t * 1000), 1000)
    m, s = divmod(m, 60)
    h, m = divmod(m, 60)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def export(rows):
    txt = []
    srt = []
    vtt = ["WEBVTT\n"]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["start", "end", "speaker", "text"])
    for i, r in enumerate(rows, 1):
        line = (r["speaker"] + ": " if r["speaker"] else "") + r["text"]
        txt.append(line)
        timing = stamp(r["start"]) + " --> " + stamp(r["end"])
        srt.append(f"{i}\n{timing}\n{line}\n")
        vtt.append(timing.replace(",", ".") + "\n" + line + "\n")
        w.writerow([r["start"], r["end"], "'" + r["speaker"], "'" + r["text"]])
    return {
        "cues.json": json.dumps(rows, ensure_ascii=False),
        "captions.srt": "\n".join(srt),
        "captions.vtt": "\n".join(vtt),
        "text.txt": "\n".join(txt),
        "notes.md": "\n\n".join(txt),
        "cues.csv": buf.getvalue(),
    }


def run(data: bytes, ext: str, o: dict) -> dict:
    x = decode_audio(io.BytesIO(data))
    key = hashlib.sha256(
        data
        + json.dumps([o, os.getenv("CUE_MODEL", "models")], sort_keys=True).encode()
    ).hexdigest()
    root = Path(".cues") / key
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    a = 0
    while a < len(x):
        b = min(a + 16000 * 180, len(x))
        if b < len(x):
            power = np.abs(x[b - 160000 : b]).reshape(-1, 1600).mean(1)
            b = b - 160000 + 1600 * int(power.argmin()) + 800
        p = root / f"{a}-{b}.json"
        if not p.exists():
            chunk = recognize(x[a:b], a / 16000, o)
            with tempfile.NamedTemporaryFile(dir=root, delete=False, mode="w") as f:
                json.dump(chunk, f)
            os.replace(f.name, p)
        rows.extend(json.loads(p.read_text()))
        a = b
    return export(rows) | {"settings.json": json.dumps(o)}


def preview(st, data, name, z, o, key):
    x = decode_audio(io.BytesIO(data))
    n = max(1, len(x) // 800)
    st.area_chart(
        np.abs(x[: len(x) // n * n].reshape(-1, n)).max(1), height=95, color=accent
    )
    rows = json.loads(z.read("cues.json"))
    if not rows:
        st.warning("No speech detected")
        return
    import pandas as pd

    fields = ["start", "end", "speaker", "text", "flags"]
    df = st.data_editor(pd.DataFrame(rows)[fields], disabled=["flags"], key=key)
    edited = df.fillna("").to_dict("records")
    i = st.selectbox(
        "Review cue",
        range(len(rows)),
        format_func=lambda j: f"{j + 1} · " + str(edited[j]["text"]),
    )
    r = edited[i]
    if any(
        not isinstance(t["start"], (float, int))
        or not isinstance(t["end"], (float, int))
        or not 0 <= t["start"] < t["end"] <= len(x) / 16000 + 0.1
        for t in edited
    ):
        st.error("Check cue times")
        return
    clip = x[int(r["start"] * 16000) : int(r["end"] * 16000)]
    st.audio(clip, sample_rate=16000)
    if st.button("Retry cue · beam 5"):
        st.session_state["alt" + key + str(i)] = " ".join(
            t["text"] for t in recognize(clip, 0, o | {"beam": 5})
        )
    alt = st.session_state.get("alt" + key + str(i))
    if alt and st.checkbox("Use alternative · " + alt, key="use" + key + str(i)):
        r["text"] = alt
    find = st.text_input("Find in all cues", key="find" + key)
    if find:
        replacement = st.text_input("Replace in export", key="replace" + key)
        for cue in edited:
            cue["text"] = cue["text"].replace(find, replacement)
    st.code(export(edited)["captions.srt"][:1800])
    for k, v in export(edited).items():
        st.download_button(k, v, k)

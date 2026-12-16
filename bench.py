from waybecueaudit.engine import *
import time, jiwer, sys, re

data = Path(sys.argv[1]).read_bytes()
x = decode_audio(io.BytesIO(data))
ref = "and so my fellow americans ask not what your country can do for you ask what you can do for your country"
for beam in (1, 5):
    t = time.perf_counter()
    rows = recognize(x, 0, dict(beam=beam))
    elapsed = time.perf_counter() - t
    hyp = re.sub("[^a-z ]", "", " ".join(r["text"] for r in rows).lower())
    print(
        beam,
        hyp,
        jiwer.wer(ref, hyp),
        jiwer.cer(ref, hyp),
        elapsed,
        elapsed * 16000 / len(x),
    )
a = run(data, ".flac", {})
Path("examples/jfk.srt").write_text(a["captions.srt"])
assert a == run(data, ".flac", {})
print("cache replay identical")

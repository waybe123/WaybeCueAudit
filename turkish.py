"""Pass the Google FLEURS tr_tr test shard 0 and cpu or cuda."""

import io, sys, re, json
import pyarrow.parquet as pq
import jiwer
from waybecueaudit.engine import recognize, decode_audio


def normalize(text):
    return " ".join(
        re.sub(r"[^\w\s]", "", text.replace("I", "ı").replace("İ", "i").lower()).split()
    )


def main():
    rows = next(pq.ParquetFile(sys.argv[1]).iter_batches(batch_size=10)).to_pylist()
    reference = []
    standard = []
    adaptive = []
    retries = 0
    for row in rows:
        x = decode_audio(io.BytesIO(row["audio"]["bytes"]))
        cues = recognize(x, 0, dict(language="tr", device=sys.argv[2]))
        reference.append(normalize(row["transcription"]))
        standard.append(normalize(" ".join(c["text"] for c in cues)))
        for c in cues:
            if c["flags"]:
                retries += 1
                clip = x[int(c["start"] * 16000) : int(c["end"] * 16000)]
                alt = recognize(
                    clip, 0, dict(language="tr", device=sys.argv[2], beam=5)
                )
                if alt:
                    c["text"] = " ".join(a["text"] for a in alt)
        adaptive.append(normalize(" ".join(c["text"] for c in cues)))
    print(
        json.dumps(
            dict(
                device=sys.argv[2],
                rows=len(rows),
                retried=retries,
                standard_wer=jiwer.wer(reference, standard),
                standard_cer=jiwer.cer(reference, standard),
                retry_wer=jiwer.wer(reference, adaptive),
                retry_cer=jiwer.cer(reference, adaptive),
            )
        )
    )


if __name__ == "__main__":
    main()

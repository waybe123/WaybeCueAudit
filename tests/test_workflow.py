import pytest, io, zipfile, json
from waybecueaudit import process, device


def test_gpu_fallback_rejected():
    class Session:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    with pytest.raises(RuntimeError):
        device.verify(Session())


def test_zip():
    from waybecueaudit.engine import export

    row = dict(start=3.4, end=5.1, speaker="Ayşe", text="Merhaba, dünya")
    result = export([row])
    assert "00:00:03.400 --> 00:00:05.100" in result["captions.vtt"]
    assert "Ayşe: Merhaba" in result["captions.srt"]
    assert json.loads(result["cues.json"]) == [row]

import pytest
from waybecueaudit import process


def test_reject():
    with pytest.raises(ValueError):
        process("input.exe", b"", {})


def test_corrupt():
    from waybecueaudit.engine import extensions

    with pytest.raises(Exception):
        process("bad." + extensions[0], b"broken", {})


from waybecueaudit.engine import stamp, export


def test_time():
    assert stamp(3599.9999) == "01:00:00,000"
    assert export([])["captions.vtt"].startswith("WEBVTT")

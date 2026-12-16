# WaybeCueAudit

Review offline subtitles, listen to individual cues and retry uncertain speech without rerunning an entire file.

**0.1.0 development preview** · Windows 11 · Python 3.12 · local processing

![Running application](docs/images/screenshot.png)

## Start

Run python models.py once in the project folder. Cancel with Ctrl+C. Set CUE_MODEL to an absolute model directory for use elsewhere. Launch start.cmd with a working Python 3.12 launcher or install in a dedicated environment.

```powershell
py -3.12 -m venv .env
.env/Scripts/python -m pip install .
.env/Scripts/waybecueaudit
```

Drop files, add to queue, then run pending jobs. SQLite stores inputs, options and results locally in the working directory. Retry failed jobs after correcting missing dependencies. Limit 64 MiB per file. Use a private writable folder and a single session.

## Automation

Run `waybecueaudit input1 input2` for adjacent ZIPs (use fresh output names). For Python use `from waybecueaudit import process` and call `process(filename, data_bytes, options_dict)`. See engine.py for settings. Run `waybecueaudit --api` for loopback HTTP.

```
curl.exe -H "X-Local: 1" -F "file=@INPUT" http://127.0.0.1:5000/convert -o results.zip
```

## Architecture and limits

PyAV decodes the full audio to RAM. At most 180 seconds per inference window, with cuts near low energy and Silero VAD inside faster-whisper. Atomic JSON checkpoints in .cues use audio bytes, settings and model path. Change paths when changing weights. The review table edits speaker, timing and text. Per-cue alternatives use beam 5. Individual download buttons export edits. The ZIP retains original words and scores. Edits are session-only. Flags use log score, repetition, timing and silence heuristics, never calibrated probabilities.

No diarization, automatic VRAM selection, mid-job pause or durable edit history yet. CPU INT8 tested. CUDA FP16 needs compatible NVIDIA libraries and remains experimental.

## Reproduce the measurements

Install jiwer. Run python bench.py jfk.flac using [OpenAI's test clip](https://github.com/openai/whisper/blob/main/tests/jfk.flac). Columns give beam, normalized hypothesis, WER, CER, seconds and real-time factor. Beam 1 includes model startup, beam 5 reuses the model. This compares full passes on one cue. No quality difference, no multi-window interruption or Turkish test.

[Raw results](docs/results.txt) · [Benchmark environment](docs/environment.txt) · [Examples](examples)

Windows 11, i7-12700H, 16 GB, RTX 3060 Laptop present but unused. CPU tests on small deterministic inputs. No peak memory instrumentation or external competitor suite. See [dependency notes](NOTICE.md).

## Troubleshooting and roadmap

If imports fail, verify the interpreter and reinstall in a fresh environment. For memory errors use smaller inputs. Check the terminal traceback for the failing stage. Planned work includes broader regression fixtures, cancellation controls and resource telemetry. See [security limitations](SECURITY.md).

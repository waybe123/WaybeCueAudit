# WaybeCueAudit

Review offline subtitles, listen to individual cues and retry uncertain speech without rerunning an entire file.

**1.0.0** · Windows 11 · Python 3.12 · local processing

![Running application](docs/images/screenshot.png)

## Start

start.cmd fetches missing models. For manual installation run python models.py once from the project directory. Ctrl+C cancels a download. Set CUE_MODEL to an absolute model directory for use elsewhere. Launch start.cmd with a working Python 3.12 launcher or install in a dedicated environment.

```powershell
py -3.12 -m venv .env
.env/Scripts/python -m pip install .
.env/Scripts/waybecueaudit
```

Drop files, add to queue, then run pending jobs. SQLite stores inputs, options and results locally in the working directory. Retry failed jobs after correcting missing dependencies. Limit 64 MiB per file. Use a private writable folder and a single session.

## Batch controls and optional NVIDIA setup

Save presets as JSON and upload them to override the controls for new jobs. Pause interrupts the active worker. Resume restarts an unfinished file, retaining completed jobs. Cancelled entries stay out of the batch until explicitly resumed. Use one local session per working folder.

After the first installation, close the app and run setup-gpu.cmd with several GB free. Restart and choose cuda for new jobs. The optional packages are isolated in .env/gpu. To reuse an existing compatible directory, set WAYBE_GPU to its absolute path instead. Only use a trusted directory since it contains native code. CPU is the default. CUDA errors are reported. The app does not automatically lower quality.

## Automation

Run `waybecueaudit input1 input2` for adjacent ZIPs (use fresh output names). For Python use `from waybecueaudit import process` and call `process(filename, data_bytes, options_dict)`. See engine.py for settings. Run `waybecueaudit --api` for loopback HTTP.

```
curl.exe -H "X-Local: 1" -F "file=@INPUT" http://127.0.0.1:5000/convert -o results.zip
```

## Architecture and limits

PyAV decodes the full audio to RAM. At most 180 seconds per inference window, with cuts near low energy and Silero VAD inside faster-whisper. Atomic JSON checkpoints in .cues use audio bytes, settings and model path. Change paths when changing weights. The review table edits speaker, timing and text. Per-cue alternatives use beam 5. Individual download buttons export edits. The ZIP retains original words and scores. Use Save revision to persist edits in CueRevisions.sqlite. The original ZIP stays unchanged. Download the revision log to audit saved versions. Flags use log score, repetition, timing and silence heuristics, never calibrated probabilities.

The bundled configuration uses multilingual Tiny. CUE_MODEL accepts another trusted local faster-whisper directory. The VRAM guidance applies only to Tiny. CPU INT8 and CUDA FP16 were tested. Assign speakers manually. Pause preserves completed audio windows. No automatic speaker diarization.

## Reproduce the measurements

Install jiwer. Run python bench.py jfk.flac using [OpenAI's test clip](https://github.com/openai/whisper/blob/main/tests/jfk.flac). Columns give beam, normalized hypothesis, WER, CER, seconds and real-time factor. Beam 1 includes model startup, beam 5 reuses the model. This compares full passes on one cue. No quality difference on this single clip. See hardware.md for Turkish results and recovery.

[Raw results](docs/results.txt) · [Benchmark environment](docs/environment.txt) · [Examples](examples)

Windows 11, i7-12700H, 16 GB, RTX 3060 Laptop 6 GB. See the [CPU and GPU comparison](docs/hardware.md) for timing, memory and limitations. No external competitor suite. See [dependency notes](NOTICE.md).

## Troubleshooting and roadmap

If imports fail, verify the interpreter and reinstall in a fresh environment. For memory errors use smaller inputs. Check the terminal traceback for the failing stage. Planned work includes more independent benchmarks and broader hardware testing. See [security limitations](SECURITY.md).

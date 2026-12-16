# RTX 3060 Laptop and CPU

Windows 11 · i7-12700H · 16 GB RAM · RTX 3060 Laptop 6 GB · driver 610.91 · Python 3.12.9 · ONNX Runtime GPU 1.22.0. See setup-gpu.cmd for CUDA dependency versions.

| Input | Device | Seconds | Peak process RAM MiB | Board before / peak MiB |
|---|---|---:|---:|---:|
| jfk.flac | cuda | 0.8071 | 831.8 | 463 / 706 |
| jfk.flac | cpu | 0.9531 | 273.0 | 463 / 463 |
| tr.wav | cuda | 0.7791 | 832.2 | 463 / 706 |
| tr.wav | cpu | 1.0299 | 272.6 | 463 / 463 |

Run from the installed environment with GPU dependencies, absolute model paths where applicable and a fresh process per measurement. Use python hardware.py waybecueaudit cuda INPUT and repeat with cpu. [Raw data](hardware.json) includes SHA256, backend and ONNX node execution counts. Single runs include initialization inside process(), inference and ZIP generation, exclude Python startup and imports of the application. OS and driver caches may already be warm. Board usage is sampled every 20 ms via NVML across all applications. It is not per-process VRAM. Earlier OCR profiling collided on Windows filenames. Separate profile names per session fixed this. Results are descriptive, not a general speed claim.

Whisper runs in CTranslate2 FP16 on CUDA or INT8 on CPU. The profiled ONNX nodes here are the CPU voice detector. Model revision d90ca5fe260221311c53c58e660288d3deb8d356. Use the JFK file linked in README or the first audio bytes from the Turkish shard below.

### Turkish speech

Install jiwer and pyarrow. Download [FLEURS tr_tr test shard 0](https://huggingface.co/api/datasets/google/fleurs/parquet/tr_tr/test/0.parquet) from [Google FLEURS](https://huggingface.co/datasets/google/fleurs), CC BY 4.0. Run python turkish.py 0.parquet cuda and repeat with cpu. First ten recordings in shard order, Turkish forced, punctuation removed, no random sampling. The retry experiment replaces every flagged cue with its beam-5 alternative when available. The UI requires explicit acceptance. On both devices WER regressed. GPU CER improved. Tiny is error-prone on these samples.

| Device | Baseline WER | Retry WER | Baseline CER | Retry CER |
|---|---:|---:|---:|---:|
| CPU | 53.11% | 61.02% | 17.30% | 19.83% |
| CUDA | 51.98% | 52.54% | 18.76% | 16.62% |

Run recovery.py alongside jfk.flac with CUE_MODEL set. A controlled interruption on the second window of 193 s produced starts at 0, 170.05, 170.05 seconds including retry. Result matched uninterrupted processing. No speaker or timestamp accuracy claim.
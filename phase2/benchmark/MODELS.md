# STT model comparison

Run from the repository root with the existing Phase 2 virtual environment active.

1. Install additional lightweight inference bindings: `python -m pip install -r phase2/benchmark/requirements-models.txt`.
2. Install the prebuilt Linux x86-64 **CPU** archive of [NVIDIA NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp/releases) (0.3.0 or newer, with HTTP/realtime server support). Extract it and put its binary directory on PATH, or set NEMO_SPEECH_BIN to the absolute executable path. Verify `nemo-speech serve --help`. The benchmark launches/stops its own loopback server; do not start another model service.
3. Run `npx tsx phase2/benchmark/server.ts`. Open http://localhost:3001. Select Svarah/10 samples for a smoke test, then 100 for comparison. Models download on first use and cache locally. Svarah still requires HF dataset access.
4. Download the JSON report after completion (including any failed model errors).

| Configuration | Runtime | Device | Precision / decoding |
| --- | --- | --- | --- |
| Whisper Small.en | faster-whisper | CUDA (STT_DEVICE=cpu optional) | INT8, beam 5, built-in Silero VAD |
| Moonshine Medium Streaming | moonshine-voice | CPU | package default |
| NVIDIA FastConformer 114M | sherpa-onnx | CPU | dynamic INT8 except first conv FP32, CTC greedy |
| NVIDIA Nemotron English 0.6B | NeMo-Speech.cpp | CPU | GGUF Q8_0, native RNNT |

The FastConformer checkpoint is NVIDIA's CC BY 4.0 model, exported by [jjtwitt](https://huggingface.co/jjtwitt/sherpa-onnx-nemo-fastconformer-ctc-en-80ms-ccby) from NVIDIA's streaming multi model at 80ms look-ahead. It is a third-party export, not an NVIDIA-maintained ONNX release. Nemotron is [NVIDIA's original English streaming model](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b), not the newer multilingual variant. Moonshine uses the official [native streaming package](https://github.com/moonshine-ai/moonshine).

Each model runs sequentially in an isolated child process and warms once outside scoring. The same cached sample manifest, reference normalization and JiWER corpus calculation are used. Whisper's benchmark configuration is explicit and does not touch the live microphone worker (phase2/stt.py).

Native streaming uses one independent stateful session per recording, 200ms PCM transport frames and no external VAD/chunking; FastConformer adds 500ms zero tail for finalization. Transport frames are not standalone inference requests. The simulator sends frames as fast as possible, not in real time. First partial timing measures wall time inside the native worker, not user-perceived latency. Nemotron partial events can arrive during buffered transport and have no known audio timestamp. Native compute-only timing is unavailable: report null, not zero. Use processing RTF for comparison across runtimes (includes worker IPC, conversion and finalization; excludes load/download/warmup). Whisper inference RTF remains available for historical comparison. Native graph uses per-recording processing duration and counts each recording as one session. Hardware/precision differ; this is a system-level, not parameter-matched comparison.

If CUDA libraries from the virtualenv cannot load, use your existing LD_LIBRARY_PATH setup or STT_DEVICE=cpu for a CPU-only comparison. Close the live Phase 2 app while benchmarking, to free GPU and system RAM.

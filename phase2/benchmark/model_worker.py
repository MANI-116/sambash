"""Isolated model process: one model per run, a new stream per recording."""
import base64
import importlib.metadata
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from math import gcd
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.signal import resample_poly

RATE = 16000
FRAME = 3200  # 200 ms transport frames, not independent inference windows.
FAST_REPO = 'jjtwitt/sherpa-onnx-nemo-fastconformer-ctc-en-80ms-ccby'
NEMO_REPO = 'nvidia/nemotron-speech-streaming-en-0.6b'


def text_of(transcript):
    return ' '.join(line.text.strip() for line in transcript.lines).strip()


class Whisper:
    def __init__(self):
        from faster_whisper import WhisperModel
        device = os.getenv('STT_DEVICE', 'cuda')
        self.model = WhisperModel('small.en', device=device, compute_type='int8')
        self.metadata = dict(model='small.en', runtime='faster-whisper', device=device,
                             quantization='int8', beamSize=5, internalVad=True, externalVad=False)

    def transcribe(self, audio, timestamps=False):
        started = time.perf_counter()
        segments, _ = self.model.transcribe(audio, language='en', beam_size=5, vad_filter=True,
                                            condition_on_previous_text=False, word_timestamps=timestamps)
        segments = list(segments)
        return dict(text=' '.join(s.text.strip() for s in segments).strip(),
                    words=[dict(word=w.word, start=w.start, end=w.end) for s in segments for w in (s.words or [])],
                    inferenceMs=round((time.perf_counter() - started) * 1000, 2))


class Moonshine:
    def __init__(self):
        from moonshine_voice import get_model_for_language, ModelArch, Transcriber
        path, arch = get_model_for_language('en', ModelArch.MEDIUM_STREAMING)
        self.model = Transcriber(path, arch, update_interval=0.2)
        self.metadata = dict(model='medium-streaming-en', runtime='moonshine-voice', device='cpu',
                             quantization='runtime default', frameMs=200, externalVad=False,
                             version=importlib.metadata.version('moonshine-voice'))

    def stream(self, audio, update):
        self.model.start()
        try:
            for start in range(0, len(audio), FRAME):
                end = min(start + FRAME, len(audio))
                self.model.add_audio(audio[start:end].tolist(), RATE)
                update(text_of(self.model.update_transcription()), end)
        finally:
            transcript = self.model.stop()
        return text_of(transcript)


class FastConformer:
    def __init__(self):
        import sherpa_onnx
        from huggingface_hub import hf_hub_download
        model = hf_hub_download(FAST_REPO, 'model.f_conv0.onnx')
        tokens = hf_hub_download(FAST_REPO, 'tokens.txt', revision=Path(model).parent.name)
        self.model = sherpa_onnx.OnlineRecognizer.from_nemo_ctc(
            tokens=tokens, model=model, num_threads=4, provider='cpu',
            enable_endpoint_detection=False, decoding_method='greedy_search')
        self.metadata = dict(model='FastConformer large 114M CTC 80ms', runtime='sherpa-onnx', device='cpu',
                             quantization='dynamic INT8 (first convolution FP32)', frameMs=200,
                             repository=FAST_REPO, revision=Path(model).parent.name, externalVad=False,
                             version=importlib.metadata.version('sherpa-onnx'))

    def stream(self, audio, update):
        stream = self.model.create_stream()
        for start in range(0, len(audio), FRAME):
            end = min(start + FRAME, len(audio))
            stream.accept_waveform(RATE, audio[start:end])
            while self.model.is_ready(stream):
                self.model.decode_stream(stream)
            update(self.model.get_result(stream), end)
        # Flush look-ahead with silence, not a second submission of source audio.
        stream.accept_waveform(RATE, np.zeros(RATE // 2, dtype=np.float32))
        stream.input_finished()
        while self.model.is_ready(stream):
            self.model.decode_stream(stream)
        return self.model.get_result(stream)


class Nemotron:
    def __init__(self):
        import websocket
        from huggingface_hub import hf_hub_download
        self.websocket = websocket
        executable = shutil.which(os.getenv('NEMO_SPEECH_BIN', 'nemo-speech'))
        if not executable:
            raise RuntimeError('Install NVIDIA NeMo-Speech.cpp CPU runtime; see phase2/benchmark/MODELS.md')
        model = hf_hub_download(NEMO_REPO, 'nemotron-speech-streaming-en-0.6b.q8_0.gguf')
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        self.url = f'ws://127.0.0.1:{port}/v1/audio/transcriptions/realtime'
        self.process = subprocess.Popen([executable, 'serve', '--asr-model', model, '--host', '127.0.0.1',
                                         '--port', str(port), '--no-ui', '--asr.backend.gpu', '-1',
                                         '--asr.backend.threads', '4', '--asr.batching.enabled=false',
                                         '--asr.endpointing.enable=false'], stdout=sys.stderr)
        try:
            until = time.monotonic() + 120
            while time.monotonic() < until:
                if self.process.poll() is not None:
                    raise RuntimeError('NeMo server exited during startup; check terminal output.')
                try:
                    with urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=1) as response:
                        json.load(response)
                    break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError('NeMo server startup timed out.')
        except BaseException:
            self.close()
            raise
        self.metadata = dict(model='Nemotron Speech Streaming en 0.6B', runtime='NeMo-Speech.cpp',
                             device='cpu', quantization='Q8_0', frameMs=200, repository=NEMO_REPO,
                             revision=Path(model).parent.name, externalVad=False)

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def stream(self, audio, update):
        # Unpaced replay; each frame is sent once. Server retains encoder state.
        ws = self.websocket.create_connection(self.url, timeout=90, http_proxy_host=None)
        try:
            def receive():
                event = json.loads(ws.recv())
                if event['type'] == 'error':
                    raise RuntimeError(str(event))
                return event

            if receive()['type'] != 'session.created':
                raise RuntimeError('Unexpected NeMo session response.')
            ws.send(json.dumps({'type': 'session.update', 'session': {'sample_rate': RATE}}))
            if receive()['type'] != 'session.updated':
                raise RuntimeError('NeMo session configuration failed.')
            pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype('<i2')
            for start in range(0, len(pcm), FRAME):
                ws.send_binary(pcm[start:start + FRAME].tobytes())
            ws.send(json.dumps({'type': 'input_audio_buffer.commit'}))
            finals = []
            committed = False
            # Wait for both final transcript and commit acknowledgement, regardless of order.
            while not (committed and finals):
                event = receive()
                kind = event['type']
                if kind.endswith('.delta'):
                    update(event.get('transcript', event.get('delta', '')), None)
                elif kind.endswith('.completed'):
                    finals.append(event['transcript'])
                elif kind == 'input_audio_buffer.committed':
                    committed = True
            return ' '.join(finals).strip()
        finally:
            ws.close()


MODELS = {'whisper': Whisper, 'moonshine': Moonshine, 'fastconformer': FastConformer, 'nemotron': Nemotron}


def main():
    # Keep native library logging out of the NDJSON protocol.
    out = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def emit(kind, **data):
        print(json.dumps(dict(type=kind, **data)), file=out, flush=True)

    def terminate(*_):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, terminate)
    model = None
    try:
        model = MODELS[sys.argv[1]]()
        emit('ready', model=model.metadata)
        for line in sys.stdin:
            request = json.loads(line)
            pcm = np.frombuffer(base64.b64decode(request['pcm']), dtype='<i2')
            rate = request['sampleRate']
            audio = pcm.astype(np.float32) / 32768
            divisor = gcd(rate, RATE)
            if rate != RATE:
                audio = resample_poly(audio, RATE // divisor, rate // divisor)
            if isinstance(model, Whisper):
                emit('transcript', **model.transcribe(audio, request.get('wordTimestamps', False)))
            else:
                started = time.perf_counter()
                last = None

                def update(text, end):
                    nonlocal last
                    if text and text != last:
                        last = text
                        emit('partial', text=text, sourceEndMs=round(end / RATE * 1000) if end is not None else None,
                             elapsedMs=round((time.perf_counter() - started) * 1000, 2))

                text = model.stream(audio, update)
                emit('transcript', text=text, processingMs=round((time.perf_counter() - started) * 1000, 2))
    except Exception as error:
        emit('error', message=str(error))
        sys.exit(1)
    finally:
        if model is not None and hasattr(model, 'close'):
            model.close()


if __name__ == '__main__':
    main()

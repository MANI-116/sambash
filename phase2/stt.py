import base64
import json
import os
import sys
import time
import tempfile
from pathlib import Path
from scipy.io.wavfile import write

import numpy as np
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
from math import gcd

model = WhisperModel("base.en", device=os.getenv("STT_DEVICE", "cuda"),
                     compute_type="int8")
print(json.dumps({"type": "ready"}), flush=True)

for line in sys.stdin:
    try:
        request = json.loads(line)
        audio = np.frombuffer(base64.b64decode(request["pcm"]), dtype="<i2")
        audio = audio.astype(np.float32) / 32768
        rate = request["sampleRate"]
        divisor = gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // divisor, rate // divisor)
        if os.getenv("STT_DEBUG_AUDIO") == "1":
            debug_dir = Path(tempfile.gettempdir()) / f"sambash-audio-{os.getuid()}"
            debug_dir.mkdir(mode=0o700, exist_ok=True)
            path = debug_dir / "latest.wav"
            write(str(path), 16000, audio.astype(np.float32))
            print(f"Debug audio: {path}", file=sys.stderr, flush=True)
        started = time.perf_counter()
        segments, _ = model.transcribe(audio, language="en", beam_size=1,
                                       vad_filter=True, condition_on_previous_text=False)
        transcript = " ".join(segment.text.strip() for segment in segments).strip()
        elapsed = (time.perf_counter() - started) * 1000
        print(json.dumps({"type": "transcript", "text": transcript,
                          "inferenceMs": round(elapsed),
                          "audioMs": round(len(audio) / 16)}), flush=True)
    except Exception as error:
        print(json.dumps({"type": "error", "message": str(error)}), flush=True)

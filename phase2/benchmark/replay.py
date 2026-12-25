"""Replay the same WAV through the actual Phase 2 STT worker."""
import ast
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from chunking import CONFIGURATIONS, get_windows, merge_overlap


def emit(event_type, **payload):
    print(json.dumps({"type": event_type, **payload}), flush=True)


def words(text):
    return re.findall(r"\w+(?:'\w+)?", text.lower())


def word_errors(reference, hypothesis):
    """Levenshtein distance in words (insertions, deletions, substitutions)."""
    expected, actual = words(reference), words(hypothesis)
    row = list(range(len(actual) + 1))
    for index, word in enumerate(expected, 1):
        next_row = [index]
        for column, other in enumerate(actual, 1):
            next_row.append(min(
                row[column] + 1,
                next_row[column - 1] + 1,
                row[column - 1] + (word != other),
            ))
        row = next_row
    return row[-1], len(expected)


def read_audio(encoded):
    rate, audio = wavfile.read(io.BytesIO(base64.b64decode(encoded, validate=True)))
    if rate <= 0 or len(audio) == 0 or len(audio) / rate > 180:
        raise ValueError("Choose a non-empty WAV no longer than 3 minutes.")
    if audio.dtype.kind == "f":
        normalized = audio.astype(np.float32)
    elif audio.dtype.kind == "u":
        midpoint = 2 ** (audio.dtype.itemsize * 8 - 1)
        normalized = (audio.astype(np.float32) - midpoint) / midpoint
    elif audio.dtype.kind == "i":
        normalized = audio.astype(np.float32) / (2 ** (audio.dtype.itemsize * 8 - 1))
    else:
        raise ValueError("Unsupported WAV sample format.")
    if normalized.ndim == 2:
        normalized = normalized.mean(axis=1)
    if normalized.ndim != 1 or not np.isfinite(normalized).all():
        raise ValueError("Invalid audio samples.")
    pcm = np.clip(np.rint(normalized * 32768), -32768, 32767).astype("<i2")
    return rate, pcm


def read_result(worker):
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError("STT worker exited. Check server logs for CUDA errors.")
    result = json.loads(line)
    if result["type"] == "error":
        raise RuntimeError(result["message"])
    return result


def transcribe(worker, pcm, rate):
    started = time.perf_counter()
    worker.stdin.write(json.dumps({
        "pcm": base64.b64encode(pcm.tobytes()).decode("ascii"),
        "sampleRate": rate,
    }) + "\n")
    worker.stdin.flush()
    result = read_result(worker)
    if result["type"] != "transcript":
        raise RuntimeError("Unexpected worker response.")
    return {
        "text": result["text"],
        "inferenceMs": result["inferenceMs"],
        "processingMs": round((time.perf_counter() - started) * 1000),
        "audioMs": round(len(pcm) / rate * 1000),
    }


def describe_worker(path):
    """Inspect the configured worker without importing it or loading a second model."""
    source = path.read_bytes()
    details = {"sourceSha256": hashlib.sha256(source).hexdigest(),
               "metadataSource": "stt.py source and environment (not runtime introspection)"}

    def value(node):
        try:
            return ast.literal_eval(node)
        except (ValueError, TypeError):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "os"
                    and node.func.attr == "getenv" and len(node.args) in (1, 2)):
                name = value(node.args[0])
                default = value(node.args[1]) if len(node.args) == 2 else None
                if isinstance(name, str):
                    return os.getenv(name, default)
            return None

    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "WhisperModel":
            details["model"] = value(node.args[0]) if node.args else None
            details["modelOptions"] = {kw.arg: value(kw.value) for kw in node.keywords if kw.arg}
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "transcribe":
            details["transcribeOptions"] = {kw.arg: value(kw.value) for kw in node.keywords if kw.arg}
    return details


def replay(request):
    rate, pcm = read_audio(request["wav"])
    reference = request["reference"]
    configurations = request["configurations"]
    if not configurations or any(value not in CONFIGURATIONS for value in configurations):
        raise ValueError("Select at least one supported chunking configuration.")

    worker_path = Path(__file__).resolve().parents[1] / "stt.py"
    emit("loading", audioMs=round(len(pcm) / rate * 1000), sampleRate=rate,
         model=describe_worker(worker_path),
         audioSha256=hashlib.sha256(base64.b64decode(request["wav"])).hexdigest())
    environment = {**os.environ, "STT_DEBUG_AUDIO": "0"}
    with subprocess.Popen(
        [sys.executable, str(worker_path)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, bufsize=1, env=environment,
    ) as worker:
        try:
            if read_result(worker)["type"] != "ready":
                raise RuntimeError("Worker did not become ready.")
            emit("warming")
            transcribe(worker, pcm[:rate * 3], rate)
            emit("ready")
            for configuration in dict.fromkeys(configurations):
                windows = get_windows(pcm, rate, configuration)
                total = len(windows)
                emit("run", configuration=configuration, total=total)
                text = ""
                timings = []
                previous_raw = ""
                for index, (start, end) in enumerate(windows, 1):
                    result = transcribe(worker, pcm[start:end], rate)
                    appended = result["text"]
                    if configuration == "sliding":
                        appended = merge_overlap(previous_raw, appended)
                    previous_raw = result["text"]
                    if appended:
                        text = " ".join(filter(None, (text, appended)))
                    timings.append(result)
                    emit("chunk", configuration=configuration, index=index, total=total,
                         startMs=round(start / rate * 1000), endMs=round(end / rate * 1000),
                         mergedText=text, **result)
                errors, count = word_errors(reference, text)
                inference = sum(item["inferenceMs"] for item in timings)
                processing = sum(item["processingMs"] for item in timings)
                audio_ms = len(pcm) / rate * 1000
                emit(
                    "summary", configuration=configuration, text=text, errors=errors,
                    referenceWords=count, wer=round(100 * errors / count, 2) if count else None,
                    inferenceMs=round(inference / total, 1),
                    processingMs=round(processing / total, 1),
                    rtf=round(inference / audio_ms, 3), chunks=total,
                    totalInferenceMs=inference,
                    submittedAudioMs=sum(item["audioMs"] for item in timings),
                )
            emit("done")
        finally:
            worker.terminate()


if __name__ == "__main__":
    try:
        replay(json.load(sys.stdin))
    except Exception as error:
        emit("error", message=str(error))
        sys.exit(1)

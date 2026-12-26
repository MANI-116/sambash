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
from jiwer import process_words
from dataset_loader import load_samples
from chunking import CONFIGURATIONS, get_windows, merge_overlap
from rolling import replay_rolling


def emit(event_type, **payload):
    print(json.dumps({"type": event_type, **payload}), flush=True)


def words(text):
    return re.findall(r"\w+(?:'\w+)?", text.lower())


def score(reference, hypothesis):
    """Keep the existing case/punctuation normalization; use JiWER for alignment."""
    result = process_words(" ".join(words(reference)), " ".join(words(hypothesis)))
    return {
        "errors": result.insertions + result.deletions + result.substitutions,
        "referenceWords": result.hits + result.deletions + result.substitutions,
        "insertions": result.insertions, "deletions": result.deletions,
        "substitutions": result.substitutions,
    }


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


def transcribe(worker, pcm, rate, word_timestamps=False):
    started = time.perf_counter()
    worker.stdin.write(json.dumps({
        "pcm": base64.b64encode(pcm.tobytes()).decode("ascii"),
        "sampleRate": rate, "wordTimestamps": word_timestamps,
    }) + "\n")
    worker.stdin.flush()
    result = read_result(worker)
    if result["type"] != "transcript":
        raise RuntimeError("Unexpected worker response.")
    if word_timestamps and "words" not in result:
        raise RuntimeError("Worker does not support word timestamps; update phase2/stt.py.")
    return {
        **({"words": result["words"]} if word_timestamps else {}),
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


def evaluate(worker, pcm, rate, reference, configuration, sample=None):
    if configuration in ('local-agreement', 'right-context'):
        return evaluate_rolling(worker, pcm, rate, reference, configuration, sample)
    segmentation_started = time.perf_counter()
    windows = get_windows(pcm, rate, configuration)
    segmentation_ms = round((time.perf_counter() - segmentation_started) * 1000)
    total = len(windows)
    labels = {"configuration": configuration}
    if sample:
        labels.update(sampleId=sample["sampleId"], sampleIndex=sample["sampleIndex"],
                      sampleCount=sample["sampleCount"])
    emit("run", total=total, **labels)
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
        emit("chunk", index=index, total=total, startMs=round(start / rate * 1000),
             endMs=round(end / rate * 1000), mergedText=text, **labels, **result)
    return {
        **labels, "text": text, **score(reference, text),
        "sourceAudioMs": round(len(pcm) / rate * 1000),
        "submittedAudioMs": sum(item["audioMs"] for item in timings),
        "totalInferenceMs": sum(item["inferenceMs"] for item in timings),
        "totalProcessingMs": sum(item["processingMs"] for item in timings),
        "chunks": total, "segmentationMs": segmentation_ms,
    }, [item["inferenceMs"] for item in timings]


def evaluate_rolling(worker, pcm, rate, reference, configuration, sample):
    labels = {"configuration": configuration}
    if sample:
        labels.update(sampleId=sample["sampleId"], sampleIndex=sample["sampleIndex"],
                      sampleCount=sample["sampleCount"])
    total = (len(pcm) + 2 * rate - 1) // (2 * rate)
    emit("run", total=total, **labels)

    def on_chunk(index, total, start, end, result, state):
        emit("chunk", index=index, total=total, startMs=round(start / rate * 1000),
             endMs=round(end / rate * 1000), **labels, **result, **state)

    text, timings, metrics = replay_rolling(
        pcm, rate, configuration,
        lambda audio, sr: transcribe(worker, audio, sr, word_timestamps=True), on_chunk)
    return {
        **labels, "text": text, **score(reference, text), **metrics,
        "sourceAudioMs": round(len(pcm) / rate * 1000),
        "submittedAudioMs": sum(item["audioMs"] for item in timings),
        "totalInferenceMs": sum(item["inferenceMs"] for item in timings),
        "totalProcessingMs": sum(item["processingMs"] for item in timings),
        "chunks": len(timings), "segmentationMs": 0,
    }, [item["inferenceMs"] for item in timings]


def summarize(result, latencies):
    return {
        **result,
        "wer": round(100 * result["errors"] / result["referenceWords"], 2)
        if result["referenceWords"] else None,
        "inferenceMs": round(result["totalInferenceMs"] / result["chunks"], 1),
        "processingMs": round(result["totalProcessingMs"] / result["chunks"], 1),
        "p95InferenceMs": int(np.percentile(latencies, 95)),
        "rtf": round(result["totalInferenceMs"] / result["sourceAudioMs"], 3),
        "audioWorkloadRatio": round(result["submittedAudioMs"] / result["sourceAudioMs"], 3),
        "avgConfirmationMs": round(result.get("confirmationDelayMsSum", 0) / result["confirmedWords"], 1) if result.get("confirmedWords") else None,
        "revisionRate": round(100 * result.get("revisionUpdates", 0) / result["comparableUpdates"], 2) if result.get("comparableUpdates") else None,
    }


def replay(request):
    configurations = list(dict.fromkeys(request["configurations"]))
    if not configurations or any(value not in CONFIGURATIONS for value in configurations):
        raise ValueError("Select at least one supported chunking configuration.")

    dataset_mode = "dataset" in request
    if dataset_mode:
        manifest, cache = load_samples(request["dataset"], request["sampleCount"], emit)
        samples = manifest["samples"]
        first_pcm = np.load(cache / samples[0]["file"], allow_pickle=False)
        first_rate = samples[0]["sampleRate"]
        source = {"dataset": manifest["dataset"], "audioMs": sum(s["audioMs"] for s in samples)}
    else:
        first_rate, first_pcm = read_audio(request["wav"])
        source = {"audioMs": round(len(first_pcm) / first_rate * 1000), "sampleRate": first_rate,
                  "audioSha256": hashlib.sha256(base64.b64decode(request["wav"])).hexdigest()}

    worker_path = Path(__file__).resolve().parents[1] / "stt.py"
    emit("loading", model=describe_worker(worker_path), evaluator="jiwer", **source)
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
            transcribe(worker, first_pcm[:first_rate * 3], first_rate)
            emit("ready")
            if not dataset_mode:
                for configuration in configurations:
                    result, latencies = evaluate(worker, first_pcm, first_rate, request["reference"], configuration)
                    emit("summary", **summarize(result, latencies))
            else:
                counters = ("errors", "referenceWords", "insertions", "deletions", "substitutions",
                            "sourceAudioMs", "submittedAudioMs", "totalInferenceMs", "totalProcessingMs", "chunks", "segmentationMs", "confirmationDelayMsSum", "confirmedWords",
                            "revisionUpdates", "comparableUpdates", "forcedWords", "droppedUnconfirmedMs")
                totals = {c: {key: 0 for key in counters} for c in configurations}
                times = {c: [] for c in configurations}
                for index, sample in enumerate(samples, 1):
                    pcm = np.load(cache / sample["file"], allow_pickle=False)
                    public = {key: value for key, value in sample.items() if key != "file"}
                    public.update(sampleIndex=index, sampleCount=len(samples))
                    emit("sample", **public)
                    for configuration in configurations:
                        result, latencies = evaluate(worker, pcm, sample["sampleRate"],
                                                     sample["reference"], configuration, public)
                        for key in counters:
                            totals[configuration][key] += result.get(key, 0)
                        times[configuration].extend(latencies)
                        aggregate = summarize(totals[configuration], times[configuration])
                        emit("sample-summary", **summarize(result, latencies), reference=sample["reference"],
                             aggregate=aggregate)
                for configuration in configurations:
                    emit("summary", configuration=configuration, sampleCount=len(samples),
                         **summarize(totals[configuration], times[configuration]))
            emit("done")
        finally:
            worker.terminate()



if __name__ == "__main__":
    try:
        replay(json.load(sys.stdin))
    except Exception as error:
        emit("error", message=str(error))
        sys.exit(1)

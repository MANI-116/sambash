"""Replay the same WAV through the actual Phase 2 STT worker."""
import base64
import hashlib
import io
import json
import os
import sysconfig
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

NATIVE = ("moonshine", "fastconformer", "nemotron")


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
        "processingRtf": round(result["totalProcessingMs"] / result["sourceAudioMs"], 3),
        "rtfBasis": "inference only",
        "audioWorkloadRatio": round(result["submittedAudioMs"] / result["sourceAudioMs"], 3),
        "avgConfirmationMs": round(result.get("confirmationDelayMsSum", 0) / result["confirmedWords"], 1) if result.get("confirmedWords") else None,
        "revisionRate": round(100 * result.get("revisionUpdates", 0) / result["comparableUpdates"], 2) if result.get("comparableUpdates") else None,
    }


def evaluate_native(worker, pcm, rate, reference, configuration, sample=None):
    labels = {"configuration": configuration}
    if sample:
        labels.update(sampleId=sample["sampleId"], sampleIndex=sample["sampleIndex"],
                      sampleCount=sample["sampleCount"])
    duration = round(len(pcm) / rate * 1000)
    emit("run", total=1, **labels)
    started = time.perf_counter()
    worker.stdin.write(json.dumps({"pcm": base64.b64encode(pcm.tobytes()).decode("ascii"),
                                   "sampleRate": rate}) + "\n")
    worker.stdin.flush()
    first_partial = None
    while True:
        event = read_result(worker)
        if event["type"] == "partial":
            first_partial = event["elapsedMs"] if first_partial is None else first_partial
            emit("partial", **labels, text=event["text"], sourceEndMs=event["sourceEndMs"],
                 elapsedMs=event["elapsedMs"])
        elif event["type"] == "transcript":
            break
        else:
            raise RuntimeError("Unexpected streaming worker response.")
    processing = round((time.perf_counter() - started) * 1000, 2)
    emit("chunk", **labels, index=1, total=1, startMs=0, endMs=duration, audioMs=duration,
         inferenceMs=None, processingMs=processing, text=event["text"], mergedText=event["text"])
    return {**labels, "text": event["text"], **score(reference, event["text"]),
            "sourceAudioMs": duration, "submittedAudioMs": duration, "chunks": 1,
            "totalInferenceMs": 0, "totalProcessingMs": processing,
            "streamWorkMs": event["processingMs"], "firstPartialMsSum": first_partial or 0,
            "firstPartialCount": int(first_partial is not None)}, [processing]


def summarize_native(result, latencies):
    summary = summarize(result, latencies)
    return {**summary, "inferenceMs": None, "p95InferenceMs": None, "totalInferenceMs": None,
            "rtf": round(result["totalProcessingMs"] / result["sourceAudioMs"], 3),
            "rtfBasis": "end-to-end processing, unpaced replay", "timingMode": "unpaced streaming",
            "p95ProcessingMs": round(float(np.percentile(latencies, 95)), 2),
            "avgFirstPartialMs": round(result["firstPartialMsSum"] / result["firstPartialCount"], 2)
            if result["firstPartialCount"] else None}


def replay(request):
    configurations = list(dict.fromkeys(request["configurations"]))
    if not configurations or any(value not in (*CONFIGURATIONS, *NATIVE) for value in configurations):
        raise ValueError("Select at least one supported configuration.")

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

    worker_path = Path(__file__).with_name("model_worker.py")
    groups = []
    whisper_configs = [c for c in configurations if c not in NATIVE]
    if whisper_configs:
        groups.append(("whisper", whisper_configs))
    groups.extend((c, [c]) for c in configurations if c in NATIVE)
    counters = ("errors", "referenceWords", "insertions", "deletions", "substitutions",
                "sourceAudioMs", "submittedAudioMs", "totalInferenceMs", "totalProcessingMs", "chunks",
                "segmentationMs", "confirmationDelayMsSum", "confirmedWords", "revisionUpdates",
                "comparableUpdates", "forcedWords", "droppedUnconfirmedMs", "streamWorkMs",
                "firstPartialMsSum", "firstPartialCount")
    for engine, selected in groups:
        native = engine != "whisper"
        evaluator = evaluate_native if native else evaluate
        summarize_run = summarize_native if native else summarize
        emit("loading", engine=engine, configurations=selected, evaluator="jiwer", **source)
        worker = None
        try:
            env = os.environ.copy()
            if engine == "whisper":
                packages = Path(sysconfig.get_path("purelib")) / "nvidia"
                libraries = [str(packages / name / "lib") for name in ("cublas", "cudnn")
                             if (packages / name / "lib").is_dir()]
                env["LD_LIBRARY_PATH"] = ":".join(libraries + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
            worker = subprocess.Popen([sys.executable, str(worker_path), engine], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
            ready = read_result(worker)
            if ready["type"] != "ready":
                raise RuntimeError("Worker did not become ready.")
            emit("model-ready", engine=engine, configurations=selected, model=ready["model"])
            emit("warming", engine=engine)
            if native:
                worker.stdin.write(json.dumps({"pcm": base64.b64encode(first_pcm[:first_rate * 3].tobytes()).decode("ascii"),
                                               "sampleRate": first_rate}) + "\n")
                worker.stdin.flush()
                while read_result(worker)["type"] != "transcript":
                    pass
            else:
                transcribe(worker, first_pcm[:first_rate * 3], first_rate)
            emit("ready", engine=engine)
            if not dataset_mode:
                for configuration in selected:
                    result, latencies = evaluator(worker, first_pcm, first_rate, request["reference"], configuration)
                    emit("summary", **summarize_run(result, latencies))
            else:
                totals = {c: {key: 0 for key in counters} for c in selected}
                times = {c: [] for c in selected}
                for index, sample in enumerate(samples, 1):
                    pcm = np.load(cache / sample["file"], allow_pickle=False)
                    public = {key: value for key, value in sample.items() if key != "file"}
                    public.update(sampleIndex=index, sampleCount=len(samples))
                    emit("sample", **public, engine=engine)
                    for configuration in selected:
                        result, latencies = evaluator(worker, pcm, sample["sampleRate"], sample["reference"], configuration, public)
                        for key in counters:
                            totals[configuration][key] += result.get(key, 0)
                        times[configuration].extend(latencies)
                        emit("sample-summary", **summarize_run(result, latencies), reference=sample["reference"],
                             aggregate=summarize_run(totals[configuration], times[configuration]))
                for configuration in selected:
                    emit("summary", configuration=configuration, sampleCount=len(samples),
                         **summarize_run(totals[configuration], times[configuration]))
        except Exception as error:
            for configuration in selected:
                emit("model-error", configuration=configuration, engine=engine, message=str(error))
        finally:
            if worker is not None:
                worker.stdin.close()
                try:
                    worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    worker.terminate()
                    try:
                        worker.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.wait()
                worker.stdout.close()
    emit("done")



if __name__ == "__main__":
    try:
        replay(json.load(sys.stdin))
    except Exception as error:
        emit("error", message=str(error))
        sys.exit(1)


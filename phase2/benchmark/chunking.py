"""Deterministic chunking strategies for the offline benchmark."""
import re
import numpy as np

CONFIGURATIONS = ("fixed-1", "fixed-2", "fixed-3", "vad", "sliding", "full")


def fixed_windows(length, rate, seconds):
    step = rate * seconds
    return [(start, min(start + step, length)) for start in range(0, length, step)]


def sliding_windows(length, rate):
    """3-second windows with 500 ms of overlap; no redundant final window."""
    size = rate * 3
    stride = size - max(1, round(rate * 0.5))
    windows = []
    start = 0
    while start < length:
        end = min(length, start + size)
        windows.append((start, end))
        if end == length:
            break
        start += stride
    return windows


def vad_windows(pcm, rate):
    """Energy-based pause detector: 20 ms frames, 500 ms silence, 5 s cap.

    Preserve all samples, including pauses, so the experiment compares
    segmentation rather than removing audio. RMS threshold is tunable.
    """
    frame_size = max(1, round(rate * 0.020))
    silence_limit = round(rate * 0.5)
    max_samples = rate * 5
    min_samples = rate
    threshold = 0.012
    start = 0
    silence = 0
    heard_speech = False
    windows = []

    for offset in range(0, len(pcm), frame_size):
        end = min(offset + frame_size, len(pcm))
        frame = pcm[offset:end].astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms >= threshold:
            heard_speech = True
            silence = 0
        else:
            silence += len(frame)

        pause = heard_speech and silence >= silence_limit and end - start >= min_samples
        if pause or end - start >= max_samples:
            windows.append((start, end))
            start = end
            silence = 0
            heard_speech = False

    if start < len(pcm):
        windows.append((start, len(pcm)))
    return windows


def get_windows(pcm, rate, configuration):
    if configuration == "full":
        return [(0, len(pcm))] if len(pcm) else []
    if configuration == "vad":
        return vad_windows(pcm, rate)
    if configuration == "sliding":
        return sliding_windows(len(pcm), rate)
    if configuration in CONFIGURATIONS:
        return fixed_windows(len(pcm), rate, int(configuration[-1]))
    raise ValueError("Unknown chunking configuration")


def merge_overlap(previous, current):
    """Best-effort exact suffix/prefix match; raw chunk text remains visible."""
    if not previous or not current:
        return current
    previous_words = previous.split()
    current_words = current.split()

    def normalized(word):
        return re.sub(r"[^\w']", "", word.lower())

    for count in range(min(5, len(previous_words), len(current_words)), 0, -1):
        left = [normalized(word) for word in previous_words[-count:]]
        right = [normalized(word) for word in current_words[:count]]
        if all(left) and left == right:
            return " ".join(current_words[count:])
    return current

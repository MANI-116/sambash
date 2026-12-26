"""Offline simulation of streaming Whisper and two transcript commit policies."""
import re


def normalize(word):
    return re.sub(r"[^\w']", "", word.lower())


def matching_prefix(previous, current):
    count = 0
    for a, b in zip(previous, current):
        if not normalize(a["word"]) or normalize(a["word"]) != normalize(b["word"]):
            break
        count += 1
    return count


def render(words):
    return " ".join(w["word"].strip() for w in words).strip()


def replay_rolling(pcm, rate, policy, infer, on_chunk):
    """Feed 2s increments, trim confirmed audio, final-flush at recording EOF.

    Latency uses an audio-arrival clock plus measured serial processing time.
    No external VAD is applied. At 15s, force a bounded-buffer commit if needed.
    """
    length = len(pcm)
    step = 2 * rate
    ends = list(range(step, length, step)) + [length]
    committed, previous, timings = [], [], []
    start = 0
    confirmed_until = 0
    available_ms = 0
    delays = []
    revisions = comparisons = forced = dropped_ms = 0
    for index, end in enumerate(ends, 1):
        result = infer(pcm[start:end], rate)
        timings.append(result)
        arrival_ms = end * 1000 / rate
        available_ms = max(available_ms, arrival_ms) + result["processingMs"]
        current = []
        for item in result["words"]:
            word_start = max(start, min(end, start + round(item["start"] * rate)))
            word_end = max(word_start, min(end, start + round(item["end"] * rate)))
            if word_end <= confirmed_until:
                continue
            current.append({"word": item["word"], "start": word_start, "end": word_end})
        common = matching_prefix(previous, current)
        if previous:
            comparisons += 1
            revisions += common < len(previous)
        final = end == length
        if final:
            count = len(current)
        elif policy == "local-agreement":
            count = common
        else:
            count = 0
            for word in current:
                if word["end"] > end - rate:
                    break
                count += 1
        # Keep at least one second of right context on overflow. Report forced
        # commits separately rather than silently calling them agreed words.
        if not final and end - start >= 15 * rate:
            safe = 0
            for word in current:
                if word["end"] > end - rate:
                    break
                safe += 1
            forced += max(0, safe - count)
            count = max(count, safe)
        for word in current[:count]:
            committed.append(word)
            delays.append(max(0, round(available_ms - word["end"] * 1000 / rate)))
            confirmed_until = max(confirmed_until, word["end"])
        previous = current[count:]
        next_start = max(start, confirmed_until)
        # No speech/words in a very long buffer: keep the newest 1s.
        # Record the discarded span explicitly as unconfirmed audio.
        dropped = 0
        if not final and end - next_start >= 15 * rate:
            dropped = end - rate - next_start
            next_start = end - rate
            previous = [w for w in previous if w["end"] > next_start]
        dropped_ms += round(dropped * 1000 / rate)
        on_chunk(index, len(ends), start, end, result, {
            "committedText": render(committed), "partialText": render(previous),
            "mergedText": render(committed + previous),
            "confirmedThroughMs": round(confirmed_until * 1000 / rate),
            "trimmedThroughMs": round(next_start * 1000 / rate),
            "droppedUnconfirmedMs": round(dropped * 1000 / rate),
            "confirmedWords": count, "simulatedResultMs": round(available_ms),
        })
        start = next_start
    return render(committed), timings, {
        "confirmationDelayMsSum": sum(delays), "confirmedWords": len(delays),
        "revisionUpdates": revisions, "comparableUpdates": comparisons,
        "forcedWords": forced, "droppedUnconfirmedMs": dropped_ms,
    }

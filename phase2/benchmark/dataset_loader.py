"""Reproducible, locally cached subsets of public ASR test corpora."""
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np

DATASETS = {
    "svarah": ("ai4bharat/Svarah", None, "test"),
    "librispeech": ("openslr/librispeech_asr", "clean", "test"),
    "ami": ("edinburghcstr/ami", "ihm", "test"),
}
SEED = 42
BUFFER = 128
COUNTS = (10, 50, 100)
AUDIO_COLUMNS = {"svarah": "audio_filepath", "librispeech": "audio", "ami": "audio"}


def raw_rows(stream):
    for table in stream.iter(batch_size=1):
        yield from table.to_pylist()


def get_audio(row, dataset_id):
    """Resolve the known dataset-specific audio column and validate its shape."""
    column = AUDIO_COLUMNS[dataset_id]
    audio = row.get(column)
    if not isinstance(audio, dict):
        raise ValueError(f"Expected audio struct in '{column}'; available columns: {', '.join(row)}")
    if audio.get("bytes") is None and not audio.get("path"):
        raise ValueError(f"Audio in '{column}' has neither bytes nor a path.")
    return audio


def load_samples(dataset_id, count, emit):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    import soundfile as sf

    if dataset_id not in DATASETS or count not in COUNTS:
        raise ValueError("Invalid dataset or sample count.")
    repo, config, split = DATASETS[dataset_id]
    cache = Path(os.environ.get("STT_DATASET_CACHE", Path.home() / ".cache/sambash/datasets"))
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / f"{dataset_id}-{count}-seed{SEED}-v1.json"

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if all((cache / row["file"]).is_file() for row in manifest["samples"]):
            emit("dataset-ready", dataset=manifest["dataset"], cached=True)
            return manifest, cache

    emit("dataset-loading", dataset=dataset_id, requested=count)
    try:
        revision = HfApi().dataset_info(repo).sha
        stream = load_dataset(repo, config, split=split, revision=revision, streaming=True)
        if stream.features and AUDIO_COLUMNS[dataset_id] not in stream.features:
            raise ValueError(f"Missing audio column {AUDIO_COLUMNS[dataset_id]!r}; available: {list(stream.features)}")
        # Arrow tables contain the original bytes/path, bypassing every
        # Hugging Face audio decoder (including TorchCodec).
        stream = stream.with_format("arrow").shuffle(seed=SEED, buffer_size=BUFFER)
        rows = []
        for row in raw_rows(stream):
            reference = next((row[key] for key in ("text", "sentence", "transcript", "transcription", "normalized_text")
                              if isinstance(row.get(key), str) and row[key].strip()), None)
            if not reference:
                continue
            audio = get_audio(row, dataset_id)
            source = io.BytesIO(audio["bytes"]) if audio.get("bytes") is not None else audio["path"]
            samples, rate = sf.read(source, dtype="float32", always_2d=True)
            samples = samples.mean(axis=1)
            if rate <= 0 or not 0.1 <= len(samples) / rate <= 180 or not np.isfinite(samples).all():
                continue
            pcm = np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2")
            digest = hashlib.sha256(pcm.tobytes()).hexdigest()
            filename = f"{rate}-{digest}.npy"
            if not (cache / filename).exists():
                with tempfile.NamedTemporaryFile(dir=cache, suffix=".npy", delete=False) as tmp:
                    np.save(tmp, pcm, allow_pickle=False)
                    temporary = tmp.name
                os.replace(temporary, cache / filename)
            source_id = row.get("id") or row.get("audio_id") or row.get("utt_id") or audio.get("path") or digest
            rows.append({
                "sampleId": f"{dataset_id}-{len(rows) + 1:03d}", "sourceId": str(source_id),
                "speakerId": str(row.get("speaker_id", row.get("speaker", ""))),
                "reference": reference, "sampleRate": rate, "audioMs": round(len(pcm) / rate * 1000),
                "sha256": digest, "file": filename,
            })
            emit("dataset-progress", loaded=len(rows), requested=count)
            if len(rows) == count:
                break
        if len(rows) != count:
            raise ValueError(f"Only {len(rows)} valid samples found; expected {count}.")
    except Exception as error:
        message = str(error).lower()
        auth_error = any(word in message for word in
                         ("gated", "401", "403", "unauthorized", "forbidden", "authenticated"))
        tip = (" Accept the dataset terms and authenticate via HF_TOKEN or hf auth login."
               if dataset_id == "svarah" and auth_error else "")
        raise RuntimeError(f"Could not load {repo}: {error}.{tip}") from error

    metadata = {"id": dataset_id, "repository": repo, "config": config, "split": split,
                "revision": revision, "seed": SEED, "shuffleBuffer": BUFFER, "sampleCount": count,
                "license": "CC BY 4.0"}
    manifest = {"dataset": metadata, "samples": rows}
    with tempfile.NamedTemporaryFile(dir=cache, mode="w", encoding="utf-8", delete=False) as tmp:
        json.dump(manifest, tmp, ensure_ascii=False)
        temporary = tmp.name
    os.replace(temporary, manifest_path)
    emit("dataset-ready", dataset=metadata, cached=False)
    return manifest, cache

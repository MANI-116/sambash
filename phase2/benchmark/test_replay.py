"""Run with python -m unittest discover -s phase2/benchmark -p 'test_*.py'."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import replay
import chunking


class BenchmarkTests(unittest.TestCase):
    def test_jiwer_normalization_and_silence(self):
        self.assertEqual(replay.score("I like to test.", "i would like to kiss"), {
            "errors": 2, "referenceWords": 4,
            "insertions": 1, "deletions": 0, "substitutions": 1,
        })
        self.assertEqual(replay.score("", "hello")["insertions"], 1)
        self.assertEqual(replay.score("hello", "")["deletions"], 1)

    def test_silero_windows_preserve_source_audio(self):
        pcm = np.zeros(48000 * 12, dtype=np.int16)
        timestamps = [{"start": 0, "end": 32000}, {"start": 56000, "end": 176000}]
        with patch.object(chunking, "silero_speech_timestamps", return_value=timestamps):
            windows = chunking.get_windows(pcm, 48000, "silero")
        self.assertEqual(windows[0], (0, 120000))
        self.assertEqual(windows[-1][1], len(pcm))
        self.assertTrue(all(a[1] == b[0] for a, b in zip(windows, windows[1:])))
        self.assertTrue(all(0 < end - start <= 48000 * 5 for start, end in windows))

    def test_silero_silence_preserves_audio(self):
        pcm = np.zeros(16000 * 7, dtype=np.int16)
        with patch.object(chunking, "silero_speech_timestamps", return_value=[]):
            self.assertEqual(chunking.get_windows(pcm, 16000, "silero"),
                             [(0, 80000), (80000, 112000)])

    def test_full_recording_submitted_as_one_chunk(self):
        pcm = np.arange(160000, dtype=np.int16)
        expected = {"text": "hello", "inferenceMs": 10, "processingMs": 12, "audioMs": 10000}
        with patch.object(replay, "transcribe", return_value=expected) as infer, \
                patch.object(replay, "emit"):
            result, latencies = replay.evaluate(object(), pcm, 16000, "hello", "full")
            infer.assert_called_once()
            np.testing.assert_array_equal(infer.call_args.args[1], pcm)
            self.assertEqual(result["chunks"], 1)
            self.assertEqual(result["sourceAudioMs"], 10000)
            self.assertEqual(result["errors"], 0)
            self.assertEqual(latencies, [10])

    def test_dataset_micro_average_and_shared_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root / "audio.npy", np.zeros(16000, dtype=np.int16))
            samples = [
                {"sampleId": str(i), "file": "audio.npy", "sampleRate": 16000,
                 "reference": text, "audioMs": 1000}
                for i, text in enumerate(("hello", "hello world now"))
            ]
            manifest = {"samples": samples, "dataset": {"id": "mock"}}
            fake_result = {"text": "hello", "inferenceMs": 10,
                           "processingMs": 12, "audioMs": 1000}
            with patch.object(replay, "load_samples", return_value=(manifest, root)), \
                    patch.object(replay, "describe_worker", return_value={}), \
                    patch.object(replay.subprocess, "Popen") as spawn, \
                    patch.object(replay, "read_result", return_value={"type": "ready"}), \
                    patch.object(replay, "transcribe", return_value=fake_result), \
                    patch.object(replay, "emit") as emit:
                replay.replay({"dataset": "mock", "sampleCount": 10,
                               "configurations": ["fixed-1", "vad"]})
                spawn.assert_called_once()
                summaries = [call.kwargs for call in emit.call_args_list
                             if call.args == ("summary",)]
                self.assertEqual(len(summaries), 2)
                for summary in summaries:
                    self.assertEqual(summary["wer"], 50)
                    self.assertEqual(summary["referenceWords"], 4)
                    self.assertEqual(summary["chunks"], 2)
                self.assertEqual(sum(call.args == ("sample-summary",)
                                     for call in emit.call_args_list), 4)


if __name__ == "__main__":
    unittest.main()

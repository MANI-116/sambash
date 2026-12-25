"""Run with python -m unittest discover -s phase2/benchmark -p 'test_*.py'."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import replay


class BenchmarkTests(unittest.TestCase):
    def test_jiwer_normalization_and_silence(self):
        self.assertEqual(replay.score("I like to test.", "i would like to kiss"), {
            "errors": 2, "referenceWords": 4,
            "insertions": 1, "deletions": 0, "substitutions": 1,
        })
        self.assertEqual(replay.score("", "hello")["insertions"], 1)
        self.assertEqual(replay.score("hello", "")["deletions"], 1)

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

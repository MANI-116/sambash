import unittest
import numpy as np
from rolling import replay_rolling

class RollingTests(unittest.TestCase):
    def run_policy(self, policy):
        calls = []
        events = []
        pcm = np.arange(6000, dtype=np.int16)
        hypotheses = [
            [("one", 0.1, 0.5), ("two", 1.1, 1.5)],
            [("one", 0.1, 0.5), ("two", 1.1, 1.5), ("three", 2.1, 2.5)],
            [("three", 0.6, 1.0), ("four", 3.0, 3.5)],
        ]
        def infer(audio, rate):
            calls.append(len(audio))
            words = [{"word": w, "start": a, "end": b} for w,a,b in hypotheses[len(calls)-1]]
            return {"words": words, "processingMs": 100, "inferenceMs": 80,
                    "audioMs": len(audio), "text": " ".join(w["word"] for w in words)}
        return replay_rolling(pcm, 1000, policy, infer, lambda *args: events.append(args)), calls, events

    def test_local_agreement(self):
        (text, timings, metrics), calls, events = self.run_policy("local-agreement")
        self.assertEqual(calls, [2000, 4000, 4500])
        self.assertEqual(text, "one two three four")
        self.assertEqual(events[0][-1]["committedText"], "")
        self.assertEqual(events[1][-1]["committedText"], "one two")
        self.assertEqual(metrics["confirmedWords"], 4)

    def test_right_context(self):
        pcm = np.zeros(4000, dtype=np.int16)
        events = []
        calls = []
        def infer(audio, rate):
            calls.append(len(audio))
            words = [{"word": "one", "start": .1, "end": .5}, {"word": "two", "start": 1.1, "end": 1.5}] if len(calls)==1 else [{"word":"two", "start":.6, "end":1.0}]
            return {"words": words, "inferenceMs": 50, "processingMs": 100, "audioMs": len(audio), "text": ""}
        text, _, metrics = replay_rolling(pcm, 1000, "right-context", infer, lambda *args: events.append(args))
        self.assertEqual(calls,[2000,3500])
        self.assertEqual(text,"one two")
        self.assertEqual(events[0][-1]["confirmedThroughMs"],500)
        self.assertEqual(metrics["confirmedWords"],2)

    def test_final_flush_short_audio(self):
        def infer(audio, rate):
            return {"words":[{"word":"hello","start":0,"end":.2}], "processingMs":10}
        text, _, metrics = replay_rolling(np.zeros(500),1000,"local-agreement",infer,lambda *args:None)
        self.assertEqual(text,"hello")
        self.assertEqual(metrics["confirmedWords"],1)

if __name__ == "__main__":
    unittest.main()

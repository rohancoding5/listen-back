import unittest

import support
import hearing


class Words(unittest.TestCase):
    def test_whisper_cpp(self):
        data = {"transcription": [{"tokens": [
            {"text": "[_BEG_]", "offsets": {"from": 0, "to": 0}, "p": 0.9},
            {"text": " Ro", "offsets": {"from": 100, "to": 300}, "p": 0.8},
            {"text": "han", "offsets": {"from": 300, "to": 600}, "p": 0.6},
            {"text": " did", "offsets": {"from": 600, "to": 800}, "p": 0.99},
            {"text": ".", "offsets": {"from": 800, "to": 820}, "p": 0.9},
        ]}]}
        self.assertEqual(hearing.parse(data), [
            {"word": "Rohan", "start": 0.1, "end": 0.6, "sure": 0.6},
            {"word": "did.", "start": 0.6, "end": 0.82, "sure": 0.9},
        ])

    def test_whisper_segments(self):
        data = {"segments": [{"words": [{"word": " Rohan", "start": 0.1, "end": 0.6, "probability": 0.7}]}]}
        self.assertEqual(hearing.parse(data), [{"word": "Rohan", "start": 0.1, "end": 0.6, "sure": 0.7}])

    def test_plain_list(self):
        self.assertEqual(hearing.parse([{"text": "hi", "start": 0, "end": 1}]), [{"word": "hi", "start": 0.0, "end": 1.0, "sure": 1.0}])


if __name__ == "__main__":
    unittest.main()

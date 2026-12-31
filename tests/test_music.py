import unittest

import numpy as np

import support
from support import RATE
import band
import music


class Songs(unittest.TestCase):
    def test_tempo_key_and_chords(self):
        sound, names = band.song(106, 9, "minor", 1, "rock", "piano", changes=0)
        got = music.describe(sound)
        self.assertAlmostEqual(got["tempo"]["bpm"], 106, delta=1)
        self.assertIn("A minor", (got["key"]["name"], got["key"]["next"]))
        self.assertEqual(got["loop"], ["Am", "F", "C", "G"])

    def test_stop_in_the_middle(self):
        sound, _ = band.song(120, 0, "major", 2, "four", "piano", bars=6)
        at = 6 * RATE
        got = music.describe(np.r_[sound[:at], np.zeros(RATE), sound[at:]])
        self.assertTrue(any(abs(a - 6) < 0.3 and 0.7 < b - a < 1.2 for a, b in got["stops"]))

    def test_drums_coming_in(self):
        quiet, _ = band.song(120, 0, "major", 3, "none", "pad", bars=5, tune=False)
        full, _ = band.song(120, 0, "major", 3, "four", "piano", bars=5)
        got = music.describe(np.r_[quiet[: 8 * RATE] * 0.2, full[: 8 * RATE]])
        self.assertTrue(any(abs(s["start"] - 8) <= 0.5 and "louder" in s["say"] for s in got["sections"]))

    def test_no_music(self):
        got = music.describe(np.random.default_rng(1).standard_normal(8 * RATE) * 0.1)
        self.assertEqual(got["chords"], [])


if __name__ == "__main__":
    unittest.main()

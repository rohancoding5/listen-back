import unittest

import numpy as np

import support
from support import RATE, silence, voice
import shape


def slide(tones, seconds=0.6):
    times = np.arange(len(tones)) * seconds
    t = np.arange(int(times[-1] * RATE)) / RATE
    freq = np.exp(np.interp(t, times, np.log(tones)))
    turn = 2 * np.pi * np.cumsum(freq) / RATE
    return np.r_[silence(0.1), sum(np.sin(turn * k) / k for k in range(1, 5)) * 0.2, silence(0.1)]


class Going(unittest.TestCase):
    def test_up_down_up(self):
        got = shape.describe(slide([300, 900, 400, 1000]))["pitch"]
        self.assertEqual((got["kind"], got["goes"]), ("glide", ["up", "down", "up"]))

    def test_siren_speed(self):
        got = shape.describe(slide([500, 1000] * 4, 0.8))["pitch"]
        self.assertAlmostEqual(got["every"], 1.6, delta=0.05)

    def test_one_note(self):
        got = shape.describe(np.r_[silence(0.1), voice(1, 440), silence(0.1)])["pitch"]
        self.assertEqual((got["kind"], got["note"]), ("held", "A4"))

    def test_two_notes(self):
        got = shape.describe(np.r_[silence(0.1), voice(0.4, 659.3), voice(0.6, 523.3), silence(0.1)])["pitch"]
        self.assertEqual([n["note"] for n in got["notes"]], ["E5", "C5"])
        self.assertEqual(got["goes"], ["down"])

    def test_neighbouring_notes_stay_apart(self):
        got = shape.describe(np.r_[silence(0.1), voice(0.4, 440), voice(0.4, 466.2), voice(0.4, 440), silence(0.1)])["pitch"]
        self.assertEqual([n["note"] for n in got["notes"]], ["A4", "A#4", "A4"])

    def test_two_notes_ringing_together(self):
        t = np.arange(int(1.6 * RATE)) / RATE
        ding = np.sin(2 * np.pi * 761 * t) * np.exp(-1.2 * t)
        dong = np.where(t > 0.6, np.sin(2 * np.pi * 600 * t) * np.exp(-1.2 * np.maximum(t - 0.6, 0)), 0)
        got = shape.describe(np.r_[silence(0.2), (ding + dong) * 0.3])["pitch"]
        self.assertEqual([n["note"] for n in got["notes"]], ["F#5", "D5"])

    def test_low_voice_keeps_its_note_when_the_bottom_is_missing(self):
        t = np.arange(RATE) / RATE
        got = shape.describe(np.r_[silence(0.1), sum(np.sin(2 * np.pi * 110 * k * t) for k in range(2, 9)) * 0.05, silence(0.1)])["pitch"]
        self.assertEqual(got["note"], "A2")

    def test_notes_that_are_all_a_bit_sharp(self):
        tones = [440 * 2 ** ((n + 0.45) / 12) for n in (0, 4, 7)]
        got = shape.describe(np.concatenate([silence(0.1), *[voice(0.4, f) for f in tones], silence(0.1)]))["pitch"]
        self.assertEqual([n["note"] for n in got["notes"]], ["A4", "C#5", "E5"])

    def test_very_high_whistle(self):
        t = np.arange(RATE) / RATE
        got = shape.describe(np.r_[silence(0.1), np.sin(2 * np.pi * 4000 * t) * 0.2, silence(0.1)])["pitch"]
        self.assertEqual((got["kind"], got["hertz"]), ("held", 4000))

    def test_hiss_has_no_note(self):
        rng = np.random.default_rng(3)
        self.assertEqual(shape.describe(rng.standard_normal(RATE) * 0.1)["pitch"]["kind"], "none")


class Beat(unittest.TestCase):
    def tap(self, gaps):
        rng = np.random.default_rng(4)
        hit = rng.standard_normal(800) * np.exp(-np.arange(800) / 150) * 0.4
        return np.concatenate([silence(0.1), *[np.r_[hit, silence(g - 0.05)] for g in gaps]])

    def test_even(self):
        got = shape.describe(self.tap([0.5] * 8))["beat"]
        self.assertEqual((got["count"], got["even"], got["gap"]), (8, True, 0.5))

    def test_pattern(self):
        got = shape.describe(self.tap([0.8, 0.3, 0.3, 0.8, 0.3, 0.3, 0.8]))["beat"]
        self.assertEqual(got["pattern"], ["long", "short", "short", "long", "short", "short"])

    def test_faster(self):
        got = shape.describe(self.tap(np.linspace(0.8, 0.2, 9)))
        self.assertIn("faster", shape.say_beat(got["beat"]))


class Volume(unittest.TestCase):
    def test_sudden_then_fade(self):
        t = np.arange(RATE) / RATE
        got = shape.describe(np.r_[silence(0.2), np.sin(2 * np.pi * 440 * t) * np.exp(-3 * t) * 0.5])["volume"]
        self.assertEqual(got["start"], "sudden")
        self.assertGreater(got["fade"], 0.3)

    def test_slow_build(self):
        t = np.arange(RATE) / RATE
        got = shape.describe(np.r_[silence(0.2), np.sin(2 * np.pi * 440 * t) * t * 0.5, silence(0.2)])["volume"]
        self.assertEqual(got["start"], "slow")


class Turns(unittest.TestCase):
    def test_ignores_small_wobbles(self):
        self.assertEqual(shape.turns([0, 1, 0.5, 4, 3.5, 5, 1, 1.5, 0], 2), [0, 5, 8])

    def test_flat(self):
        self.assertEqual(shape.ways([1, 1.2]), ["up"])
        self.assertEqual(shape.turns([1, 1.1, 1], 2), [0, 2])


if __name__ == "__main__":
    unittest.main()

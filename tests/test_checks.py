import tempfile
import unittest
from pathlib import Path

import numpy as np

import support
from support import silence, voice, words
import checks
import script


def ready(sound, heard, sides=()):
    ears = checks.Listening(sound)
    placed, _ = script.place(script.tokens(" ".join(w["word"] for w in heard)), heard)
    known, doubts = checks.sort_gaps(ears, placed, ["Rohan coding five"])
    verdicts = [checks.judge(placed, gap, words(a, enumerate(range(1, 9))), words(b, enumerate(range(1, 9)))) for gap, (a, b) in zip(doubts, sides)]
    found = checks.pauses(ears, placed, known, doubts, verdicts)
    return ears, placed, found


class Pitch(unittest.TestCase):
    def test_finds_the_note(self):
        for tone in (90, 130, 220, 330):
            ears = checks.Listening(np.r_[silence(0.2), voice(1, tone), silence(0.2)])
            self.assertAlmostEqual(2 ** (ears.middle / 12), tone, delta=tone * 0.02)


class Pauses(unittest.TestCase):
    broken = np.r_[silence(0.2), voice(0.75), silence(0.45), voice(0.9), silence(0.2)]

    def test_gap_inside_a_word(self):
        _, _, found = ready(self.broken, words("about Rohan today", [(0.2, 0.7), (0.7, 1.6), (1.6, 2.2)]), [("about row", "hahn today")])
        self.assertEqual([p["kind"] for p in found], ["gap in word"])
        self.assertIn("Rohan", found[0]["say"])

    def test_same_gap_with_whole_words_on_each_side(self):
        _, placed, found = ready(self.broken, words("about Rohan today", [(0.2, 0.5), (0.5, 1.4), (1.4, 2.2)]), [("about rohan", "today")])
        self.assertEqual([p["kind"] for p in found], ["odd pause"])
        self.assertAlmostEqual(placed[2]["start"], 1.4, delta=0.03)

    def test_pause_after_a_full_stop_is_fine_when_timings_are_off(self):
        sound = np.r_[silence(0.2), voice(0.5), silence(0.5), voice(1.1), silence(0.2)]
        _, placed, found = ready(sound, words("free. Rohan today", [(0.2, 0.6), (0.6, 1.7), (1.7, 2.3)]))
        self.assertEqual(found, [])
        self.assertAlmostEqual(placed[1]["start"], 1.2, delta=0.03)

    def test_misheard_word_beside_a_pause_is_not_a_broken_word(self):
        _, _, found = ready(self.broken, words("the voice today", [(0.2, 0.4), (0.4, 1.0), (1.3, 2.2)]), [("the voices", "today")])
        self.assertEqual([p["kind"] for p in found], ["odd pause"])


class Phrases(unittest.TestCase):
    def phrase(self, sound, times):
        ears, placed, _ = ready(sound, words("Rohan coding five", times), [("rohan", "coding five")])
        return checks.together(ears, placed, "Rohan coding five")

    def test_smooth(self):
        found, seen = self.phrase(np.r_[silence(0.2), voice(1.5), silence(0.2)], [(0.2, 0.7), (0.7, 1.2), (1.2, 1.7)])
        self.assertEqual(found, [])
        self.assertEqual(len(seen), 1)

    def test_broken(self):
        sound = np.r_[silence(0.2), voice(0.5), silence(0.2), voice(1), silence(0.2)]
        found, _ = self.phrase(sound, [(0.2, 0.7), (0.9, 1.4), (1.4, 1.9)])
        self.assertEqual([p["kind"] for p in found], ["phrase broken"])

    def test_uneven(self):
        sound = np.r_[silence(0.2), voice(0.5, 110), voice(0.5, 220), voice(0.5, 110), silence(0.2)]
        found, _ = self.phrase(sound, [(0.2, 0.7), (0.7, 1.2), (1.2, 1.7)])
        self.assertEqual([p["kind"] for p in found], ["phrase uneven"])


class Sound(unittest.TestCase):
    def test_clipping(self):
        clean = np.r_[silence(0.2), voice(1, loud=0.8), silence(0.2)]
        self.assertEqual(checks.clipping(clean), [])
        self.assertEqual(len(checks.clipping(np.clip(clean * 4, -1, 1))), 1)

    def test_cut_off(self):
        whole = np.r_[silence(0.2), voice(1), silence(0.2)]
        self.assertEqual(checks.ending(checks.Listening(whole), whole), [])
        cut = whole[: int(0.8 * support.RATE)]
        self.assertEqual([p["kind"] for p in checks.ending(checks.Listening(cut), cut)], ["cut off"])


class Captions(unittest.TestCase):
    def test_late_caption(self):
        heard = words("it works and it is free", [(0, 0.3), (0.3, 0.8), (2, 2.2), (2.2, 2.4), (2.4, 2.6), (2.6, 3)])
        with tempfile.TemporaryDirectory() as name:
            file = Path(name) / "a.srt"
            file.write_text("1\n00:00:00,000 --> 00:00:01,000\nIt works\n\n2\n00:00:02,900 --> 00:00:04,000\nand it is free\n")
            found, shifts = checks.captions(file, heard)
        self.assertEqual([p["kind"] for p in found], ["caption off"])
        self.assertIn("0.90 s late", found[0]["say"])
        self.assertEqual(len(shifts), 2)


if __name__ == "__main__":
    unittest.main()

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import support
from support import RATE, silence, voice
import naming
import timeline

ASK = SimpleNamespace(language="en-US", music=False)


def windows(seconds, names):
    rows = []
    for start in np.arange(-1, seconds - 1, 0.5):
        middle = start + 1
        rows.append((start, start + 2, {n: v for n, v, a, b in names if a <= middle <= b}))
    return rows


def hear(sound, names):
    with mock.patch.object(naming, "name_all", return_value=([windows(len(sound) / RATE, names)], "test")), mock.patch.object(timeline.hearing, "ready", return_value=False):
        return timeline.build(sound, ASK)["events"]


class Timeline(unittest.TestCase):
    def test_places_a_sound(self):
        sound = np.r_[silence(2), voice(1, 500), silence(2)]
        got = hear(sound, [("dog bark", 0.9, 1.5, 3.5), ("dog", 0.8, 1.5, 3.5)])
        self.assertEqual([(e["name"], e["or"]) for e in got], [("dog bark", ["dog"])])
        self.assertAlmostEqual(got[0]["start"], 2.0, delta=0.05)
        self.assertAlmostEqual(got[0]["end"], 3.0, delta=0.05)

    def test_describes_a_sound_without_a_name(self):
        got = hear(np.r_[silence(1), voice(0.5, 500), silence(1)], [])
        self.assertEqual(len(got), 1)
        self.assertIsNone(got[0]["name"])
        self.assertEqual(got[0]["shape"]["pitch"]["kind"], "held")

    def test_one_sound_gets_one_line(self):
        sound = np.r_[silence(2), voice(1, 500), silence(2)]
        got = hear(sound, [("car horn", 0.9, 1.5, 3.5), ("burp", 0.8, 1.5, 3.5)])
        self.assertEqual([(e["name"], e["or"]) for e in got], [("car horn", ["burp"])])

    def test_silence(self):
        self.assertTrue(timeline.build(silence(2), ASK)["silent"])


class Families(unittest.TestCase):
    def test_related_names(self):
        for name, title in (("dog bark", "dog"), ("cricket chirp", "insect"), ("bird chirp tweet", "bird"), ("electric guitar", "music"), ("church bell", "bell"),
                            ("police car (siren)", "siren"), ("rain", "water"), ("speech", "speech"), ("typing computer keyboard", "typing")):
            self.assertEqual(naming.family(name), title, name)


if __name__ == "__main__":
    unittest.main()

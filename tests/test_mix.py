import unittest

import numpy as np

import support
from support import RATE, silence, voice
import mix


class Mixing(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.voice = np.r_[silence(0.3), voice(0.5, 110), silence(0.2), voice(0.7, 140), silence(0.3)]
        self.noise = rng.standard_normal(len(self.voice)) * 0.02

    def test_lines_up_a_late_voice(self):
        mixed = np.r_[silence(0.75), self.voice * 0.5 + self.noise]
        self.assertAlmostEqual(mix.line_up(mixed, self.voice) / RATE, 0.75, delta=0.001)

    def test_lines_up_when_the_start_was_trimmed(self):
        mixed = (self.voice * 0.5 + self.noise)[int(0.4 * RATE) :]
        self.assertAlmostEqual(mix.line_up(mixed, self.voice) / RATE, -0.4, delta=0.001)

    def test_one_loud_burst_does_not_throw_it_off(self):
        burst = self.noise.copy()
        burst[int(1.1 * RATE) : int(1.5 * RATE)] *= 60
        mixed = np.r_[silence(0.75), self.voice * 0.5 + burst]
        self.assertAlmostEqual(mix.line_up(mixed, self.voice) / RATE, 0.75, delta=0.001)

    def test_reads_the_level_whatever_the_volume(self):
        spot = [{"start": 0.3, "end": 0.8}]
        quiet = mix.margins(self.voice * 0.3 + self.noise * 0.3, self.voice, spot)[0]
        same = mix.margins(self.voice + self.noise, self.voice, spot)[0]
        more = mix.margins(self.voice + self.noise * 4, self.voice, spot)[0]
        self.assertAlmostEqual(quiet, same, delta=0.1)
        self.assertAlmostEqual(same - more, 12, delta=1.5)


if __name__ == "__main__":
    unittest.main()

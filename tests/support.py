import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "listen-back" / "scripts"
sys.path.insert(0, str(SCRIPTS))

RATE = 16000


def voice(seconds, tone=120.0, loud=0.2):
    t = np.arange(int(seconds * RATE)) / RATE
    wave = sum(np.sin(2 * np.pi * tone * k * t) / k for k in range(1, 12))
    fade = np.minimum(1, np.minimum(np.arange(len(t)), np.arange(len(t))[::-1]) / 160)
    return wave / np.abs(wave).max() * loud * fade


def silence(seconds):
    return np.zeros(int(seconds * RATE))


def words(text, times, sure=1.0):
    return [{"word": w, "start": a, "end": b, "sure": sure} for w, (a, b) in zip(text.split(), times)]

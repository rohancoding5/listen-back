import sys

import numpy as np

import support
import audio
import music
import shape
import band

RATE = audio.RATE


def slide(rng):
    moves = int(rng.integers(1, 6))
    way = rng.choice([-1, 1])
    tones, times = [rng.uniform(55, 88)], [0.0]
    for i in range(moves):
        tones.append(tones[-1] + way * (-1) ** i * rng.uniform(5, 12))
        times.append(times[-1] + rng.uniform(0.25, 0.9))
    t = np.arange(int(times[-1] * RATE)) / RATE
    freq = 440 * 2 ** ((np.interp(t, times, tones) - 69) / 12)
    turn = 2 * np.pi * np.cumsum(freq) / RATE
    rich = int(rng.integers(1, 9))
    sound = sum(np.sin(turn * k) / k * (freq * k < 7500) for k in range(1, rich + 1))
    return sound / np.abs(sound).max() * 0.4, ["up" if b > a else "down" for a, b in zip(tones, tones[1:])]


def tune(rng):
    kind = rng.choice(["piano", "pad", "saw"])
    tones = [int(rng.integers(52, 82))]
    while len(tones) < rng.integers(3, 9):
        step = int(rng.integers(-7, 8))
        if step and 50 <= tones[-1] + step <= 86:
            tones.append(tones[-1] + step)
    size = rng.uniform(0.18, 0.5)
    sound = np.concatenate([band.pluck(t, size, kind, rng) for t in tones])
    return sound / np.abs(sound).max() * 0.4, [f"{band.NAMES[t % 12]}{t // 12 - 1}" for t in tones]


def taps(rng):
    count, gap = int(rng.integers(4, 13)), rng.uniform(0.2, 0.9)
    out = np.zeros(int((count * gap + 0.3) * RATE))
    kind = rng.choice(["snare", "hat", "kick"])
    for i in range(count):
        hit = band.drum(kind, rng) * rng.uniform(0.6, 1)
        start = int((0.05 + i * gap + rng.normal(0, 0.004)) * RATE)
        out[start : start + len(hit)] += hit[: len(out) - start]
    return out * 0.6, (count, gap)


def main():
    seed = {"tune": 100, "score": 200}[sys.argv[1]]
    for noise, name in ((0.0, "clean"), (0.02, "with hiss")):
        rng = np.random.default_rng(seed)
        slides = notes = counts = speeds = 0
        for i in range(40):
            edge = np.zeros(RATE // 5)

            def ears(sound):
                sound = np.r_[edge, sound, edge]
                return shape.describe(sound + noise * rng.standard_normal(len(sound)))

            sound, truth = slide(rng)
            got = ears(sound)["pitch"]
            slides += got.get("goes") == truth
            if got.get("goes") != truth and "--show" in sys.argv:
                print("slide", truth, got.get("kind"), got.get("goes"))
            sound, truth = tune(rng)
            got = ears(sound)["pitch"]
            heard = [n["note"] for n in got.get("notes", [])]
            notes += heard == truth
            if heard != truth and "--show" in sys.argv:
                print("tune", truth, got.get("kind"), heard)
            sound, (count, gap) = taps(rng)
            got = ears(sound)["beat"]
            counts += got["count"] == count
            speeds += got["count"] > 1 and abs(got["gap"] / gap - 1) < 0.05
            if got["count"] != count and "--show" in sys.argv:
                print("taps", count, round(gap, 2), got["count"], got.get("gap"))
        print(f"{name:<10} slides {slides} of 40, tunes note for note {notes} of 40, hits counted {counts} of 40, speed within 5% {speeds} of 40")


if __name__ == "__main__":
    main()

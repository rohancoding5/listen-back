import numpy as np

RATE = 16000
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
LOOPS = {
    "major": [[(0, 1), (7, 1), (9, 0), (5, 1)], [(0, 1), (9, 0), (5, 1), (7, 1)], [(0, 1), (5, 1), (0, 1), (7, 1)], [(2, 0), (7, 1), (0, 1), (0, 1)]],
    "minor": [[(0, 0), (8, 1), (3, 1), (10, 1)], [(0, 0), (5, 0), (7, 0), (0, 0)], [(0, 0), (10, 1), (8, 1), (10, 1)], [(0, 0), (5, 0), (10, 1), (3, 1)]],
}
BEATS = {
    "four": ([0, 1, 2, 3], [1, 3], [k / 2 for k in range(8)]),
    "rock": ([0, 2, 2.5], [1, 3], [k / 2 for k in range(8)]),
    "slow": ([0, 1.5, 2.75], [2], [k / 4 for k in range(16)]),
    "broken": ([0, 0.75, 2.5], [1, 3], [0, 0.5, 1, 1.5, 1.75, 2, 2.5, 3, 3.5]),
    "none": ([], [], []),
}


def pluck(tone, seconds, kind, rng):
    t = np.arange(int(seconds * RATE)) / RATE
    f = 440 * 2 ** ((tone - 69) / 12)
    if kind == "piano":
        return sum(np.sin(2 * np.pi * f * k * t) / k**1.3 for k in range(1, 9) if f * k < 7800) * np.exp(-t * 2.2)
    if kind == "pad":
        slow = np.minimum(1, t / 0.08) * np.minimum(1, (seconds - t) / 0.05)
        return sum(np.sin(2 * np.pi * f * d * k * t + rng.uniform(0, 6)) / k for k in range(1, 7) for d in (0.997, 1.003) if f * k < 7800) * slow * 0.5
    saw = 2 * ((f * t) % 1) - 1
    return np.convolve(saw, np.ones(9) / 9, "same") * np.exp(-t * 3)


def drum(kind, rng):
    if kind == "kick":
        t = np.arange(int(0.18 * RATE)) / RATE
        return np.sin(2 * np.pi * (50 * t + 60 * (1 - np.exp(-t * 30)) / 30)) * np.exp(-t * 18)
    size = 0.14 if kind == "snare" else 0.04
    t = np.arange(int(size * RATE)) / RATE
    hiss = rng.standard_normal(len(t))
    if kind == "hat":
        return np.diff(hiss, prepend=0) * np.exp(-t * 90) * 0.25
    return (hiss * 0.5 + np.sin(2 * np.pi * 190 * t)) * np.exp(-t * 24) * 0.6


def song(bpm, root, mode, seed, beat="four", kind="piano", bars=8, loose=0.006, tune=True, changes=None):
    rng = np.random.default_rng(seed)
    pace = 60 / bpm
    out = np.zeros(int((bars * 4 * pace + 1) * RATE))

    def put(at, sound, loud):
        start = max(0, int((at + rng.normal(0, loose)) * RATE))
        end = min(len(out), start + len(sound))
        out[start:end] += sound[: end - start] * loud

    changes = LOOPS[mode][seed % 4 if changes is None else changes]
    scale = [0, 2, 4, 5, 7, 9, 11] if mode == "major" else [0, 2, 3, 5, 7, 8, 10]
    names = []
    for bar in range(bars):
        step, major = changes[bar % 4]
        base = 48 + (root + step) % 12
        names.append(NAMES[base % 12] + ("" if major else "m"))
        tones = [base, base + (4 if major else 3), base + 7]
        start = bar * 4 * pace
        hits = [0] if kind == "pad" else [0, 1.5, 2, 3.5] if beat != "none" else [0, 1, 2, 3]
        for at in hits:
            for tone in tones:
                put(start + at * pace, pluck(tone + 12, (4 if kind == "pad" else 1.2) * pace, kind, rng), 0.16)
        put(start, pluck(base - 12, 1.8 * pace, "saw", rng), 0.3)
        put(start + 2 * pace, pluck(base - 12, 1.8 * pace, "saw", rng), 0.3)
        if tune:
            for at in (0, 1, 2, 2.5, 3):
                pick = tones[rng.integers(3)] if rng.random() < 0.65 else 48 + root + scale[rng.integers(7)]
                put(start + at * pace, pluck(pick + 24, 0.7 * pace, "piano", rng), 0.16)
        for name, spots in zip(("kick", "snare", "hat"), BEATS[beat]):
            for at in spots:
                put(start + at * pace, drum(name, rng), {"kick": 0.7, "snare": 0.5, "hat": 0.5}[name])
    return out / np.abs(out).max() * 0.6, names

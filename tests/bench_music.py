import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import support
import audio
import band
import music


def cousin(root, mode):
    return f"{band.NAMES[(root + 9) % 12]} minor" if mode == "major" else f"{band.NAMES[(root + 3) % 12]} major"


def main():
    seed = {"tune": 5, "score": 900}[sys.argv[1]]
    rng = np.random.default_rng(seed)
    count, exact, double, keys, cousins, chords = 40, 0, 0, 0, 0, []
    with tempfile.TemporaryDirectory() as name:
        for i in range(count):
            speed, root, mode = float(rng.uniform(62, 178)), int(rng.integers(12)), ["major", "minor"][i % 2]
            sound, names = band.song(speed, root, mode, seed + i, list(band.BEATS)[i % 5], ["piano", "pad", "saw"][i % 3], loose=0.012, changes=i // 2 % 4)
            sound = sound + 0.01 * rng.standard_normal(len(sound))
            path = Path(name) / "song.mp3"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(audio.RATE), "-i", "-", "-b:a", "64k", str(path)], input=sound.astype("<f4").tobytes(), check=True)
            got = music.describe(audio.load(path))
            heard = got["tempo"]["bpm"] if got["tempo"] else 0
            good = abs(heard / speed - 1) < 0.02
            exact += good
            double += not good and any(abs(heard / speed / k - 1) < 0.02 for k in (0.5, 2))
            keys += got["key"]["name"] == f"{band.NAMES[root]} {mode}"
            cousins += got["key"]["name"] == cousin(root, mode)
            bar = 240 / speed
            chords += [any(c["start"] < (j + 0.5) * bar < c["end"] and c["name"] == n for c in got["chords"]) for j, n in enumerate(names)]
            if "--show" in sys.argv and not (good and got["key"]["name"] == f"{band.NAMES[root]} {mode}"):
                print(f"{speed:.1f} heard {heard}, {band.NAMES[root]} {mode} heard {got['key']['name']}, {list(band.BEATS)[i % 5]}")
    print(f"{count} songs: tempo right {exact}, half or double {double}, key right {keys}, its relative key {cousins}, chords right {100 * np.mean(chords):.0f}%")


if __name__ == "__main__":
    main()

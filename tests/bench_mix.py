import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from bench import LINES, VOICES, audio, hearing, speak

import mix
import script


def tune(seconds, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * audio.RATE)) / audio.RATE
    out = np.zeros(len(t))
    chords = [[220, 262, 330], [175, 220, 262], [262, 330, 392], [196, 247, 294]]
    for i in range(int(seconds / 0.25) + 1):
        chord = chords[(i // 8) % 4]
        start = int(i * 0.25 * audio.RATE)
        part = t[: len(t) - start]
        if len(part) == 0:
            break
        note = chord[rng.integers(3)] * rng.choice([1, 2, 4])
        out[start:] += np.exp(-part / 0.3) * sum(np.sin(2 * np.pi * note * k * part) / k for k in range(1, 9))
        if i % 2:
            out[start : start + 800] += rng.standard_normal(len(out[start : start + 800])) * np.exp(-np.arange(len(out[start : start + 800])) / 200)
    for f in chords[0]:
        out += 0.3 * sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 6))
    return out / np.sqrt(np.mean(out**2))


def encode(path, sound):
    data = np.clip(sound, -1, 1).astype("<f4").tobytes()
    command = ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(audio.RATE), "-ac", "1", "-i", "-", "-ar", "48000", str(path)]
    subprocess.run(command, input=data, check=True, timeout=30)


def true_room(voice, music, word):
    a, b = mix.spectrum(voice), mix.spectrum(music)
    w = mix.weights(np.fft.rfftfreq(1024, 1 / audio.RATE))
    i, j = int(word["start"] * audio.RATE / 256), int(word["end"] * audio.RATE / 256) + 1
    return 10 * np.log10((np.abs(a[i:j]) ** 2 * w).sum() / (np.abs(b[i:j]) ** 2 * w).sum())


def main():
    split = sys.argv[1]
    clips, errors, buried, clean, stray = [], [], [], [], 0
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        for n, voice in enumerate(VOICES[split]):
            for index, line in enumerate(LINES[split]):
                if (n + index) % 2 == 0:
                    speech = speak(voice, line[0], folder / "say.wav")
                    speech = speech / np.sqrt(np.mean(speech[np.abs(speech) > 0.01] ** 2)) * 0.1
                    clips.append((line[3], speech, tune(len(speech) / audio.RATE, 10 * n + index) * 0.1))
        pairs = []
        for (target, speech, music), words in zip(clips, hearing.hear_all([c[1] for c in clips])[0]):
            spot = next((w for w in words if w["word"].lower().strip(".,") == target), None)
            if not spot:
                continue
            for lost in (False, True):
                bed = music * 10 ** (-14 / 20)
                if lost:
                    swell = np.ones(len(bed))
                    swell[int((spot["start"] - 0.05) * audio.RATE) : int((spot["end"] + 0.05) * audio.RATE)] = 10 ** (28 / 20)
                    bed = bed * np.convolve(swell, np.ones(400) / 400, "same")
                late = np.zeros(int(0.7 * audio.RATE))
                audio.save(folder / "voice.wav", speech * 0.5)
                encode(folder / "mix.m4a", np.r_[late, speech + bed] * 0.4)
                mixed, moved, _ = mix.pair(folder / "mix.m4a", folder / "voice.wav")
                rooms = [(w["start"] + 0.7, true_room(speech, bed, w)) for w in words]
                pairs.append((target, mixed, moved, lost, rooms))
        heard = hearing.hear_all([sound for p in pairs for sound in (p[2], p[1])])[0]
    for i, (target, mixed, moved, lost, rooms) in enumerate(pairs):
        alone = [w for w in heard[2 * i] if script.sounds(w["word"])]
        room, problems = mix.compare(mixed, moved, alone, heard[2 * i + 1])
        if "--show" in sys.argv:
            print(target, "buried" if lost else "clean", [p["say"] for p in problems])
        if lost:
            stray += sum(min(rooms, key=lambda r: abs(r[0] - p["at"]))[1] > 8 for p in problems)
            buried.append(any(target in p["say"].lower() for p in problems))
        else:
            clean.append(len(problems))
            errors.append(float(np.median(room) - np.median([r for _, r in rooms])))
    print(f"buried words caught {sum(buried)} of {len(buried)}, clear words blamed {stray}")
    print(f"clean mixes with no problems {sum(c == 0 for c in clean)} of {len(clean)}, false alarms {sum(clean)}")
    print(f"voice-to-music level is off by {np.mean(np.abs(errors)):.1f} dB on average, {np.max(np.abs(errors)):.1f} at worst, lean {np.mean(errors):+.1f}")


if __name__ == "__main__":
    main()

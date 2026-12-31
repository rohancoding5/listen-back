import csv
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import support
import audio
import band
import timeline
from bench import LINES, VOICES, say
from sound_names import right

SOUNDS = {
    "tune": ["cat", "crying_baby", "keyboard_typing", "church_bells", "frog", "pouring_water"],
    "score": ["dog", "siren", "car_horn", "rooster", "glass_breaking", "laughing", "clapping", "door_wood_knock", "coughing", "thunderstorm"],
}


def loudness(sound):
    return np.sqrt(np.mean(sound[np.abs(sound) > 0.01 * np.abs(sound).max()] ** 2))


def main():
    folder, split = Path(sys.argv[1]), sys.argv[2]
    with open(folder / "esc50.csv", newline="") as file:
        files = {r["category"]: folder / "audio" / r["filename"] for r in csv.DictReader(file) if (folder / "audio" / r["filename"]).exists()}
    rng = np.random.default_rng({"tune": 1, "score": 2}[split])
    named = placed = music = beat = spoke = 0
    late, extra, total = [], 0, len(SOUNDS[split])
    with tempfile.TemporaryDirectory() as name:
        for i, category in enumerate(SOUNDS[split]):
            voice = say(VOICES[split][i % len(VOICES[split])], LINES[split][i % len(LINES[split])][0], Path(name) / "say.wav")
            on = np.flatnonzero(np.abs(voice) > 0.01)
            voice = voice[on[0] : on[-1]]
            clip = audio.load(files[category])
            loud = audio.level(clip)
            clip = clip[int(np.flatnonzero(loud > loud.max() - 25)[0] * 0.01 * audio.RATE) :][: 3 * audio.RATE]
            speed = float(rng.uniform(75, 160))
            tune, _ = band.song(speed, int(rng.integers(12)), "minor", 50 + i, "rock", "piano", bars=6)
            parts, marks, at = [], [], 0.0
            for part, gap in ((voice, 0.5), (clip, 1.0), (tune, 1.2)):
                parts += [np.zeros(int(gap * audio.RATE)), part / loudness(part) * 0.08]
                marks.append(at + gap)
                at += gap + len(part) / audio.RATE
            sound = np.concatenate(parts)
            sound = np.clip(sound + 0.0005 * rng.standard_normal(len(sound)), -1, 1)
            got = timeline.build(sound, SimpleNamespace(language="en-US", music=False))["events"]
            if "--show" in sys.argv:
                print(category, [round(m, 2) for m in marks], round(speed), [(e["kind"], e.get("name") or e.get("text", "")[:30], e["start"], e["end"], e.get("tempo", {}) and (e.get("tempo") or {}).get("bpm")) for e in got])
            spoke += any(e["kind"] == "voice" and abs(e["start"] - marks[0]) < 0.4 for e in got)
            hit = [e for e in got if e["kind"] in ("sound", "singing", "talking") and e["end"] > marks[1] and e["start"] < marks[1] + 3]
            named += any(right(category, n) for e in hit for n in [e["name"] or "", *e.get("or", [])])
            if hit:
                gap = min(abs(e["start"] - marks[1]) for e in hit)
                placed += gap < 0.3
            song = [e for e in got if e["kind"] == "music" and e["end"] > marks[2] + 3]
            music += bool(song) and abs(song[0]["start"] - marks[2]) < 0.5
            beat += bool(song) and any(abs((song[0]["tempo"] or {"bpm": 0})["bpm"] / speed / k - 1) < 0.03 for k in (0.5, 1, 2))
            extra += len(got) - len([e for e in got if e["kind"] == "voice"]) - bool(hit) - bool(song)
    print(f"{total} scenes: voice found {spoke}, sound found within 0.3 s {placed} and named right {named}, music found within 0.5 s {music} with the right beat {beat}, things that were not there {extra}")


if __name__ == "__main__":
    main()

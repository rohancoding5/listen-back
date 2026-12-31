import hashlib
import os
import pickle
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills" / "listen-back" / "scripts"))

import audio
import hearing
import listen

VOICES = {
    "tune": ["Samantha", "Daniel", "Karen", "Flo (English (US))"],
    "score": ["Moira", "Tessa", "Rishi", "Eddy (English (US))", "Shelley (English (UK))"],
}
LINES = {
    "tune": [
        ("This tool checks the voice in your video before you post it.", "checks", "changes", "video", "vid", "eo", "voice"),
        ("We recorded the whole message again because the first one was too quiet.", "whole", "old", "message", "mess", "age", "first"),
        ("Open the project folder and look for the newest recording.", "newest", "oldest", "folder", "fold", "er", "project"),
        ("Every morning the students walk to the library, and they study until lunch.", "students", "teachers", "library", "li", "brary", "study"),
    ],
    "score": [
        ("The camera moves slowly across the kitchen while the music plays.", "slowly", "quickly", "kitchen", "kitch", "en", "music"),
        ("My brother built a small robot, and it can sort the letters by color.", "small", "large", "robot", "ro", "bot", "letters"),
        ("Please send the final invoice to the office on Monday morning.", "final", "second", "invoice", "in", "voice", "office"),
        ("You can change the background later, but the title has to stay.", "title", "photo", "background", "back", "ground", "later"),
        ("The river was higher than usual after three days of rain.", "higher", "lower", "river", "riv", "er", "three"),
    ],
}


CACHE = Path(os.environ["BENCH_CACHE"]) if "BENCH_CACHE" in os.environ else None
STORE = pickle.loads(CACHE.read_bytes()) if CACHE and CACHE.exists() else {}
HEAR = hearing.hear_all


def remember(sounds, language="en-US"):
    marks = [hashlib.sha256(np.round(s, 3).astype("<f4").tobytes() + os.environ.get("LISTEN_BACK_MODEL", "").encode()).hexdigest() for s in sounds]
    new = [i for i, m in enumerate(marks) if m not in STORE]
    for start in range(0, len(new), 40):
        part = new[start : start + 40]
        heard, STORE["engine"] = HEAR([sounds[i] for i in part], language)
        STORE.update({marks[i]: h for i, h in zip(part, heard)})
        if CACHE:
            CACHE.write_bytes(pickle.dumps(STORE))
    return [[dict(w) for w in STORE[m]] for m in marks], STORE["engine"]


hearing.hear_all = remember


def speak(voice, text, path):
    if (voice, text) not in STORE:
        STORE[voice, text] = say(voice, text, path).astype(np.float32)
    return STORE[voice, text].astype(float)


def say(voice, text, path):
    subprocess.run(["say", "-v", voice, "-o", str(path), "--data-format=LEI16@24000", text], check=True)
    sound = audio.load(path)
    return np.r_[np.zeros(2400), sound, np.zeros(2400)]


def shift(sound, start, end, semitones):
    a, b = int(start * audio.RATE), int(end * audio.RATE)
    rate = 2 ** (semitones / 12)
    run = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(audio.RATE), "-ac", "1", "-i", "-", "-af",
         f"asetrate={audio.RATE * rate:.0f},aresample={audio.RATE},atempo={1 / rate:.4f}", "-f", "f32le", "-"],
        input=sound[a:b].astype("<f4").tobytes(), capture_output=True, check=True,
    )
    piece = np.frombuffer(run.stdout, np.float32).astype(float)
    piece = np.pad(piece, (0, max(0, b - a - len(piece))))[: b - a]
    fade = np.minimum(1, np.minimum(np.arange(b - a), np.arange(b - a)[::-1]) / 160)
    out = sound.copy()
    out[a:b] = piece * fade + sound[a:b] * (1 - fade)
    return out


def spot(words, target):
    return next((w for w in words if w["word"].lower().strip(".,") == target), None)


def spoken(voice, line, path):
    text, word, wrong, whole, head, tail, tone = line
    at = text.index(tone)
    yield "clean", None, speak(voice, text, path)
    yield "missing word", word, speak(voice, text.replace(word + " ", "", 1), path)
    yield "wrong word", word, speak(voice, text.replace(word, wrong, 1), path)
    yield "odd pause", tone, speak(voice, text[:at] + "[[slnc 550]] " + text[at:], path)


def edited(plain, words, line):
    whole, tone = line[3], line[6]
    found = spot(words, whole)
    if found:
        middle = int((found["start"] + found["end"]) / 2 * audio.RATE)
        for size in (0.25, 0.4):
            yield f"gap in word {size}", whole, np.r_[fade_out(plain[:middle]), np.zeros(int(size * audio.RATE)), fade_in(plain[middle:])]
    found = spot(words, tone)
    if found:
        yield "tone jump", tone, shift(plain, found["start"], found["end"], 9)
    loud = np.flatnonzero(np.abs(plain) > 0.05 * np.abs(plain).max())
    yield "cut off", None, plain[: loud[-1] - int(0.12 * audio.RATE)]
    yield "clipping", None, np.clip(plain / np.abs(plain).max() * 5, -1, 1)


def fade_out(sound):
    sound = sound.copy()
    sound[-80:] *= np.linspace(1, 0, 80)
    return sound


def fade_in(sound):
    sound = sound.copy()
    sound[:80] *= np.linspace(0, 1, 80)
    return sound


KINDS = {
    "missing word": {"missing", "different"},
    "wrong word": {"different", "missing"},
    "gap in word 0.25": {"gap in word"},
    "gap in word 0.4": {"gap in word"},
    "odd pause": {"odd pause", "long pause"},
    "tone jump": {"tone jump"},
    "cut off": {"cut off"},
    "clipping": {"clipping"},
}


def gather(split):
    jobs = [(v, i) for v in VOICES[split] for i in range(len(LINES[split]))]
    with tempfile.TemporaryDirectory() as name:
        def one(job):
            voice, index = job
            path = Path(name) / f"{voices(voice)}{index}.wav"
            return [(voice, index, *c) for c in spoken(voice, LINES[split][index], path)]

        with ThreadPoolExecutor(2) as pool:
            clips = [c for group in pool.map(one, jobs) for c in group]
    heard, engine = hearing.hear_all([c[4] for c in clips])
    more = []
    for (voice, index, fault, _, sound), words in zip(clips, heard):
        if fault == "clean" and words:
            more += [(voice, index, *c) for c in edited(sound, words, LINES[split][index])]
    again, _ = hearing.hear_all([c[4] for c in more])
    return clips + more, heard + again, engine


def voices(name):
    return "".join(c for c in name if c.isalnum())


def main():
    split = sys.argv[1]
    clips, heard, engine = gather(split)
    audio.loudness = lambda path: (None, None)
    asks = [SimpleNamespace(script=LINES[split][c[1]][0], language="en-US", together=None, captions=None) for c in clips]
    starts = [listen.begin("clip.wav", a, c[4], h, engine) for a, c, h in zip(asks, clips, heard)]
    said = hearing.hear_all([p for s in starts for p in s["pieces"]])[0]
    rows = []
    for (voice, index, fault, target, _), start, ask in zip(clips, starts, asks):
        count = len(start["pieces"])
        result = listen.finish(start, ask, said[:count])
        said = said[count:]
        hits = [p for p in result["problems"] if p["kind"] in KINDS.get(fault, ()) and (target is None or target in p["say"].lower())]
        near = [p for p in result["problems"] + result["breaks"] if p["kind"] in ("gap in word", "odd pause", "small break") and target and target in p["say"].lower()]
        rows.append({"voice": voice, "line": index, "fault": fault, "caught": bool(hits), "near": bool(near), "small": len(result["breaks"]), "said": [p["kind"] + ": " + p["say"] for p in result["problems"]]})
    if "--show" in sys.argv:
        for r in rows:
            if (r["fault"] == "clean" and r["said"]) or (r["fault"] != "clean" and not r["caught"]):
                print(r["voice"][:8], r["line"], r["fault"], "|", " ; ".join(r["said"])[:200])
    print(f"{len(rows)} clips, heard with {engine}")
    summary(rows)
    print(f"small breaks listed on clean clips: {sum(r['small'] for r in rows if r['fault'] == 'clean')}")


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["fault"]].append(r)
    for fault, group in groups.items():
        if fault == "clean":
            wrong = [s for r in group for s in r["said"]]
            print(f"{'clean clips':<18} {sum(not r['said'] for r in group)} of {len(group)} came back with no problems, {len(wrong)} false alarms")
        else:
            tail = f", {sum(r['near'] for r in group)} of {len(group)} pointed at beside the word" if fault.startswith("gap") else ""
            print(f"{fault:<18} {sum(r['caught'] for r in group)} of {len(group)} caught{tail}")


if __name__ == "__main__":
    main()

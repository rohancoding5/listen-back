import re
from pathlib import Path

import numpy as np

import audio
import script

HOP = audio.HOP
PAUSE_IN_WORD = 0.18
PAUSE_IN_PHRASE = 0.12
PAUSE_NO_MARK = 0.35
PAUSE_LONG = 1.0
TONE_STEP = 7.0
TONE_PHRASE = 7.0
FLAT = 1.5


class Listening:
    def __init__(self, sound):
        self.sound = sound
        self.level = audio.level(sound)
        self.tone = audio.pitch(sound)
        size = min(len(self.level), len(self.tone))
        self.level, self.tone = self.level[:size], self.tone[:size]
        self.top = float(np.percentile(self.level, 95))
        self.floor = float(np.percentile(self.level, 3))
        self.quiet_between = self.top - self.floor > 28
        self.speech = self.level > max(self.top - 32, self.floor + 6)
        voiced = self.tone[~np.isnan(self.tone)]
        self.middle = float(np.median(voiced)) if len(voiced) else 0.0
        self.spread = float(np.percentile(voiced, 90) - np.percentile(voiced, 10)) if len(voiced) else 0.0
        self.gaps = self.silences(0.06)

    def silences(self, shortest):
        edges = np.flatnonzero(np.diff(np.r_[0, (~self.speech).astype(int), 0]))
        found = [(a * HOP, b * HOP) for a, b in zip(edges[::2], edges[1::2])]
        end = len(self.speech) * HOP
        return [(a, b) for a, b in found if b - a >= shortest and a > 0 and b < end]

    def about(self, start, end):
        a, b = int(start / HOP), max(int(end / HOP), int(start / HOP) + 1)
        tone = self.tone[a:b]
        tone = tone[~np.isnan(tone)]
        loud = self.level[a:b][self.speech[a:b]]
        steady = len(tone) >= 6 and np.percentile(tone, 75) - np.percentile(tone, 25) < 5
        return (float(np.median(tone)) - self.middle if steady else None), float(np.percentile(loud, 80)) if len(loud) else None


def clock(seconds):
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def quote(text):
    return "\u201c" + text.strip(".,;:!?\u2026") + "\u201d"


def note(kind, at, say, **more):
    return {"kind": kind, "at": None if at is None else round(at, 2), "say": say, **more}


def wording(placed, extra):
    found = []
    for word in placed:
        if word["state"] == "missing":
            tail = f" after {quote(word['after'])}" if word["after"] else " at the start"
            found.append(note("missing", word.get("near"), f"{quote(word['text'])} is in the script but I did not hear it{tail}"))
        elif word["state"] == "different":
            found.append(note("different", word["start"], f"{quote(word['text'])} was heard as {quote(word['heard'])}"))
    for word in extra:
        found.append(note("extra", word["start"], f"heard {quote(word['word'])}, which is not in the script"))
    return found


def boundary(words, i, gap):
    words[i]["end"] = max(words[i]["start"] + 0.04, gap[0])
    words[i + 1]["start"] = gap[1]
    words[i + 1]["end"] = max(words[i + 1]["end"], gap[1] + 0.06)
    words[i]["start"] = min(words[i]["start"], gap[0] - 0.04)


def sort_gaps(ears, words, phrases):
    gaps = [g for g in ears.gaps if g[1] - g[0] >= 0.1 and words and g[0] > words[0]["start"] and g[1] < words[-1]["end"]]
    pairs = []
    for i in range(len(words) - 1):
        if words[i].get("stop"):
            for gap in gaps:
                far = max(0, gap[0] - words[i + 1]["start"], words[i]["end"] - gap[1])
                middle = abs((gap[0] + gap[1]) / 2 - (words[i]["end"] + words[i + 1]["start"]) / 2)
                if far <= 0.35:
                    pairs.append((far + 0.1 * middle - 0.3 * (gap[1] - gap[0]), i, gap))
    known, used = {}, set()
    for _, i, gap in sorted(pairs):
        if i not in used and gap not in known:
            known[gap] = i
            used.add(i)
    spans = [(words[i]["start"] - 0.2, words[j]["end"] + 0.2) for phrase in phrases for i, j in find(words, phrase)]
    doubts = [
        g for g in gaps
        if g not in known and g[1] - g[0] >= (PAUSE_IN_PHRASE if any(a < g[0] and g[1] < b for a, b in spans) else PAUSE_IN_WORD)
    ]
    return known, doubts


def sides(sound, gap):
    quiet = np.zeros(int(0.25 * audio.RATE))
    a, b = int(gap[0] * audio.RATE), int(gap[1] * audio.RATE)
    reach = int(2.5 * audio.RATE)
    return [np.r_[quiet, sound[max(0, a - reach) : a], quiet], np.r_[quiet, sound[b : b + reach], quiet]]


def matches(words, heard, last):
    spoken = [w for w in heard if script.sounds(w["word"])]
    done, loose = None, ""
    for mine, theirs in script.align(words, spoken):
        if mine and theirs:
            one = "".join("".join(words[i]["say"]) for i in mine)
            two = "".join("".join(script.sounds(spoken[j]["word"])) for j in theirs)
            if script.alike(one, two) >= 0.85:
                if last or done is None:
                    done = mine[-1] if last else mine[0]
                if last:
                    loose = ""
                continue
        if theirs and (last or done is None):
            loose += "".join("".join(script.sounds(spoken[j]["word"])) for j in theirs)
    return done, loose


def judge(words, gap, left, right):
    near = [i for i, w in enumerate(words) if w["end"] > gap[0] - 3.2 and w["start"] < gap[1] + 3.2]
    before = [i for i in near if words[i]["start"] < gap[1] + 0.35]
    after = [i for i in near if words[i]["end"] > gap[0] - 0.35]
    if not before or not after:
        return None
    k, tail = matches([words[i] for i in before], left, True)
    n, head = matches([words[i] for i in after], right, False)
    k = before[k] if k is not None else before[0] - 1
    if n is None:
        return None
    n = after[n]
    if n == k + 1:
        if tail and len("".join(words[n]["say"])) > 4:
            return "inside", n
        if head and k >= 0 and len("".join(words[k]["say"])) > 4:
            return "inside", k
        return ("between", k) if k >= 0 else None
    if n == k:
        return "inside", k
    if n == k + 2:
        whole = "".join(words[k + 1]["say"])
        if len(whole) > 4 and words[k + 1].get("state") == "ok":
            return "inside", k + 1
        if not head and script.alike(tail, whole) >= 0.6:
            return "between", k + 1
        if not tail and script.alike(head, whole) >= 0.6 and k >= 0:
            return "between", k
        return "inside", k + 1
    return None


def pauses(ears, words, known, doubts, verdicts):
    found = []
    for gap, i in known.items():
        boundary(words, i, gap)
    for gap, verdict in zip(doubts, verdicts):
        if verdict and verdict[0] == "between" and verdict[1] + 1 < len(words):
            boundary(words, verdict[1], gap)
    for gap, verdict in [*((g, ("between", i)) for g, i in known.items()), *zip(doubts, verdicts)]:
        size = gap[1] - gap[0]
        if verdict is None:
            if size >= PAUSE_NO_MARK:
                close = min(words, key=lambda w: abs((w["start"] + w["end"]) / 2 - gap[0]))
                found.append(note("odd pause", gap[0], f"{size:.2f} s pause near {quote(close['text'])}, and I could not tell which word it belongs to"))
            continue
        place, i = verdict
        if place == "inside":
            words[i]["start"], words[i]["end"] = min(words[i]["start"], gap[0] - 0.05), max(words[i]["end"], gap[1] + 0.05)
            if size >= PAUSE_IN_WORD:
                found.append(note("gap in word", gap[0], f"{size:.2f} s gap inside {quote(words[i]['text'])}"))
        elif i + 1 < len(words):
            one, two = quote(words[i]["text"]), quote(words[i + 1]["text"])
            if size >= PAUSE_LONG:
                found.append(note("long pause", gap[0], f"{size:.2f} s pause between {one} and {two}"))
            elif size >= PAUSE_NO_MARK and not words[i].get("stop"):
                found.append(note("odd pause", gap[0], f"{size:.2f} s pause between {one} and {two}, with no punctuation there"))
    return found


def small_breaks(words, doubts, verdicts):
    seen = []
    for gap, verdict in zip(doubts, verdicts):
        size = gap[1] - gap[0]
        if verdict and verdict[0] == "between" and PAUSE_IN_WORD <= size < PAUSE_NO_MARK and verdict[1] + 1 < len(words):
            seen.append(note("small break", gap[0], f"{size:.2f} s break beside {quote(words[verdict[1]]['text'])} and {quote(words[verdict[1] + 1]['text'])}"))
    return seen


def find(words, phrase):
    want, spots = "".join(script.sounds(phrase)), []
    for i in range(len(words)):
        joined = ""
        for j in range(i, len(words)):
            joined += "".join(words[j]["say"])
            if joined == want:
                spots.append((i, j))
            if len(joined) >= len(want):
                break
    return spots


def jumps(ears, words):
    found = []
    for one, two in zip(words, words[1:]):
        if one["tone"] is None or two["tone"] is None or one.get("stop") or two["start"] - one["end"] > 0.15:
            continue
        step = two["tone"] - one["tone"]
        if two.get("stop") and step < 0:
            continue
        if abs(step) >= max(TONE_STEP, ears.spread * 0.9):
            way = "up" if step > 0 else "down"
            found.append(
                note("tone jump", two["start"], f"tone jumps {way} {abs(step):.0f} semitones from {quote(one['text'])} to {quote(two['text'])}")
            )
    return found


def together(ears, words, phrase):
    found, seen = [], []
    for i, j in find(words, phrase):
        start, end = words[i]["start"], words[j]["end"]
        breaks = [(a, b) for a, b in ears.gaps if a > start + 0.03 and b < end - 0.03 and b - a >= PAUSE_IN_PHRASE]
        steps = split_tone(ears, start, end)
        wide = max(steps) - min(steps) if len(steps) > 1 else 0.0
        seen.append({"at": round(start, 2), "end": round(end, 2), "gap": round(max([b - a for a, b in breaks], default=0), 2), "tone": round(wide, 1)})
        for a, b in breaks:
            found.append(note("phrase broken", a, f"{b - a:.2f} s gap in the middle of {quote(phrase)}"))
        if wide >= TONE_PHRASE:
            found.append(note("phrase uneven", start, f"tone moves {wide:.0f} semitones across {quote(phrase)}"))
    return found, seen


def split_tone(ears, start, end):
    count = max(2, round((end - start) / 0.25))
    marks = np.linspace(start, end, count + 1)
    tones = [ears.about(a, b)[0] for a, b in zip(marks, marks[1:])]
    return [t for t in tones if t is not None]


def quiet(words):
    words = [w for w in words if w["level"] is not None and len("".join(script.sounds(w["text"]))) > 3]
    if len(words) < 5:
        return []
    usual = float(np.median([w["level"] for w in words]))
    return [
        note("quiet word", w["start"], f"{quote(w['text'])} is {usual - w['level']:.0f} dB quieter than the rest")
        for w in words
        if usual - w["level"] >= 14
    ]


def ending(ears, sound):
    loud = 10 * np.log10(np.mean(sound[-int(0.02 * audio.RATE) :] ** 2) + 1e-10)
    if loud <= ears.top - 25:
        return []
    return [note("cut off", len(sound) / audio.RATE, "the sound stops suddenly at the end, so the last word may be cut off")]


def clipping(sound):
    top = np.abs(sound).max()
    if top < 0.5:
        return []
    flat = np.abs(sound) >= top * 0.999
    runs = np.flatnonzero(np.diff(np.r_[0, flat.astype(int), 0]))
    long = [(a, b) for a, b in zip(runs[::2], runs[1::2]) if b - a >= 3]
    if len(long) < 5:
        return []
    return [note("clipping", long[0][0] / audio.RATE, f"the sound is clipped in {len(long)} places, starting here")]


def captions(path, heard):
    text = Path(path).read_text(encoding="utf-8-sig").replace("\r", "")
    stamp = r"(?:(\d+):)?(\d+):(\d+)[.,](\d+)"
    found, shifts, spoken = [], [], [w for w in heard if script.sounds(w["word"])]
    cues = []
    for block in re.split(r"\n\s*\n", text):
        times = re.search(stamp + r"\s*-->\s*" + stamp + r"[^\n]*\n(.*)", block, re.S)
        if times:
            h, m, s, f = times.group(1, 2, 3, 4)
            said = re.sub(r"<[^>]+>", "", times.group(9)).strip()
            if script.sounds(said):
                cues.append((int(h or 0) * 3600 + int(m) * 60 + int(s) + float("0." + f), said))
    if not cues:
        audio.stop(f"Found no captions in {path}. It should be an .srt or .vtt file.")
    wanted, first = [], []
    for start, said in cues:
        first.append(len(wanted))
        wanted += script.tokens(said)
    placed, _ = script.place(wanted, spoken)
    for (start, said), i in zip(cues, first):
        word = placed[i]
        if word["state"] in ("ok", "close"):
            shift = start - word["start"]
            shifts.append(shift)
            if abs(shift) > 0.35:
                found.append(note("caption off", word["start"], f"caption {quote(said[:40])} shows {abs(shift):.2f} s {'late' if shift > 0 else 'early'}"))
    return found, shifts

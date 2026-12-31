import numpy as np

import audio
import shape

RATE = audio.RATE
HOP = audio.HOP
NAMES = shape.NAMES
MAJOR = np.array([0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081])
MINOR = np.array([0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052])


def tempo(change):
    if len(change) < 300:
        return None
    line = change - np.convolve(np.pad(change, 25, mode="edge"), np.ones(51) / 51, "valid")
    line = np.maximum(line, 0)
    line = np.convolve(line, np.hanning(7) / np.hanning(7).sum(), "same")
    if line.std() < 1e-6:
        return None
    size = 2 ** int(np.ceil(np.log2(2 * len(line))))
    centred = line - line.mean()
    same = np.fft.irfft(np.abs(np.fft.rfft(centred, size)) ** 2, size)[: len(line)]
    same = same / same[0] * len(line) / np.maximum(1, len(line) - np.arange(len(line)))

    def at(lag):
        return np.interp(lag, np.arange(len(same)), same)

    speeds = np.arange(50, 210, 0.25)
    lags = 60 / speeds / HOP
    limit = len(line) * 0.6
    score = np.zeros(len(speeds))
    for times, weight in ((1, 1.0), (2, 0.8), (4, 0.6), (0.5, 0.25)):
        fits = lags * times < limit
        score += np.where(fits, at(lags * times), 0) * weight
    score *= np.exp(-0.5 * (np.log2(speeds / 130) / 0.75) ** 2)
    best = int(score.argmax())
    period = lags[best]
    beats = follow(line, period)
    if len(beats) < 4:
        return None
    index = np.arange(len(beats))
    slope, start = np.polyfit(index, beats, 1)
    for _ in range(3):
        off = beats - (start + slope * index)
        good = np.abs(off) < 0.12 * slope
        if good.sum() < 4:
            break
        slope, start = np.polyfit(index[good], beats[good], 1)
    off = np.abs(beats - (start + slope * index)) / slope
    steady = float(np.mean(off < 0.1))
    gaps = np.diff(beats) * HOP
    even = float(np.mean(np.abs(gaps / np.median(gaps) - 1) < 0.08))
    on = line[np.clip(beats, 0, len(line) - 1)].mean() / (line.mean() + 1e-9)
    speed = 60 / (slope * HOP) if steady > 0.6 else 60 / float(np.mean(gaps[np.abs(gaps / np.median(gaps) - 1) < 0.08]))
    other = [float(speed * k) for k in (0.5, 2) if 40 <= speed * k <= 220]
    return {
        "bpm": round(float(speed), 1),
        "steady": round(max(steady, even), 2),
        "strength": round(float(at(period)), 2),
        "on_beat": round(float(on), 1),
        "also": [round(o) for o in other],
        "beats": np.round(beats * HOP, 2).tolist(),
    }


def follow(line, period):
    line = line / (line.std() + 1e-9)
    score, back = line.copy(), np.full(len(line), -1)
    near, far = int(round(period * 0.6)), int(round(period * 1.6))
    steps = np.arange(-far, -near + 1)
    cost = -60 * np.log(-steps / period) ** 2
    for i in range(near, len(line)):
        spots = i + steps
        ok = spots >= 0
        if not ok.any():
            continue
        total = score[spots[ok]] + cost[ok]
        k = int(total.argmax())
        if total[k] > 0:
            score[i] += total[k]
            back[i] = spots[ok][k]
    tail = max(0, len(line) - int(period * 1.2))
    i = tail + int(score[tail:].argmax())
    beats = []
    while i >= 0:
        beats.append(i)
        i = back[i]
    beats = np.array(beats[::-1])
    while len(beats) > 4 and line[beats[0]] < 0.3:
        beats = beats[1:]
    while len(beats) > 4 and line[beats[-1]] < 0.3:
        beats = beats[:-1]
    return beats


BONUS = 0.2


def key(table, first=None):
    total = table.sum(0)
    if total.sum() <= 0:
        return None
    total = total / total.sum()
    options = []
    for root in range(12):
        for name, profile in (("major", MAJOR), ("minor", MINOR)):
            home = BONUS if first == NAMES[root] + ("m" if name == "minor" else "") else 0
            options.append((float(np.corrcoef(total, np.roll(profile, root))[0, 1]) + home, f"{NAMES[root]} {name}"))
    options.sort(reverse=True)
    return {"name": options[0][1], "fit": round(options[0][0], 2), "next": options[1][1], "lead": round(options[0][0] - options[1][0], 2)}


def chords(table, step, beats, bpm):
    if len(beats) < 8:
        marks = np.arange(0, len(table), max(1, int(1 / step)))
    else:
        marks = np.unique((np.array(beats) / step).round().astype(int))
    marks = np.unique(np.r_[marks[marks < len(table)], len(table)])
    if len(marks) < 5:
        return []
    kinds, names = [], []
    for root in range(12):
        for tail, tones in (("", (0, 4, 7)), ("m", (0, 3, 7))):
            row = np.zeros(12)
            row[[(root + t) % 12 for t in tones]] = 1
            kinds.append(row / np.linalg.norm(row))
            names.append(NAMES[root] + tail)
    kinds = np.array(kinds)
    parts = np.array([table[a:b].sum(0) for a, b in zip(marks, marks[1:])])
    norm = np.linalg.norm(parts, axis=1, keepdims=True)
    fit = parts / np.maximum(norm, 1e-9) @ kinds.T
    cost, back = -fit[0], []
    for row in fit[1:]:
        move = cost[None, :] + 0.12 * (1 - np.eye(24))
        back.append(move.argmin(1))
        cost = move.min(1) - row
    k = int(cost.argmin())
    path = [k]
    for row in back[::-1]:
        k = int(row[k])
        path.append(k)
    path = path[::-1]
    out = []
    for i, k in enumerate(path):
        if out and out[-1]["name"] == names[k]:
            out[-1]["end"] = round(float(marks[i + 1] * step), 2)
            out[-1]["fits"].append(fit[i, k])
        else:
            out.append({"name": names[k], "start": round(float(marks[i] * step), 2), "end": round(float(marks[i + 1] * step), 2), "fits": [fit[i, k]]})
    for c in out:
        c["fit"] = round(float(np.mean(c.pop("fits"))), 2)
    return out


def loop(names):
    for size in range(2, 9):
        if len(names) >= 2 * size:
            same = np.mean([names[i] == names[i % size] for i in range(len(names))])
            if same >= 0.85:
                return names[:size]
    return None


def sections(sound, power, change):
    size = int(0.5 / HOP)
    count = len(power) // size
    if count < 12:
        return []
    edges = [slice(0, 8), slice(8, 20), slice(20, power.shape[1])]
    parts = power[: count * size].reshape(count, size, -1).mean(1)
    table = np.stack([10 * np.log10(parts[:, e].sum(1) + 1e-9) for e in edges] + [10 * np.log10(parts.sum(1) + 1e-9)], 1)
    table = np.maximum(table, table.max(0) - 30)
    busy = change[: count * size].reshape(count, size).mean(1)
    wide = 6
    jump = np.zeros(count)
    for i in range(4, count - 3):
        a, b = table[max(0, i - wide) : i], table[i : i + wide]
        jump[i] = np.abs(np.median(b, 0) - np.median(a, 0)).max()
    marks = [0]
    for i in np.argsort(-jump):
        if jump[i] < 5:
            break
        near = np.arange(max(1, i - 4), min(count - 1, i + 5))
        i = int(near[np.abs(table[near] - table[near - 1]).sum(1).argmax()])
        if all(abs(i - m) >= 6 for m in marks) and count - i >= 4:
            marks.append(i)
    marks = sorted(marks) + [count]
    out = []
    for a, b in zip(marks, marks[1:]):
        part = table[a:b]
        slope = np.polyfit(np.arange(b - a), part[:, 3], 1)[0] * (b - a) if b - a >= 8 else 0.0
        thirds = [np.median(p) for p in np.array_split(part[:, 3], 3)]
        if abs(thirds[1] - thirds[0]) < 0.2 * abs(slope) or abs(thirds[2] - thirds[1]) < 0.2 * abs(slope):
            slope = 0.0
        out.append({"start": a * 0.5, "end": round(min(b * 0.5, len(sound) / RATE), 1), "level": np.median(part, 0), "slope": float(slope), "busy": float(busy[a:b].mean())})
    for before, now in zip([None, *out], out):
        said = []
        if before is not None:
            low, mid, high, all_ = now["level"] - before["level"]
            if all_ > 3:
                said.append("gets louder")
            if all_ < -3:
                said.append("gets quieter")
            if low > 9:
                said.append("the bass comes in")
            if low < -9:
                said.append("the bass drops out")
            if high > 9:
                said.append("the high end comes in, such as cymbals or hats")
            if high < -9:
                said.append("the high end drops out")
        if now["slope"] > 5:
            said.append("builds up the whole way")
        if now["slope"] < -5:
            said.append("fades the whole way")
        now["say"] = ", ".join(said)
    for one in out:
        one["level"] = [round(float(v), 1) for v in one["level"]]
        one["slope"], one["busy"] = round(one["slope"], 1), round(one["busy"], 2)
    return out


def stops(sound):
    loud = audio.level(sound)
    reach = int(3 / HOP)
    wide = np.lib.stride_tricks.sliding_window_view(np.pad(loud, reach, mode="edge"), reach + 1).max(1)
    still = loud < np.minimum(wide[: len(loud)], wide[-len(loud) :]) - 38
    edges = np.flatnonzero(np.diff(np.r_[0, still.astype(int), 0]))
    return [(round(a * HOP, 2), round(b * HOP, 2)) for a, b in zip(edges[::2], edges[1::2]) if (b - a) * HOP >= 0.4 and a > 0 and b < len(loud) - 1]


def describe(sound):
    change, power = shape.flux(sound)
    speed = tempo(change)
    table, step, tuning = shape.chroma(sound)
    listed = chords(table, step, speed["beats"] if speed else [], speed["bpm"] if speed else None)
    good = [c for c in listed if c["fit"] >= 0.7 and c["end"] - c["start"] >= 0.4]
    share = sum(c["end"] - c["start"] for c in good) / max(1e-9, sum(c["end"] - c["start"] for c in listed)) if listed else 0
    names = [c["name"] for c in good]
    names = [n for i, n in enumerate(names) if i == 0 or n != names[i - 1]]
    return {
        "tempo": speed,
        "key": key(table, names[0] if share > 0.6 and names else None),
        "tuning": round(tuning * 100),
        "chords": good if share > 0.6 else [],
        "loop": loop(names) if share > 0.6 else None,
        "sections": sections(sound, power, change),
        "stops": stops(sound),
    }

import numpy as np

import audio

HOP = audio.HOP
RATE = audio.RATE
STEP = int(HOP * RATE)
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
C0 = 12 * np.log2(440) - 57
RANGE = (60, 6000)


def note(tone):
    number = int(round(tone - C0))
    return f"{NAMES[number % 12]}{number // 12}"


def hertz(tone):
    return 2 ** (tone / 12)


def smooth(values, size):
    if len(values) < 3 or size < 3:
        return np.asarray(values, float)
    size = min(size, len(values)) | 1
    if size > len(values):
        size -= 2
    padded = np.pad(np.asarray(values, float), size // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, size), axis=1)


def candidates(sound, seconds, low, high, handicap):
    fine, size = 4, 2048
    width = int(seconds * RATE)
    window = np.hanning(width)
    shape = np.fft.irfft(np.abs(np.fft.rfft(window, size)) ** 2, size * fine)[: width * fine]
    first, last = int(RATE * fine / high), min(int(RATE * fine / low) + 1, int(width * fine * 0.8))
    lags = np.arange(first, last)
    handicap = handicap + 0.03 * np.log2(lags * RANGE[1] / (RATE * fine))
    views = audio.frames(sound, seconds)
    tones, scores, clear = [], [], []
    for start in range(0, len(views), 500):
        block = views[start : start + 500]
        block = (block - block.mean(1, keepdims=True)) * window
        power = np.fft.irfft(np.abs(np.fft.rfft(block, size, axis=1)) ** 2, size * fine, axis=1)[:, : last + 1]
        shown = power / (power[:, :1] + 1e-12) / (shape[: last + 1] / shape[0] + 1e-3)
        area = shown[:, lags]
        peak = (area > shown[:, lags - 1]) & (area >= shown[:, lags + 1])
        value = np.where(peak, area - handicap, -1)
        best = np.argpartition(-value, 4, axis=1)[:, :4]
        tones.append(12 * np.log2(RATE * fine / lags[best]))
        scores.append(np.take_along_axis(value, best, 1))
        clear.append(np.take_along_axis(area, best, 1))
    return np.vstack(tones), np.vstack(scores), np.vstack(clear)


def tune(sound):
    parts = [candidates(sound, 0.045, RANGE[0], 1200, 0.0), candidates(sound, 0.016, 350, RANGE[1], 0.04)]
    tones, scores, clear = (np.hstack([p[k] for p in parts]) for k in range(3))
    loud = audio.level(sound)[: len(tones)]
    heard = (scores.max(1) > 0.55) & (loud > max(np.percentile(loud, 98) - 40, -75))
    line, sure = np.full(len(tones), np.nan), np.zeros(len(tones))
    edges = np.flatnonzero(np.diff(np.r_[0, heard.astype(int), 0]))
    for first, last in zip(edges[::2], edges[1::2]):
        if last - first < 3:
            continue
        cost, back = -scores[first], []
        for i in range(first + 1, last):
            move = np.minimum(0.02 * np.abs(tones[i][:, None] - tones[i - 1][None, :]), 0.35)
            total = cost[None, :] + move
            back.append(total.argmin(1))
            cost = total.min(1) - scores[i]
        k = int(cost.argmin())
        for i in range(last - 1, first - 1, -1):
            line[i], sure[i] = tones[i, k], clear[i, k]
            if i > first:
                k = back[i - first - 1][k]
    return line, np.clip(sure, 0, 1)


def turns(values, least):
    if len(values) < 2:
        return list(range(len(values)))
    marks, way, low, high, best = [0], 0, 0, 0, 0
    for i, value in enumerate(values):
        if way == 0:
            low = i if value < values[low] else low
            high = i if value > values[high] else high
            if value - values[low] >= least:
                marks, way, best = [low], 1, i
            elif values[high] - value >= least:
                marks, way, best = [high], -1, i
        elif (value - values[best]) * way > 0:
            best = i
        elif (values[best] - value) * way >= least:
            marks.append(best)
            way, best = -way, i
    marks.append(best if way else len(values) - 1)
    return marks


def flux(sound):
    size, step = 512, int(HOP * RATE)
    padded = np.pad(sound, (size // 2, size))
    views = np.lib.stride_tricks.sliding_window_view(padded, size)[: (len(sound) // step + 1) * step : step]
    edges = np.geomspace(60, 7900, 33)
    freq = np.fft.rfftfreq(size, 1 / RATE)
    bands = np.maximum(0, 1 - np.abs(np.searchsorted(edges, freq)[None, :] - np.arange(1, 33)[:, None]))
    bands = bands[bands.sum(1) > 0]
    power = []
    for start in range(0, len(views), 4000):
        power.append(np.abs(np.fft.rfft(views[start : start + 4000] * np.hanning(size), axis=1)) ** 2 @ bands.T)
    power = np.vstack(power)
    logged = 10 * np.log10(power + np.percentile(power, 95) * 1e-5 + 1e-9)
    rise = np.maximum(0, logged[2:] - logged[:-2])
    return np.r_[0, rise.mean(1), 0], power


def hits(sound, change=None):
    change = flux(sound)[0] if change is None else change
    if not len(change) or change.max() <= 0:
        return np.array([]), np.array([])
    wide = np.lib.stride_tricks.sliding_window_view(np.pad(change, 15, mode="edge"), 31).mean(1)
    near = np.lib.stride_tricks.sliding_window_view(np.pad(change, 4, mode="edge"), 9).max(1)
    top = np.percentile(change, 99.5)
    spots = np.flatnonzero((change >= near) & (change > wide + max(2.2, 0.18 * top)))
    loud = audio.level(sound)
    near = [(loud[max(0, i - 6) : i], loud[i : i + 7]) for i in spots]
    spots = [i for i, (a, b) in zip(spots, near) if len(b) and b.max() > (a.mean() if len(a) else -100) + 1.5]
    spots = [i for i in spots if i > 3 or loud[:10].max() > loud.max() - 15]
    kept = []
    for spot in spots:
        if kept and spot - kept[-1] < 8:
            if change[spot] > change[kept[-1]]:
                kept[-1] = spot
        else:
            kept.append(spot)
    kept = np.array(kept, int)
    return kept * HOP, change[kept]


def ways(values):
    return ["up" if b > a else "down" for a, b in zip(values, values[1:])]


def pieces(line):
    known = ~np.isnan(line)
    cuts = np.flatnonzero(np.diff(np.r_[0, known.astype(int), 0]))
    spans = []
    for a, b in zip(cuts[::2], cuts[1::2]):
        jumps = np.flatnonzero(np.abs(np.diff(line[a:b])) > 2.5) + a + 1
        marks = [a, *jumps, b]
        spans += [(x, y) for x, y in zip(marks, marks[1:]) if y - x >= 5]
    return spans


def peaks_of(sound):
    size = 2 ** int(np.ceil(np.log2(max(len(sound), 1024)))) * 2
    power = np.abs(np.fft.rfft(sound * np.hanning(len(sound)), size)) / max(len(sound), 1)
    return np.arange(len(power)) * RATE / size, power


def untangle(sound, line):
    line = line.copy()
    for a, b, tone in steady(line, pieces(line)):
        base = hertz(tone)
        freq, power = peaks_of(sound[a * STEP : b * STEP])
        width = max(0.04 * base, 2 * RATE / ((b - a) * STEP))
        near = [np.abs(freq - k * base) < width for k in (1, 2, 3)]
        if width > 0.3 * base or max(power[n].max(initial=0) for n in near) > 0.05 * power.max():
            continue
        inner = np.flatnonzero((power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:]) & (power[1:-1] > 0.25 * power.max())) + 1
        if not len(inner):
            continue
        before = np.zeros(len(inner))
        if a >= 8:
            old, was = peaks_of(sound[(a - 8) * STEP : a * STEP])
            before = np.array([was[np.abs(old - f) < 0.03 * f + 8].max(initial=0) for f in freq[inner]])
        line[a:b] += 12 * np.log2(freq[inner[(power[inner] - before).argmax()]]) - tone
    return line


def in_tune(tones, lengths):
    spin = np.sum(np.exp(2j * np.pi * (np.array(tones) - C0)) * lengths) / np.sum(lengths)
    return float(np.angle(spin) / (2 * np.pi)) if len(tones) > 1 and abs(spin) > 0.9 else 0.0


def steady(line, spans):
    found = []
    for a, b in spans:
        part = smooth(line[a:b], 5)
        i = 0
        while i < len(part):
            j = i + 1
            low = high = part[i]
            while j < len(part) and max(high, part[j]) - min(low, part[j]) <= 0.75:
                low, high = min(low, part[j]), max(high, part[j])
                j += 1
            if j - i >= 7 and abs(np.polyfit(np.arange(j - i) * HOP, part[i:j], 1)[0]) < 5:
                found.append([a + i, a + j, float(np.median(part[i:j]))])
                i = j
            else:
                i += 1
    return found


def sliding(held):
    steps = [(b[0] - a[1] <= 3 and 0.2 < abs(b[2] - a[2]) < 1.4) for a, b in zip(held, held[1:])]
    return len(steps) >= 3 and np.mean(steps) > 0.5


def describe_pitch(line, sure, loud):
    active = loud > loud.max() - 30
    voiced = ~np.isnan(line) & active
    share = voiced.sum() / max(1, active.sum())
    if voiced.sum() < 6 or share < 0.25:
        return {"kind": "none"}
    line = np.where(active, line, np.nan)
    spans = pieces(line)
    if not spans:
        return {"kind": "none"}
    held = steady(line, spans)
    total = sum(b - a for a, b in spans)
    flat = sum(b - a for a, b, _ in held)
    values = np.concatenate([smooth(line[a:b], 7) for a, b in spans])
    times = np.concatenate([np.arange(a, b) for a, b in spans]) * HOP
    low, high = float(np.percentile(values, 3)), float(np.percentile(values, 97))
    out = {"low": round(low - C0, 1), "high": round(high - C0, 1), "clear": round(float(np.median(sure[voiced])), 2), "share": round(float(share), 2)}
    if high - low < 1.3 and (len(held) < 2 or np.ptp([t for _, _, t in held]) < 0.8):
        return {**out, "kind": "held", "note": note(float(np.median(values))), "hertz": round(hertz(float(np.median(values))))}
    if held and flat / total >= 0.6 and not sliding(held):
        notes = []
        for a, b, tone in held:
            if notes and abs(notes[-1][2] - tone) < 0.6 and a - notes[-1][1] <= 3:
                notes[-1][1] = b
            else:
                notes.append([a, b, tone])
        marks = turns([n[2] for n in notes], 0.8)
        off = in_tune([n[2] for n in notes], [n[1] - n[0] for n in notes])
        return {**out, "kind": "notes", "notes": [{"at": round(a * HOP, 2), "long": round((b - a) * HOP, 2), "note": note(t - off)} for a, b, t in notes],
                "goes": ways([notes[i][2] for i in marks]) if len(notes) > 1 else []}
    if len(spans) >= 3:
        drops = [float(np.median(line[b - 3 : b]) - np.median(line[a : a + 3])) for a, b in spans]
        peaks = [float(np.nanmax(smooth(line[a:b], 5)) - max(line[a], line[b - 1])) for a, b in spans]
        same = np.sign(drops)
        if np.mean(np.array(peaks) > 2) >= 0.7:
            return {**out, "kind": "each", "each": "rises then falls", "count": len(spans)}
        if abs(same.sum()) >= 0.7 * len(same) and np.median(np.abs(drops)) >= 1.5:
            return {**out, "kind": "each", "each": "falls" if same.sum() < 0 else "rises", "count": len(spans), "by": round(float(np.median(np.abs(drops))), 1)}
    marks = turns(values, max(2.0, 0.35 * (high - low)))
    path = [(round(float(times[i]), 2), float(values[i])) for i in marks]
    out |= {"kind": "glide", "goes": ways([v for _, v in path]), "path": [{"at": t, "note": note(v)} for t, v in path]}
    gaps = np.diff([t for t, _ in path])[1:-1] if len(path) > 4 else []
    if len(gaps) >= 3 and np.std(gaps) < 0.3 * np.mean(gaps):
        out["every"] = round(2 * float(np.mean(gaps)), 2)
    return out


def describe_beat(times, strength, seconds):
    if len(times) < 2:
        return {"count": len(times)}
    gaps = np.diff(times)
    usual = float(np.median(gaps))
    out = {"count": len(times), "times": [round(float(t), 2) for t in times], "gap": round(usual, 2)}
    if len(times) >= 4:
        off = np.abs(gaps / usual - np.maximum(1, np.round(gaps / usual)))
        out["even"] = bool(np.median(np.abs(gaps - usual)) < 0.1 * usual and np.mean(np.abs(gaps / usual - 1) < 0.2) >= 0.75)
        out["grid"] = bool(np.mean(off < 0.15) >= 0.85)
        order = np.arange(len(gaps))
        trend = len(gaps) >= 5 and gaps.std() > 0 and abs(np.corrcoef(order, gaps)[0, 1]) > 0.85
        out["speeding"] = round(float(np.polyfit(order, gaps, 1)[0] * (len(gaps) - 1) / gaps.mean()), 2) if trend else 0.0
        if not out["even"] and len(gaps) <= 12:
            split = np.sqrt(gaps.min() * gaps.max())
            if gaps.max() / gaps.min() > 1.6:
                out["pattern"] = ["long" if g > split else "short" for g in gaps]
    return out


def describe_volume(loud):
    line = 10 * np.log10(np.maximum(1e-10, np.convolve(np.pad(10 ** (loud / 10), 5, mode="edge"), np.ones(11) / 11, "valid")))
    top = float(line.max())
    active = np.flatnonzero(line > top - 25)
    first, last, peak = int(active[0]), int(active[-1]), int(line.argmax())
    rise = int(np.flatnonzero(line[first:] > top - 6)[0]) * HOP
    fall = (last - (first + int(np.flatnonzero(line[first:] > top - 6)[-1]))) * HOP
    body = smooth(line[first : last + 1], 31)
    marks = turns(body, 8.0)
    out = {"start": "sudden" if rise < 0.06 else "quick" if rise < 0.25 else "slow", "rise": round(rise, 2), "fade": round(fall, 2), "peak_at": round(peak * HOP, 2)}
    out["goes"] = ways([body[i] for i in marks]) if np.ptp(body) >= 8 else []
    return out


def describe_colour(sound, loud):
    size = 1024
    views = np.lib.stride_tricks.sliding_window_view(np.pad(sound, (size // 2, size)), size)[:: size // 2]
    power = np.abs(np.fft.rfft(views * np.hanning(size), axis=1)) ** 2
    freq = np.fft.rfftfreq(size, 1 / RATE)
    keep = power.sum(1) > power.sum(1).max() * 10**-2.5
    power = np.sqrt(power[keep][:, freq > 40])
    freq = freq[freq > 40]
    middle = (power * freq).sum(1) / power.sum(1)
    usual = float(np.median(middle))
    word = "deep" if usual < 600 else "warm" if usual < 1300 else "even" if usual < 2300 else "bright" if usual < 3600 else "sharp and hissy"
    third = max(1, len(middle) // 3)
    shift = float(np.log2(np.median(middle[-third:]) / np.median(middle[:third])))
    return {"middle": round(usual), "word": word, "shift": "brighter" if shift > 0.4 else "duller" if shift < -0.4 else ""}


def partials(sound, step=0.05):
    size, jump = 4096, int(step * RATE)
    views = np.lib.stride_tricks.sliding_window_view(np.pad(sound, (size // 2, size)), size)[: (len(sound) // jump + 1) * jump : jump]
    freq = np.fft.rfftfreq(size, 1 / RATE)
    pick = (freq > 60) & (freq < 2200)
    parts = [np.abs(np.fft.rfft(views[i : i + 400] * np.hanning(size), axis=1))[:, pick] for i in range(0, len(views), 400)]
    power = np.vstack(parts)
    tone = 12 * np.log2(freq[pick]) - C0
    peak = np.zeros_like(power, bool)
    peak[:, 1:-1] = (power[:, 1:-1] > power[:, :-2]) & (power[:, 1:-1] >= power[:, 2:])
    peak &= power > power.max(1, keepdims=True) * 0.03
    rows, columns = np.nonzero(peak)
    left, mid, right = (np.log(power[rows, np.clip(columns + d, 0, power.shape[1] - 1)] + 1e-9) for d in (-1, 0, 1))
    shift = 0.5 * (left - right) / (left - 2 * mid + right - 1e-9)
    width = freq[1]
    exact = 12 * np.log2(freq[pick][columns] + np.clip(shift, -0.5, 0.5) * width) - C0
    weight = power[rows, columns]
    return rows, exact, weight, len(views), step


def chroma(sound):
    rows, exact, weight, count, step = partials(sound)
    if not len(rows):
        return np.zeros((count, 12)), step, 0.0
    angle = np.angle(np.sum(weight * np.exp(2j * np.pi * exact)))
    tuning = angle / (2 * np.pi)
    exact = exact - tuning
    near = np.round(exact)
    closeness = np.maximum(0, 1 - 2 * np.abs(exact - near))
    out = np.zeros((count, 12))
    np.add.at(out, (rows, near.astype(int) % 12), np.sqrt(weight) * closeness)
    return out, step, float(tuning)


def layers(sound):
    table, _, _ = chroma(sound)
    total = table.sum(0)
    if total.max() <= 0:
        return []
    order = np.argsort(-total)
    return [NAMES[i] for i in order[:4] if total[i] > 0.35 * total.max()]


def describe(sound, musical=False):
    loud = audio.level(sound)
    line, sure = tune(sound)
    line = untangle(sound, line)
    size = min(len(loud), len(line))
    times, strength = hits(sound)
    pitch = describe_pitch(line[:size], sure[:size], loud[:size])
    if musical and pitch["kind"] != "held" and pitch.get("clear", 0) < 0.95:
        pitch = {**pitch, "kind": "layers", "strongest": layers(sound)}
    return {
        "seconds": round(len(sound) / RATE, 2),
        "pitch": pitch,
        "beat": describe_beat(times, strength, len(sound) / RATE),
        "volume": describe_volume(loud),
        "colour": describe_colour(sound, loud),
    }


def lines(d):
    return {
        "pitch": say_pitch(d["pitch"]),
        "beat": say_beat(d["beat"]),
        "volume": say_volume(d["volume"], d["beat"]["count"]),
        "sound": say_colour(d["colour"], d["pitch"]),
    }


def chain(steps, most=7):
    if len(steps) <= most:
        return ", ".join(steps)
    return ", ".join(steps[:4]) + f" and so on, {len(steps)} moves in all"


def say_pitch(p):
    if p["kind"] == "none":
        return "no clear note, more of a noise"
    if p["kind"] == "layers":
        return "several notes at once" + (f", mostly {', '.join(p['strongest'])}" if p["strongest"] else "")
    span = f"{note(p['low'] + C0)} and {note(p['high'] + C0)}"
    if p["kind"] == "held":
        return f"holds one note, {p['note']} ({p['hertz']} Hz)"
    if p["kind"] == "notes":
        names = [n["note"] for n in p["notes"]]
        shown = " ".join(names[:16]) + (f" and {len(names) - 16} more" if len(names) > 16 else "")
        return f"notes {shown}" + (f", going {chain(p['goes'])}" if p["goes"] else "")
    if p["kind"] == "each":
        by = f" about {p['by']:.0f} semitones" if "by" in p else ""
        return f"{p['count']} separate sounds, each one {p['each']}{by}, between {span}"
    text = f"slides {chain(p['goes'])}, between {span}"
    return text + (f", up and down once every {p['every']:.1f} s" if "every" in p else "")


def say_beat(b):
    if b["count"] < 2:
        return ""
    if b["count"] == 2:
        return f"2 hits, {b['gap']:.2f} s apart"
    if b.get("even"):
        text = f"{b['count']} hits, evenly spaced {b['gap']:.2f} s apart ({60 / b['gap']:.0f} a minute)"
        return text + (", getting slower" if b["speeding"] > 0.2 else ", getting faster" if b["speeding"] < -0.2 else "")
    if abs(b.get("speeding", 0)) > 0.5:
        return f"{b['count']} hits, getting {'slower' if b['speeding'] > 0 else 'faster'}"
    if "pattern" in b:
        return f"{b['count']} hits, with gaps {' '.join(b['pattern'])}"
    return f"{b['count']} hits, not evenly spaced"


def say_volume(v, count=0):
    start = {"sudden": "starts suddenly", "quick": "comes in quickly", "slow": f"builds over {v['rise']:.1f} s"}[v["start"]]
    end = "stops suddenly" if v["fade"] < 0.06 else f"fades over {v['fade']:.1f} s"
    middle = f", gets louder and quieter {sum(g == 'up' for g in v['goes'])} times" if len(v["goes"]) > 3 and count < 3 else ""
    return f"{start}{middle}, {end}"


def say_colour(c, p):
    clear = "noisy" if "clear" not in p else "clear" if p["clear"] > 0.88 else "slightly rough" if p["clear"] > 0.7 else "rough"
    return f"{c['word']}, {clear}" + (f", getting {c['shift']}" if c["shift"] else "")

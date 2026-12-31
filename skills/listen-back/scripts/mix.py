import json

import numpy as np

import audio
import checks
import hearing
import script

LOWEST = 4.0
COMFORT = 10.0


def weights(freq):
    s = 2j * np.pi * np.maximum(freq, 1)
    low = 2 * np.pi * 38.1
    first = s**2 / (s**2 + 2 * low * s + low**2)
    shelf = 2 * np.pi * 1682
    second = (1.585 * s**2 + 1.26 * 1.414 * shelf * s + shelf**2) / (s**2 + 1.414 * shelf * s + shelf**2)
    return np.abs(first * second) ** 2


def even_out(sound):
    edge = np.diff(sound, prepend=0.0)
    reach = audio.RATE // 20
    total = np.cumsum(np.pad(edge**2, (reach + 1, reach)))
    level = np.sqrt(np.maximum(total[2 * reach + 1 :] - total[: -2 * reach - 1], 0) / (2 * reach + 1))[: len(edge)]
    return edge / (level + 0.01 * level.max() + 1e-9)


def line_up(mixed, voice):
    loud = np.flatnonzero(np.abs(voice) > 0.02 * np.abs(voice).max())
    if not len(loud):
        return 0
    first = int(loud[0])
    part = even_out(voice)[first : first + 60 * audio.RATE]
    other = np.pad(even_out(mixed), (len(part), len(part)))
    size = 2 ** int(np.ceil(np.log2(min(len(other), 4 * len(part)) + len(part))))
    wanted = np.conj(np.fft.rfft(part, size))
    best, found = 0, -1.0
    for start in range(0, len(other) - len(part) + 1, size - len(part)):
        match = np.abs(np.fft.irfft(np.fft.rfft(other[start : start + size], size) * wanted, size))[: size - len(part)]
        spot = int(match.argmax())
        if match[spot] > found:
            best, found = start + spot, match[spot]
    return best - len(part) - first


def spectrum(sound):
    size = 1024
    views = np.lib.stride_tricks.sliding_window_view(np.pad(sound, (size // 2, size)), size)[:: size // 4]
    return np.fft.rfft(views * np.hanning(size), axis=1)


def margins(mixed, voice, words):
    a, b = spectrum(mixed), spectrum(voice)
    size = min(len(a), len(b))
    a, b = a[:size], b[:size]
    freq = np.fft.rfftfreq(1024, 1 / audio.RATE)
    bands = np.searchsorted([200, 400, 700, 1100, 1700, 2600, 4000, 8001], freq)
    weight = weights(freq)
    rate = audio.RATE / 256
    result = []
    for word in words:
        i, j = int(word["start"] * rate), int(word["end"] * rate) + 1
        x, y = a[i:j], b[i:j]
        speech = rest = 1e-12
        for band in range(8):
            pick = bands == band
            vx, vy = x[:, pick], y[:, pick]
            power = float((np.abs(vy) ** 2).sum())
            gain = (np.conj(vy) * vx).sum() / power if power > 1e-9 else 0
            speech += float((np.abs(gain * vy) ** 2 * weight[pick]).sum())
            rest += float((np.abs(vx - gain * vy) ** 2 * weight[pick]).sum())
        result.append(10 * np.log10(speech / rest))
    return result


def pair(file, voice):
    mixed, voice = audio.load(file), audio.load(voice)
    lag = line_up(mixed, voice)
    moved = np.zeros(len(mixed))
    start = max(0, lag)
    cut = voice[max(0, -lag) :][: len(mixed) - start]
    moved[start : start + len(cut)] = cut
    return mixed, moved, lag


def compare(mixed, moved, alone, together):
    wanted = [{"text": w["word"], "say": script.sounds(w["word"]), "stop": False} for w in alone]
    placed, _ = script.place(wanted, together)
    room = margins(mixed, moved, alone)
    problems = []
    for word, after, gap in zip(alone, placed, room):
        name = checks.quote(word["word"])
        if after["state"] in ("missing", "different"):
            tail = "is lost in the mix" if after["state"] == "missing" else f"sounds like {checks.quote(after['heard'])} in the mix"
            problems.append(checks.note("lost", word["start"], f"{name} {tail}. The voice is {gap:.0f} dB above the rest here", room=round(gap, 1)))
        elif gap < LOWEST:
            problems.append(checks.note("buried", word["start"], f"{name} is only {gap:.0f} dB above the rest", room=round(gap, 1)))
    return room, problems


def report(options):
    mixed, moved, lag = pair(options.file, options.voice)
    (alone, together), engine = hearing.hear_all([moved, mixed], options.language)
    alone = [w for w in alone if script.sounds(w["word"])]
    if not alone:
        audio.stop("I could not hear any words in the voice file.")
    room, problems = compare(mixed, moved, alone, together)
    usual = float(np.median(room))
    low = float(np.percentile(room, 10))
    if options.json:
        print(json.dumps({"file": options.file, "engine": engine, "offset": round(lag / audio.RATE, 3), "usual": round(usual, 1), "low": round(low, 1), "problems": problems}, ensure_ascii=False, indent=1))
        return 1 if problems else 0
    print(f"{options.file}, {len(alone)} words, heard with {engine}\n")
    if problems:
        print("Problems")
        for p in problems:
            print(f"  {checks.clock(p['at']):>7}  {p['say']}")
    else:
        print("Every word I heard in the voice alone, I also heard in the mix.")
    print(f"\nThe voice is usually {usual:.0f} dB above everything else, and {low:.0f} dB in the quietest tenth of the words.")
    if usual < COMFORT:
        print(f"In listening tests, people liked commentary at least {COMFORT:.0f} dB above music. Turn the music down by about {COMFORT - usual:.0f} dB.")
    return 1 if problems else 0

import json

import numpy as np

import audio
import checks
import hearing
import music
import naming
import script
import shape

GENERIC = {"music", "musical instrument", "keyboard musical", "plucked string instrument", "bowed string instrument", "wind instrument", "brass instrument",
           "string section", "percussion", "keyboard (musical)", "mallet percussion", "guitar", "drum"}


def active(sound):
    loud = audio.level(sound)
    low, top = np.percentile(loud, 5), np.percentile(loud, 99)
    limit = max(top - 38, min(low + 8, top - 12), -65)
    on = loud > limit
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    spans = []
    for a, b in zip(edges[::2] * audio.HOP, edges[1::2] * audio.HOP):
        if spans and a - spans[-1][1] < 0.3:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    return [(float(a), float(b)) for a, b in spans if b - a >= 0.03]


def spans(rows, sound):
    if not rows:
        return []
    loud = 10 ** (audio.level(sound) / 10)
    middles = np.array([(a + b) / 2 for a, b, _ in rows])
    power = np.array([loud[max(0, int(a * 100)) : max(1, int(b * 100))].mean() if b > 0 and a * 100 < len(loud) else 0 for a, b, _ in rows])
    weight = np.where(power > power.max() * 10**-3.5, power**0.3, 0)
    names = sorted({n for _, _, row in rows for n in row})
    groups = {}
    for name in names:
        groups.setdefault(naming.family(name), []).append(name)
    for dull in ("silence", "vague"):
        groups.pop(dull, None)
    half = (rows[0][1] - rows[0][0]) / 2
    step = np.median(np.diff(middles)) if len(middles) > 1 else 0.5
    found = []
    for title, members in groups.items():
        table = np.array([[row.get(n, 0) for n in members] for _, _, row in rows])
        best = np.where(weight > 0, table.max(1), 0)
        if best.max() < 0.25:
            continue
        on = best >= max(0.2, 0.45 * best.max())
        edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        runs = []
        for i, j in zip(edges[::2], edges[1::2]):
            if runs and middles[i] - middles[runs[-1][1] - 1] <= step * 2.1:
                runs[-1][1] = j
            else:
                runs.append([i, j])
        for i, j in runs:
            w = weight[i:j] + 1e-9
            mean = (table[i:j] * w[:, None]).sum(0) / w.sum()
            order = np.argsort(-mean)
            found.append({
                "family": title, "name": members[order[0]], "sure": float(mean[order[0]]), "peak": float(best[i:j].max()),
                "names": {members[k]: round(float(mean[k]), 2) for k in order[:8]},
                "first": float(middles[i]), "last": float(middles[j - 1]), "half": half, "count": j - i,
            })
    return found


def shared(a, b):
    return max(0, min(a["last"], b["last"]) - max(a["first"], b["first"]) + 0.5) / min(a["last"] - a["first"] + 0.5, b["last"] - b["first"] + 0.5)


def choose(found):
    kept = []
    beds = [f for f in found if f["family"] == "music"]
    voices = [f for f in found if f["family"] in ("speech", "singing") and f["sure"] >= 0.4]
    for one in found:
        one["score"] = one["sure"] * min(1, one["count"] / 3) ** 0.3
    for one in sorted(found, key=lambda f: -f["score"]):
        if one["family"] in ("music", "speech", "singing"):
            continue
        rivals = [k for k in kept if shared(k, one) > 0.4]
        if rivals:
            if one["score"] >= 0.75 * rivals[0]["score"]:
                rivals[0].setdefault("rivals", []).append(one["name"])
            continue
        loud_beds = [m for m in beds if m["sure"] > 0.6 and shared(m, one) > 0.4]
        limit = 0.55 if loud_beds or any(shared(v, one) > 0.4 for v in voices) else 0.25
        if loud_beds and one["family"] in ("phone", "bell"):
            limit = 0.85
        if one["score"] >= limit:
            kept.append(one)
    joined = []
    for one in sorted(kept, key=lambda f: f["first"]):
        if joined and joined[-1]["name"] == one["name"] and one["first"] - joined[-1]["last"] <= 1.5:
            joined[-1]["last"] = max(joined[-1]["last"], one["last"])
        else:
            joined.append(one)
    kept = joined
    for one in beds:
        rivals = [k for k in kept if shared(k, one) > 0.5]
        if one["score"] >= 0.45 and (one["sure"] > 0.75 or all(one["sure"] > k["sure"] for k in rivals)):
            kept = [k for k in kept if k not in rivals or k["sure"] >= 0.7 * one["sure"]] + [one]
    return kept + voices


def place(one, stretches, times, strength, seconds):
    a, b = max(0, one["first"] - one["half"]), min(seconds, one["last"] + one["half"])
    near = [(s, e) for s, e in stretches if e > one["first"] - one["half"] * 0.6 and s < one["last"] + one["half"] * 0.6]
    start, end = a, b
    if near:
        start, end = max(a, near[0][0]), min(b, near[-1][1])
    cut_start = near and near[0][0] < a - 0.05 and a > 0
    cut_end = near and near[-1][1] > b + 0.05
    if cut_start:
        if cut_end and one["last"] - one["first"] < one["half"] * 2 + 0.3:
            middle = (one["first"] + one["last"]) / 2
            low, high = middle - 0.7, middle + 0.7
        else:
            low, high = one["first"] - 0.4, one["first"] + one["half"]
        pick = (times >= low) & (times <= high)
        start = float(times[pick][strength[pick].argmax()]) if pick.any() else (low + high) / 2
        if cut_end:
            end = min(b, max(start + 0.3, one["last"] + 0.3))
    return round(float(start), 2), round(float(max(end, start + 0.05)), 2)


def phrases(words, sound, stretches):
    groups = []
    for word in words:
        if groups and word["start"] - groups[-1][-1]["end"] < 0.7 and groups[-1][-1]["word"][-1:] not in ".?!" and len(groups[-1]) < 24:
            groups[-1].append(word)
        else:
            groups.append([word])
    ears = checks.Listening(sound)
    out = []
    for group in groups:
        start, end = group[0]["start"], group[-1]["end"]
        inside = [(s, e) for s, e in stretches if e > start + 0.05 and s < end - 0.05]
        if inside:
            start, end = max(start, inside[0][0]), min(end, inside[-1][1])
        a, b = int(start * 100), max(int(start * 100) + 1, int(end * 100))
        tone, loud = ears.tone[a:b], ears.level[a:b]
        known = tone[~np.isnan(tone)]
        line = {"kind": "voice", "start": round(start, 2), "end": round(end, 2), "text": " ".join(w["word"] for w in group), "pace": round(len(group) / max(0.2, end - start), 1)}
        if ears.quiet_between and len(known) >= 25:
            soft = shape.smooth(known, 15)
            marks = shape.turns(soft, 4.0)
            line |= {"hertz": round(shape.hertz(float(np.median(known)))), "goes": shape.ways([soft[i] for i in marks]) if np.ptp(soft) >= 4 else []}
            tail = known[-25:]
            move = float(np.median(tail[-8:]) - np.median(tail[:8]))
            line["ends"] = "up" if move > 2 else "down" if move < -2 else "level"
        if len(loud):
            line["level"] = round(float(np.percentile(loud, 80)), 1)
        out.append(line)
    usual = np.median([p["level"] for p in out if "level" in p]) if out else 0
    for p in out:
        if "level" in p:
            p["louder"] = round(p.pop("level") - float(usual), 1)
    return out


def cut(sound, start, end, room=0.03):
    return sound[max(0, int((start - room) * audio.RATE)) : int((end + room) * audio.RATE)]


def build(sound, options):
    seconds = len(sound) / audio.RATE
    if np.abs(sound).max() < 1e-4:
        return {"seconds": round(seconds, 2), "events": [], "engines": [], "silent": True}
    rows, engine = naming.name_all([sound])
    found = choose(spans(rows[0], sound))
    stretches = active(sound)
    change, _ = shape.flux(sound)
    times, strength = shape.hits(sound, change)
    events, engines = [], [engine] if engine else []
    talk = [f for f in found if f["family"] in ("speech", "singing")]
    words = []
    if (talk or not engine) and hearing.ready():
        heard, name = hearing.hear_all([sound], options.language)
        words = [w for w in heard[0] if script.sounds(w["word"])]
        if talk:
            words = [w for w in words if any(f["first"] - f["half"] < w["end"] and w["start"] < f["last"] + f["half"] for f in talk)]
        if words:
            engines.append(name)
            events += phrases(words, sound, stretches)
    for one in talk:
        if one["family"] == "singing" or not words:
            start, end = place(one, stretches, times, strength, seconds)
            events.append({"kind": "singing" if one["family"] == "singing" else "talking", "start": start, "end": end, "name": one["name"], "sure": round(one["sure"], 2)})
    spoken = [(e["start"], e["end"]) for e in events]
    beds = [f for f in found if f["family"] == "music"]
    if options.music:
        beds = [{"family": "music", "name": "music", "names": {}, "sure": 1.0, "whole": True}]
    for one in beds:
        start, end = (0.0, round(seconds, 2)) if one.get("whole") else place(one, stretches, times, strength, seconds)
        if end - start < 4 and not one.get("whole"):
            if any(shared(k, one) > 0.3 for k in found if k is not one):
                continue
            found.append({**one, "family": "short music"})
            continue
        part = cut(sound, start, end, 0)
        players = [n for n, v in one["names"].items() if n not in GENERIC and v >= 0.25][:4]
        event = {"kind": "music", "start": start, "end": end, "sure": round(one["sure"], 2), "instruments": players, **music.describe(part)}
        if not any(a < end and b > start for a, b in spoken):
            solo = shape.describe(part)
            if solo["pitch"]["kind"] == "notes" and solo["pitch"]["clear"] >= 0.95 and solo["pitch"]["share"] >= 0.8:
                event["tune"] = solo["pitch"]
            event["colour"] = solo["colour"]
        events.append(event)
    under = [(e["start"], e["end"]) for e in events]
    for one in found:
        if one["family"] in ("music", "speech", "singing"):
            continue
        start, end = place(one, stretches, times, strength, seconds)
        if one["family"] == "short music" and any(e["kind"] == "music" and e["start"] < end and e["end"] > start for e in events):
            continue
        near = [n for n, v in one["names"].items() if v >= 0.75 * one["sure"] and n != one["name"]][:2]
        near = [*near, *one.get("rivals", [])][:2]
        event = {"kind": "sound", "start": start, "end": end, "name": one["name"], "or": near, "sure": round(one["sure"], 2)}
        for a, b in under:
            if start < a < end and a - start > 0.6 * (end - start):
                end = event["end"] = a
            if a < start < b and end - b > 0.6 * (end - start):
                start = event["start"] = b
        if any(a < end and b > start for a, b in under):
            event["covered"] = True
        else:
            event["shape"] = shape.describe(cut(sound, start, end), one["family"] in ("short music", "bell", "phone"))
        events.append(event)
    taken = [(e["start"] - 0.25, e["end"] + 0.25) for e in events]
    groups = []
    for a, b in stretches:
        if any(x < b and y > a for x, y in taken):
            continue
        if groups and a - groups[-1][1] < 1.0:
            groups[-1][1] = b
        else:
            groups.append([a, b])
    for a, b in groups:
        events.append({"kind": "sound", "start": round(a, 2), "end": round(b, 2), "name": None, "or": [], "sure": 0.0, "shape": shape.describe(cut(sound, a, b))})
    return {"seconds": round(seconds, 2), "events": sorted(events, key=lambda e: (e["start"], e["kind"])), "engines": engines, "silent": False, "names": bool(engine)}


def say_music(m, shift):
    lines = []
    t = m["tempo"]
    if t and (t["on_beat"] >= 1.8 or t["strength"] >= 0.25):
        also = f", could also be counted as {' or '.join(str(o) for o in t['also'])}" if t["also"] else ""
        lines.append(("beat", f"{t['bpm']:.0f} beats a minute, " + ("steady" if t["steady"] > 0.85 else "loose") + also))
    else:
        lines.append(("beat", "no clear beat"))
    k = m["key"]
    if k and k["fit"] > 0.6:
        lines.append(("key", k["name"] + (f", or maybe {k['next']}" if k["lead"] < 0.08 else "")))
    if m["loop"]:
        lines.append(("chords", " ".join(m["loop"]) + ", over and over"))
    elif m["chords"]:
        names = [c["name"] for c in m["chords"]]
        lines.append(("chords", " ".join(names[:12]) + (" and so on" if len(names) > 12 else "")))
    if m["instruments"]:
        lines.append(("sounds like", ", ".join(m["instruments"])))
    if "tune" in m:
        lines.append(("tune", shape.say_pitch(m["tune"])))
    changes = [(one["start"], one["say"]) for one in m["sections"] if one["say"]]
    changes += [(a, f"stops for {b - a:.1f} s") for a, b in m["stops"]]
    return lines + [(checks.clock(at + shift), text) for at, text in sorted(changes)]


def show(result, path, shift=0.0):
    print(f"{path}, {result['seconds']:.1f} s" + (f", heard with {' and '.join(result['engines'])}" if result["engines"] else "") + "\n")
    if result["silent"]:
        print("There is no sound in this.")
        return
    for e in result["events"]:
        head = f"{checks.clock(e['start'] + shift)} to {checks.clock(e['end'] + shift)}"
        lines = []
        if e["kind"] == "voice":
            title = f"voice: {e['text']}"
            told = []
            if e.get("goes"):
                told.append(f"tone goes {shape.chain(e['goes'], 5)}")
            if "ends" in e:
                told.append({"up": "ends going up, like a question", "down": "ends going down", "level": "ends level"}[e["ends"]])
            if abs(e.get("louder", 0)) > 5:
                told.append("louder than the rest" if e["louder"] > 0 else "quieter than the rest")
            if told:
                lines.append(("voice", ", ".join(told)))
        elif e["kind"] == "music":
            title, lines = "music", say_music(e, shift + e["start"])
        elif e["kind"] in ("singing", "talking"):
            title = e["kind"] + ("" if e["name"] in ("singing", "speech") else f", {e['name']}")
        else:
            title = "a sound I can't name" if not e["name"] else e["name"] if e["sure"] >= 0.5 else f"maybe {e['name']}"
            if e["or"]:
                title += f" (or {', '.join(e['or'])})"
            if e.get("covered"):
                title += ", under other sound"
            else:
                lines = [(k, v) for k, v in shape.lines(e["shape"]).items() if v]
        print(f"{head}  {title}")
        for name, text in lines:
            print(f"    {name:<12}{text}")
    if not result["events"]:
        print("Nothing stood out.")
    if any(e["kind"] == "sound" and not e["name"] and e["end"] - e["start"] > 8 for e in result["events"]):
        print("\nIf that long sound is music, run this again with --music to get its tempo, key and chords.")
    if any(e["kind"] == "talking" for e in result["events"]) and not hearing.ready():
        print("\nThere is a voice, but I can't write down the words here.\n" + hearing.HELP.rsplit("\n\n", 1)[0])
    if not result["names"]:
        print("\n" + naming.HELP)


def report(options):
    sound = audio.load(options.file)
    start = options.start or 0.0
    end = options.end or len(sound) / audio.RATE
    sound = sound[int(start * audio.RATE) : int(end * audio.RATE)]
    if len(sound) < audio.RATE // 20:
        audio.stop("There is no sound in that part of the file.")
    result = build(sound, options)
    if options.json:
        print(json.dumps({"file": options.file, "from": start, **result}, ensure_ascii=False, indent=1))
    else:
        show(result, options.file, start)
    return 0

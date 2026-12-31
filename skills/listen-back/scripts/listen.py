import argparse
import json
import sys
from pathlib import Path

import numpy as np

import audio
import checks
import hearing
import mix
import script
import timeline

WEIGHT = {"missing": 10, "different": 8, "extra": 8, "cut off": 6, "clipping": 6, "gap in word": 6, "phrase broken": 6}


def begin(path, options, sound, heard, engine):
    ears = checks.Listening(sound)
    problems, extra = [], []
    if options.script:
        text = Path(options.script).read_text(encoding="utf-8") if Path(options.script).is_file() else options.script
        wanted = script.tokens(text)
        if not wanted:
            audio.stop("The script has no words in it.")
        placed, extra = script.place(wanted, heard)
        near = 0.0
        for word in placed:
            if word["state"] == "missing":
                word["near"] = near
            else:
                near = word["end"]
        problems += checks.wording(placed, extra)
        words = [w for w in placed if w["state"] != "missing"]
    else:
        words = [
            {"text": w["word"], "say": script.sounds(w["word"]), "state": "ok", "heard": w["word"], "stop": w["word"][-1:] in ".,;:!?\u2026",
             "start": w["start"], "end": w["end"], "sure": w["sure"]}
            for w in heard if script.sounds(w["word"])
        ]
    known, doubts = checks.sort_gaps(ears, words, options.together or []) if ears.quiet_between else ({}, [])
    pieces = [side for gap in doubts for side in checks.sides(sound, gap)]
    return {"path": path, "sound": sound, "heard": heard, "engine": engine, "ears": ears, "words": words, "problems": problems, "known": known, "doubts": doubts, "pieces": pieces}


def finish(start, options, pieces):
    ears, words, sound, heard = start["ears"], start["words"], start["sound"], start["heard"]
    problems, unsure, breaks = start["problems"], [], []
    if ears.quiet_between:
        verdicts = [checks.judge(words, gap, pieces[2 * i], pieces[2 * i + 1]) for i, gap in enumerate(start["doubts"])]
        problems += checks.pauses(ears, words, start["known"], start["doubts"], verdicts) + checks.ending(ears, sound)
        breaks = checks.small_breaks(words, start["doubts"], verdicts)
    for word in words:
        word["tone"], word["level"] = ears.about(word["start"], word["end"])
    problems += checks.jumps(ears, words) + checks.quiet(words) + checks.clipping(sound)
    phrases = {}
    for phrase in options.together or []:
        more, seen = checks.together(ears, words, phrase)
        problems += more
        phrases[phrase] = seen
        if not seen:
            problems.append(checks.note("phrase not found", None, f"never heard {checks.quote(phrase)}"))
    shifts = []
    if getattr(options, "captions", None):
        more, shifts = checks.captions(options.captions, heard)
        problems += more
    for i, word in enumerate(words):
        if word["state"] == "close" or word["sure"] < 0.6:
            first, count = word.get("group", (i, 1))
            text = word["text"] if count == 1 else " ".join(w["text"] for w in words if w.get("group") == (first, count))
            unsure.append({"at": round(word["start"], 2), "text": text, "heard": word["heard"], "sure": round(word["sure"], 2), "group": first})
    unsure = sorted({u.pop("group"): u for u in reversed(unsure)}.values(), key=lambda u: u["sure"])[:6]
    talk = words[-1]["end"] - words[0]["start"] if words else 0
    loud, peak = audio.loudness(start["path"])
    return {
        "file": str(start["path"]),
        "seconds": round(len(sound) / audio.RATE, 2),
        "engine": start["engine"],
        "words": [
            {k: (round(v, 2) if isinstance(v, float) else v) for k, v in w.items() if k in ("text", "heard", "state", "start", "end", "sure", "tone", "level")}
            for w in words
        ],
        "problems": sorted(problems, key=lambda p: (p["at"] is None, p["at"] or 0)),
        "unsure": sorted(unsure, key=lambda u: u["at"]),
        "breaks": [b for b in breaks if not any(p["at"] == b["at"] for p in problems)],
        "phrases": phrases,
        "caption_shift": round(float(np.median(shifts)), 2) if shifts else None,
        "delivery": {
            "words_per_minute": round(60 * len(words) / talk) if talk > 1 else None,
            "tone_range": round(ears.spread, 1),
            "flat": bool(ears.spread < checks.FLAT and len(words) > 5),
            "loudness": loud,
            "peak": peak,
        },
        "pauses_checked": ears.quiet_between,
        "script": bool(options.script),
    }


def study(paths, options):
    sounds = [audio.load(path) for path in paths]
    if getattr(options, "words", None):
        heard, engine = [hearing.saved(options.words)], "the words you passed in"
    else:
        heard, engine = hearing.hear_all(sounds, options.language)
    starts = [begin(p, options, s, h, engine) for p, s, h in zip(paths, sounds, heard)]
    pieces = [piece for start in starts for piece in start["pieces"]]
    said = hearing.hear_all(pieces, options.language)[0] if pieces else []
    results = []
    for start in starts:
        count = len(start["pieces"])
        results.append(finish(start, options, said[:count]))
        said = said[count:]
    return results


def show(result):
    print(f"{result['file']}, {result['seconds']:.1f} s, {len(result['words'])} words, heard with {result['engine']}\n")
    if result["problems"]:
        print("Problems")
        for p in result["problems"]:
            print(f"  {checks.clock(p['at']) if p['at'] is not None else '     -':>7}  {p['say']}")
    else:
        print("No problems found.")
    if result["unsure"] or result["breaks"]:
        print("\nListen to these yourself")
        for b in result["breaks"]:
            print(f"  {checks.clock(b['at']):>7}  {b['say']}")
        for u in result["unsure"]:
            tail = "" if script.sounds(u["heard"]) == script.sounds(u["text"]) else f", heard as {checks.quote(u['heard'])}"
            print(f"  {checks.clock(u['at']):>7}  {checks.quote(u['text'])}{tail}")
    for phrase, seen in result["phrases"].items():
        for one in seen:
            print(f"\n{checks.quote(phrase)} at {checks.clock(one['at'])}: longest gap {one['gap']:.2f} s, tone moves {one['tone']:.0f} semitones")
    d = result["delivery"]
    print("\nDelivery")
    print(f"  pace      {d['words_per_minute'] or '?'} words a minute")
    print(f"  tone      moves over {d['tone_range']:.0f} semitones" + (", which is close to flat" if d["flat"] else ""))
    if d["loudness"] is not None:
        print(f"  loudness  {d['loudness']:.1f} LUFS" + (f", peak {d['peak']:.1f} dB" if d["peak"] is not None else ""))
    if result["caption_shift"] is not None:
        shift = result["caption_shift"]
        print(f"  captions  usually {abs(shift):.2f} s {'after' if shift > 0 else 'before'} the voice")
    if not result["pauses_checked"]:
        print("\nThere is sound under the voice the whole way through, so I could not check pauses. Run this on the voice alone.")
    if not result["script"]:
        print("\nNo script given, so I could not check for wrong or missing words.")


def takes(options):
    results = study(options.files, options)
    for r in results:
        r["cost"] = sum(WEIGHT.get(p["kind"], 3) for p in r["problems"])
        r["least_sure"] = min([w["sure"] for w in r["words"]], default=0)
    results.sort(key=lambda r: (r["cost"], -np.mean([w["sure"] for w in r["words"]] or [0])))
    if options.json:
        print(json.dumps(results, ensure_ascii=False, indent=1))
        return 0
    print("Fewest problems first\n")
    for r in results:
        d = r["delivery"]
        print(f"{Path(r['file']).name}: {len(r['problems'])} problem{'' if len(r['problems']) == 1 else 's'}, {r['seconds']:.1f} s, {d['words_per_minute'] or '?'} words a minute, tone moves over {d['tone_range']:.0f} semitones")
        for p in r["problems"]:
            print(f"  {checks.clock(p['at']) if p['at'] is not None else '     -':>7}  {p['say']}")
    print("\nThis ranks mistakes, not feeling. Have a person pick between the clean ones.")
    return 0


def main():
    top = argparse.ArgumentParser(prog="listen.py", description="Checks a voiceover word by word.")
    kinds = top.add_subparsers(dest="kind", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--language", default="en-US")
    shared.add_argument("--json", action="store_true")
    talk = argparse.ArgumentParser(add_help=False)
    talk.add_argument("--script", help="the words it should say, as a text file or in quotes")
    talk.add_argument("--together", action="append", metavar="PHRASE", help="a name or phrase that should come out in one go")
    all_ = kinds.add_parser("hear", parents=[shared], help="describe everything in a file: voices, music and sounds")
    all_.add_argument("file")
    all_.add_argument("--from", dest="start", type=float, metavar="SECONDS", help="start of the part to listen to")
    all_.add_argument("--to", dest="end", type=float, metavar="SECONDS", help="end of the part to listen to")
    all_.add_argument("--music", action="store_true", help="treat the whole file as music")
    one = kinds.add_parser("check", parents=[shared, talk], help="check one recording")
    one.add_argument("file")
    one.add_argument("--captions", help="an .srt or .vtt file to compare with the voice")
    one.add_argument("--words", help="timed words from another tool, as JSON")
    many = kinds.add_parser("takes", parents=[shared, talk], help="compare several takes of the same line")
    many.add_argument("files", nargs="+")
    under = kinds.add_parser("mix", parents=[shared], help="find words that get lost under music")
    under.add_argument("file")
    under.add_argument("--voice", required=True, help="the voice on its own, before the music was added")
    kinds.add_parser("setup", parents=[shared], help="get speech recognition ready on a Mac")
    options = top.parse_args()
    for name in [getattr(options, "file", None), getattr(options, "voice", None), getattr(options, "captions", None), getattr(options, "words", None), *getattr(options, "files", [])]:
        if name and not Path(name).is_file():
            audio.stop(f"There is no file at {name}.")
    if options.kind == "setup":
        if not hearing.mac_ready():
            audio.stop(hearing.HELP)
        hearing.from_mac([], options.language, install=True)
        print(f"Ready to listen in {options.language}.")
        return 0
    if options.kind == "hear":
        return timeline.report(options)
    if options.kind == "takes":
        return takes(options)
    if options.kind == "mix":
        return mix.report(options)
    result = study([options.file], options)[0]
    print(json.dumps(result, ensure_ascii=False, indent=1)) if options.json else show(result)
    return 1 if result["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
